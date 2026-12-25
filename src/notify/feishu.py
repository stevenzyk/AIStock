from __future__ import annotations

import base64
import copy
import datetime
import hashlib
import hmac
import json
import logging
import time
from typing import Any, Dict, List, Optional

import requests

from src.config import get_settings
from src.storage.db import init_db, run_write_tx

logger = logging.getLogger(__name__)

FEISHU_MAX_CARD_BYTES = 18000


def _build_feishu_sign(timestamp: str, secret: str) -> str:
    """按飞书自定义机器人官方文档计算 HMAC-SHA256 Base64 签名。"""
    string_to_sign = f"{timestamp}\n{secret}"
    hmac_code = hmac.new(string_to_sign.encode("utf-8"), digestmod=hashlib.sha256).digest()
    return base64.b64encode(hmac_code).decode("utf-8")


def _is_in_quiet_hours(quiet_spec: str, now: Optional[datetime.datetime] = None) -> bool:
    """判断当前是否处于飞书免打扰时段（如 '22:00-07:30'，支持跨午夜）。"""
    spec = (quiet_spec or "").strip()
    if not spec or "-" not in spec:
        return False
    try:
        start_s, end_s = [p.strip() for p in spec.split("-", 1)]
        sh, sm = [int(x) for x in start_s.split(":", 1)]
        eh, em = [int(x) for x in end_s.split(":", 1)]
        cur = now or datetime.datetime.now()
        cur_min = cur.hour * 60 + cur.minute
        start_min = sh * 60 + sm
        end_min = eh * 60 + em
        if start_min == end_min:
            return False
        if start_min < end_min:
            return start_min <= cur_min < end_min
        return cur_min >= start_min or cur_min < end_min
    except (ValueError, TypeError):
        return False


def split_feishu_card_if_oversized(card_json: Dict[str, Any], max_bytes: int = FEISHU_MAX_CARD_BYTES) -> List[Dict[str, Any]]:
    """
    若飞书交互卡片 UTF-8 序列化体积超过 18KB（留足 30KB 平台硬限余量），
    按行分片为 [1/N], [2/N] 连续卡片避免接口拒绝或正文截断。
    """
    raw_bytes = len(json.dumps(card_json, ensure_ascii=False).encode("utf-8"))
    if raw_bytes <= max_bytes or card_json.get("msg_type") != "interactive":
        return [card_json]

    card = card_json.get("card") or {}
    elements = card.get("elements") or []
    if not elements:
        return [card_json]

    first_text = (elements[0].get("text") or {}).get("content", "")
    lines = first_text.splitlines() if isinstance(first_text, str) else []
    if len(lines) <= 1:
        return [card_json]

    chunks: List[List[str]] = []
    cur_lines: List[str] = []
    # 保守为每片正文预留 10KB 字符上限（UTF-8 中文 3 字节）
    budget_bytes = max(3000, max_bytes - 2500)
    cur_bytes = 0
    for ln in lines:
        ln_bytes = len((ln + "\n").encode("utf-8"))
        if cur_lines and cur_bytes + ln_bytes > budget_bytes:
            chunks.append(cur_lines)
            cur_lines = [ln]
            cur_bytes = ln_bytes
        else:
            cur_lines.append(ln)
            cur_bytes += ln_bytes
    if cur_lines:
        chunks.append(cur_lines)

    if len(chunks) <= 1:
        return [card_json]

    total = len(chunks)
    base_title = ((card.get("header") or {}).get("title") or {}).get("content", "")
    out_cards: List[Dict[str, Any]] = []
    for idx, ch in enumerate(chunks, start=1):
        cloned = copy.deepcopy(card_json)
        header = cloned.setdefault("card", {}).setdefault("header", {})
        title_obj = header.setdefault("title", {"tag": "plain_text", "content": ""})
        title_obj["content"] = f"{base_title} [{idx}/{total}]".strip()
        cloned["card"]["elements"] = [
            {"tag": "div", "text": {"tag": "lark_md", "content": "\n".join(ch)}}
        ]
        out_cards.append(cloned)
    return out_cards


def _is_critical_card(card_json: Dict[str, Any], priority: str) -> bool:
    if str(priority).lower() == "critical":
        return True
    title = (((card_json.get("card") or {}).get("header") or {}).get("title") or {}).get("content", "")
    return any(tok in str(title) for tok in ("紧急风控", "集合竞价", "系统性熔断", "执行异常告警", "追踪止盈", "行情失真降级"))


def _claim_notify_slot(db_path: str, event_key: str, cooldown_sec: int) -> bool:
    init_db(db_path)
    now_ts = time.time()

    def _claim(conn):
        row = conn.execute(
            "SELECT status, updated_at, last_sent_at FROM notify_noise_state WHERE dedup_key = ?",
            (event_key,),
        ).fetchone()
        if row is not None:
            status = str(row["status"])
            upd = float(row["updated_at"] or 0.0)
            last_sent = float(row["last_sent_at"] or 0.0)
            if status == "IN_FLIGHT" and (now_ts - upd) < 60.0:
                return False
            if status == "SENT" and (now_ts - last_sent) < cooldown_sec:
                return False
        conn.execute(
            """
            INSERT INTO notify_noise_state (dedup_key, status, updated_at, last_sent_at)
            VALUES (?, 'IN_FLIGHT', ?, COALESCE((SELECT last_sent_at FROM notify_noise_state WHERE dedup_key = ?), 0.0))
            ON CONFLICT(dedup_key) DO UPDATE SET status='IN_FLIGHT', updated_at=excluded.updated_at;
            """,
            (event_key, now_ts, event_key),
        )
        return True

    return bool(run_write_tx(db_path, _claim))


def _mark_notify_sent(db_path: str, event_key: str) -> None:
    now_ts = time.time()

    def _done(conn):
        conn.execute(
            "UPDATE notify_noise_state SET status='SENT', updated_at=?, last_sent_at=? WHERE dedup_key=?",
            (now_ts, now_ts, event_key),
        )

    run_write_tx(db_path, _done)


def _release_notify_claim(db_path: str, event_key: str) -> None:
    def _rel(conn):
        conn.execute("DELETE FROM notify_noise_state WHERE dedup_key=? AND status='IN_FLIGHT'", (event_key,))

    run_write_tx(db_path, _rel)


def _format_market_light_label(market_light: Optional[str], target_positions: Optional[int]) -> str:
    """统一格式化三大指数 MarketLight 灯态展示文案，供 09:12 初选与 09:26 终审卡片复用。"""
    light_upper = str(market_light or "").strip().upper()
    if light_upper == "YELLOW":
        pos_desc = f"限 {target_positions} 只" if target_positions else "半仓"
        return f"🟡 YELLOW黄灯 ({pos_desc})"
    if light_upper == "RED":
        return "🔴 RED红灯 (熔断禁买)"
    if light_upper == "GREEN":
        pos_desc = f"满仓 {target_positions} 只" if target_positions else "满仓"
        return f"🟢 GREEN绿灯 ({pos_desc})"
    return "创业板综指站稳20MA上方"


def build_weekly_predecision_card(
    date_str: str,
    sells: List[Dict],
    buys: List[Dict],
    holds: List[Dict],
    backup_pool: Optional[List[Dict]] = None,
    market_light: Optional[str] = None,
    target_positions: Optional[int] = None,
    melt_status: str = "",
    is_freeze_buying: bool = False,
    evidence_warning: str = "",
    fee_warning: bool = False,
    account_guard_warning: str = "",
    mode: str = "WEEKLY",
) -> Dict[str, Any]:
    """场景 1 上半场（09:12）：盘前初选预决策名单卡片（兼容常规周调仓与周中空槽位补建仓）。"""
    settings = get_settings()
    keyword = getattr(settings, "FEISHU_KEYWORD", "AIStock")
    bench_text = _format_market_light_label(market_light, target_positions)
    is_fillin = str(mode or "WEEKLY").upper() == "MIDWEEK_FILLIN"
    card_title = (
        f"【{keyword} | 09:12 周中补建仓初选预决策】"
        if is_fillin
        else f"【{keyword} | 09:12 周调仓初选预决策】"
    )

    content_lines = [f"**预决策日期**: {date_str} | **市场灯态**: {bench_text}"]
    if is_fillin:
        content_lines.append("🧭 **模式**: 周中空槽位补建仓（**不动已有持仓，仅补空槽位**）")
    if is_freeze_buying:
        melt_desc = melt_status or "FULL_MELT"
        content_lines.append(
            f"🚨 **大盘系统性熔断生效中 ({melt_desc})**：本周买入已全面冻结，请勿逆势抄底，仅观察与执行持仓防守。\n"
        )
    elif account_guard_warning and str(account_guard_warning).strip():
        content_lines.append(
            f"🛡️ **【账户级连亏冷却护栏】**: {str(account_guard_warning).strip()}\n"
        )
    else:
        content_lines.append(
            "⏰ **盘前初选参考（请勿提前挂单）**：待 `09:26` 集合竞价开盘后，系统将完成跳空风险校准与顺延替补并推送最终调仓卡片。\n"
        )

    if sells:
        content_lines.append("**【初选拟卖出】**")
        for s in sells:
            reason = str(s.get("reason", "") or "").strip()
            reason_suffix = f" | 依据: {reason}" if reason else ""
            content_lines.append(
                f"• 拟卖出 `{s['code']}` {s['name']} ({s.get('industry', '')}) {s.get('shares', s.get('target_shares', 0))} 股{reason_suffix}"
            )
    if buys:
        content_lines.append("\n**【初选拟买入】(待 09:26 开盘价校准)**")
        for b in buys:
            sh = b.get("shares", b.get("target_shares", 0))
            pr = b.get("price", b.get("order_price", 0.0))
            sniper_info = f" | 狙击: {b['ideal_buy']}" if b.get("ideal_buy") else ""
            chip_info = f"\n  筹码/资金: {b['chip_warning']}" if b.get("chip_warning") else ""
            content_lines.append(
                f"• 拟买入 `{b['code']}` {b['name']} ({b.get('industry', '')}) 预估 {sh} 股 | 参考价: {pr}元 | 止损线: {b.get('stop_loss_price', 0.0)}元{sniper_info}{chip_info}"
            )
    elif not is_freeze_buying:
        content_lines.append("\n**【初选拟买入】**: 本周暂无新增买入标的（维持现有结构或空仓防守）")

    if holds:
        content_lines.append("\n**【拟维持持仓】(缓冲带内零磨损)**")
        for h in holds:
            content_lines.append(
                f"• 维持 `{h['code']}` {h['name']} ({h.get('industry', '')}) {h.get('shares', h.get('target_shares', 0))} 股"
            )

    if backup_pool and not is_freeze_buying and not (account_guard_warning and str(account_guard_warning).strip()):
        buy_codes = {str(b.get("code", "")) for b in buys}
        pool_preview = [c for c in backup_pool if str(c.get("code", "")) not in buy_codes][:5]
        if pool_preview:
            content_lines.append("\n**【09:26 跳空拦截顺延备选池 (Top-5)】**")
            for idx, c in enumerate(pool_preview, 1):
                c_price = float(c.get("price", 0.0))
                c_score = float(c.get("score", 0.0))
                content_lines.append(
                    f"• 备选{idx}: `{c.get('code', '')}` {c.get('name', '')} ({c.get('industry', '')}) | 昨收 {c_price:.2f}元 | Score {c_score:.4f}"
                )

    if evidence_warning and str(evidence_warning).strip():
        content_lines.append(f"\n⚠️ **【舆情/风险证据提示】**: {str(evidence_warning).strip()}")
    if fee_warning:
        content_lines.append("\n⚠️ **【免5佣金磨损提示】**: 存在单笔预估金额低于 15,000 元，请注意最低 5 元佣金磨损。")

    header_template = "orange" if (is_freeze_buying or bool(str(account_guard_warning or "").strip())) else "blue"
    return {
        "msg_type": "interactive",
        "card": {
            "config": {"wide_screen_mode": True},
            "header": {
                "title": {"tag": "plain_text", "content": card_title},
                "template": header_template,
            },
            "elements": [{"tag": "div", "text": {"tag": "lark_md", "content": "\n".join(content_lines)}}],
        },
    }


def build_weekly_rebalance_card(
    date_str: str,
    sells: List[Dict],
    buys: List[Dict],
    holds: List[Dict],
    evidence_warning: str = "",
    fee_warning: bool = False,
    market_light: Optional[str] = None,
    target_positions: Optional[int] = None,
    calibration_notes: Optional[List[str]] = None,
    account_guard_warning: str = "",
    mode: str = "WEEKLY",
) -> Dict[str, Any]:
    """场景 1：周频调仓/周中空槽位补建仓决策建议卡片（双票跨行业配置 + 灯态/淘汰依据/09:26开盘价校准）"""
    settings = get_settings()
    keyword = getattr(settings, "FEISHU_KEYWORD", "AIStock")
    bench_text = _format_market_light_label(market_light, target_positions)
    is_fillin = str(mode or "WEEKLY").upper() == "MIDWEEK_FILLIN"
    card_title = (
        f"【{keyword} | AI量化周中空槽位补建仓提醒】"
        if is_fillin
        else f"【{keyword} | AI量化策略周调仓提醒】"
    )

    content_lines = [f"**调仓日期**: {date_str} | **市场灯态**: {bench_text}\n"]
    if is_fillin:
        content_lines.append("🧭 **模式**: 周中空槽位补建仓（**维持现有持仓不动，仅跨行业补齐空槽位**）\n")
    if account_guard_warning and str(account_guard_warning).strip():
        content_lines.append(f"🛡️ **【账户级连亏冷却护栏】**: {str(account_guard_warning).strip()}\n")
    if sells:
        content_lines.append("**【卖出指令】**")
        for s in sells:
            reason = str(s.get("reason", "") or "").strip()
            reason_suffix = f" | 依据: {reason}" if reason else ""
            content_lines.append(
                f"• 卖出 `{s['code']}` {s['name']} ({s.get('industry','')}) 全清 {s.get('shares', s.get('target_shares', 0))} 股{reason_suffix}"
            )
    if buys:
        content_lines.append("\n**【买入指令】(申万一级跨行业配置)**")
        for b in buys:
            sh = b.get("shares", b.get("target_shares", 0))
            pr = b.get("price", b.get("order_price", 0.0))
            price_label = "今开校准价" if b.get("open_calibrated") else "参考价"
            gap_str = ""
            if b.get("open_gap_pct") is not None:
                gap_str = f" (竞价{float(b['open_gap_pct']):+.2f}%)"
            sniper_info = f" | 狙击: {b['ideal_buy']} | 止盈: {b['take_profit']}" if b.get("ideal_buy") else ""
            chip_info = f"\n  筹码/资金: {b['chip_warning']}" if b.get("chip_warning") else ""
            content_lines.append(
                f"• 买入 `{b['code']}` {b['name']} ({b.get('industry','')}) 申报 {sh} 股 | {price_label}: {pr}元{gap_str} | 止损线: {b['stop_loss_price']}元{sniper_info}{chip_info}"
            )
    if holds:
        content_lines.append("\n**【维持持仓标的】(缓冲带内零磨损)**")
        for h in holds:
            content_lines.append(f"• 维持 `{h['code']}` {h['name']} ({h.get('industry','')}) {h.get('shares', h.get('target_shares', 0))} 股")
    if calibration_notes:
        content_lines.append("\n⚡ **【09:26 集合竞价校准与跳空风控】**")
        for note in calibration_notes:
            content_lines.append(f"• {note}")
    if evidence_warning and str(evidence_warning).strip():
        content_lines.append(f"\n⚠️ **【舆情/风险证据提示】**: {str(evidence_warning).strip()}")
    if fee_warning:
        content_lines.append("\n⚠️ **【免5佣金磨损提示】**: 存在单笔建议金额低于 15,000 元，请注意最低 5 元佣金带来的摩擦成本。")

    return {
        "msg_type": "interactive",
        "card": {
            "config": {"wide_screen_mode": True},
            "header": {"title": {"tag": "plain_text", "content": card_title}},
            "elements": [{"tag": "div", "text": {"tag": "lark_md", "content": "\n".join(content_lines)}}]
        }
    }


def build_stop_loss_card(
    stock_code: str,
    stock_name: str,
    loss_pct: float,
    mode: str,
    shares: int,
    is_breakeven: bool = False,
) -> Dict[str, Any]:
    """场景 2 & 场景 3：历史底仓盘中硬止损/保本止损 或 T日新仓次日早盘集合竞价强平卡片"""
    settings = get_settings()
    keyword = getattr(settings, "FEISHU_KEYWORD", "AIStock")
    is_intraday = mode == "INTRADAY_MARKET_ORDER"
    if is_breakeven:
        title = f"【{keyword} | 🛡️保本止损离场提醒】"
        action = f"请以【即时市价申报】平仓卖出 {shares} 股，锁定本金安全！" if is_intraday else f"请于 09:15-09:25 集合竞价卖出 {shares} 股，锁定本金安全！"
        body = (
            f"**触发标的**: `{stock_code}` {stock_name}\n"
            f"**当前盈亏**: {loss_pct*100:+.2f}%（曾浮盈 >= +10%，止损线已自动上移至成本保本位）\n"
            f"**执行指令**: {action}\n"
            "**说明**: 本次属于保本止损离场，不计入账户连亏冷却计数。"
        )
        return {
            "msg_type": "interactive",
            "card": {
                "config": {"wide_screen_mode": True},
                "header": {"title": {"tag": "plain_text", "content": title}, "template": "orange"},
                "elements": [{"tag": "div", "text": {"tag": "lark_md", "content": body}}],
            },
        }

    title = f"【{keyword} | 紧急风控强平预警】" if is_intraday else f"【{keyword} | 集合竞价刚性强平通知】"
    action = f"请以【即时市价申报】立即清仓卖出 {shares} 股！" if is_intraday else f"请于 09:15-09:25 集合竞价挂单【跌停价/市价】全额卖出 {shares} 股！"

    return {
        "msg_type": "interactive",
        "card": {
            "config": {"wide_screen_mode": True},
            "header": {"title": {"tag": "plain_text", "content": title}},
            "elements": [{
                "tag": "div",
                "text": {"tag": "lark_md", "content": f"**预警标的**: `{stock_code}` {stock_name}\n**当前跌幅**: {loss_pct*100:.2f}%\n**执行指令**: {action}\n**斩断深度回撤，绝不心存侥幸！**"}
            }]
        }
    }


def build_stop_loss_near_card(
    stock_code: str,
    stock_name: str,
    loss_pct: float,
    current_price: float,
    stop_loss_price: float,
    stop_threshold_pct: float = -0.08,
) -> Dict[str, Any]:
    """盘中三态止损逼近黄牌预警卡片（SAFE -> NEAR 边沿触发，提前提示尚未触线）。"""
    settings = get_settings()
    keyword = getattr(settings, "FEISHU_KEYWORD", "AIStock")
    buf_pct = ((current_price - stop_loss_price) / current_price * 100.0) if current_price > 0 else 0.0
    content = (
        f"**关注标的**: `{stock_code}` {stock_name}\n"
        f"**当前浮亏**: {loss_pct*100:.2f}%（逼近 {stop_threshold_pct*100:.1f}% 硬止损线）\n"
        f"**现价 / 硬止损价**: ¥{current_price:.2f} / ¥{stop_loss_price:.2f}（剩余安全垫约 **{buf_pct:+.2f}%**）\n"
        f"**操作提示**: 🟡 尚未触及刚性强平线，请密切关注盘面承接；若继续下破 ¥{stop_loss_price:.2f} 将立即触发红色强平警报。"
    )
    return {
        "msg_type": "interactive",
        "card": {
            "config": {"wide_screen_mode": True},
            "header": {
                "title": {"tag": "plain_text", "content": f"【{keyword} | 🟡盘中逼近止损黄牌预警】"},
                "template": "orange",
            },
            "elements": [{"tag": "div", "text": {"tag": "lark_md", "content": content}}],
        },
    }


def _format_three_indices_lines(
    indices: Optional[Dict[str, Any]],
    market_light: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """格式化沪深创三大指数 20MA 与 MarketLight 评分明细行。"""
    lines: List[str] = []
    if isinstance(indices, dict):
        for key, label, code in (
            ("sh_index", "上证指数", "000001.SH"),
            ("sz_index", "深证成指", "399001.SZ"),
            ("cyb_index", "创业板综指", "399102.SZ"),
        ):
            idx = indices.get(key)
            if not isinstance(idx, dict):
                continue
            close_v = idx.get("close")
            ma20_v = idx.get("ma20")
            if close_v is None or ma20_v is None:
                continue
            try:
                c_f = float(close_v)
                m_f = float(ma20_v)
            except (TypeError, ValueError):
                continue
            is_broken = bool(idx.get("is_melted")) if idx.get("is_melted") is not None else (c_f < m_f)
            chg = idx.get("change_pct")
            chg_part = ""
            if chg is not None:
                try:
                    chg_part = f"，日涨跌 {float(chg):+.2f}%"
                except (TypeError, ValueError):
                    chg_part = ""
            lines.append(
                f"• **{label} (`{code}`)**: {c_f:.2f} vs 20MA {m_f:.2f}（{'🔴 跌破' if is_broken else '🟢 站上'}{chg_part}）"
            )
    if isinstance(market_light, dict) and market_light.get("score") is not None:
        try:
            ml_light = str(market_light.get("light") or "RED").upper()
            score_f = float(market_light["score"])
            breadth_part = ""
            if market_light.get("limit_up_count") is not None:
                up_n = int(market_light.get("limit_up_count") or 0)
                dn_n = int(market_light.get("limit_down_count") or 0)
                bk_n = int(market_light.get("limit_break_count") or 0)
                breadth_part = f"（涨停 {up_n} / 跌停 {dn_n} / 炸板 {bk_n}）"
            lines.append(f"• **大盘灯态评分**: `{ml_light}` {score_f:.1f} 分{breadth_part}")
        except (TypeError, ValueError):
            pass
    return lines


def build_eod_holding_health_card(
    date_str: str,
    market_light: str,
    items: List[Dict[str, Any]],
    evidence_warning: str = "",
    *,
    indices: Optional[Dict[str, Any]] = None,
    market_light_detail: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """每日 18:00 持仓盘后健康体检卡片（Alert-First 红/橙/绿分级，周二~周五零盲区）。"""
    settings = get_settings()
    keyword = getattr(settings, "FEISHU_KEYWORD", "AIStock")

    high_items = [x for x in items if x.get("level") == "HIGH_RISK"]
    watch_items = [x for x in items if x.get("level") == "WATCH"]
    healthy_items = [x for x in items if x.get("level") == "HEALTHY"]

    if high_items:
        template = "red"
        title = f"【{keyword} | 🔴18:00 持仓盘后体检·高危预警】"
    elif watch_items:
        template = "orange"
        title = f"【{keyword} | 🟡18:00 持仓盘后体检·观察提示】"
    else:
        template = "green"
        title = f"【{keyword} | 🟢18:00 持仓盘后体检·全仓健康】"

    bench_text = _format_market_light_label(market_light, None)
    lines = [
        f"**体检日期**: {date_str} | **大盘灯态**: {bench_text}",
        f"**全仓诊断**: 共 {len(items)} 只持仓（🔴 高危 {len(high_items)} 只 | 🟡 观察 {len(watch_items)} 只 | 🟢 健康 {len(healthy_items)} 只）",
    ]
    idx_lines = _format_three_indices_lines(indices, market_light_detail)
    if idx_lines:
        lines.append("\n**【三大核心指数 20MA 状态】**")
        lines.extend(idx_lines)
    if high_items:
        lines.append(
            "🚨 **高危联动提示**：以下标的存在重大利空公告或「收盘破 MA20 + 资金净流出共振」，请您今夜结合盘面人工拍板；**系统已同步登记至次日 `09:15` 集合竞价离场提醒清单**。"
        )
    lines.append("")

    ordered = high_items + watch_items + healthy_items
    for it in ordered:
        lvl = it.get("level", "HEALTHY")
        badge = "🔴高危" if lvl == "HIGH_RISK" else ("🟡观察" if lvl == "WATCH" else "🟢健康")
        code = it.get("code", "")
        name = it.get("name", code)
        close_p = float(it.get("close", 0.0))
        pnl_pct = float(it.get("pnl_pct", 0.0))
        buf_pct = float(it.get("stop_buffer_pct", 0.0))
        ma20 = it.get("ma20")
        cmf20 = it.get("cmf20")
        ma20_txt = f"MA20 ¥{float(ma20):.2f}({'破位' if close_p < float(ma20) else '上方'})" if ma20 else "MA20 缺失"
        cmf_txt = f"CMF20 {float(cmf20):+.2f}" if cmf20 is not None else "CMF20 缺失"
        reasons = "；".join(it.get("reasons") or []) or "趋势与资金健康"
        advice = str(it.get("advice", "继续持有并严守硬止损"))
        ev_lines: List[str] = []
        for ev in (it.get("risk_evidence") or [])[:2]:
            ev_title = str(ev.get("title", "") or "").strip()
            ev_time = str(ev.get("publish_time", "") or "").strip()
            ev_url = str(ev.get("url", "") or "").strip()
            if ev_title:
                title_md = f"[{ev_title}]({ev_url})" if ev_url else ev_title
                time_part = f" ({ev_time})" if ev_time else ""
                ev_lines.append(f"  📰 关联公告: {title_md}{time_part}")
        ev_block = ("\n" + "\n".join(ev_lines)) if ev_lines else ""
        td = it.get("thesis_drift") if isinstance(it.get("thesis_drift"), dict) else None
        td_line = f"\n  🧭 逻辑核验: {td.get('badge', '')} {td.get('summary', '')}" if td and td.get("summary") else ""
        lines.append(
            f"• **{badge}** `{code}` {name} | 现价 ¥{close_p:.2f} (浮盈 {pnl_pct:+.2f}% / 止损垫 {buf_pct:+.2f}%)\n"
            f"  指标: {ma20_txt} | {cmf_txt} | 诊断: {reasons}{td_line}{ev_block}\n"
            f"  **建议**: {advice}"
        )

    if evidence_warning and str(evidence_warning).strip():
        lines.append(f"\n⚠️ **【数据受限提示】**: {str(evidence_warning).strip()}")

    return {
        "msg_type": "interactive",
        "card": {
            "config": {"wide_screen_mode": True},
            "header": {
                "title": {"tag": "plain_text", "content": title},
                "template": template,
            },
            "elements": [{"tag": "div", "text": {"tag": "lark_md", "content": "\n".join(lines)}}],
        },
    }


def build_eod_auction_exit_card(
    date_str: str,
    exits: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """次日 09:15 个股盘后高危（24h 利空公告 / 破 MA20 + CMF-20 派发）集合竞价离场提醒卡片。"""
    settings = get_settings()
    keyword = getattr(settings, "FEISHU_KEYWORD", "AIStock")
    lines = [
        f"**触发基准日**: {date_str} 盘后高危体检",
        "**执行窗口**: 今日早盘 `09:15 - 09:25` 集合竞价阶段（请结合最新集合竞价最终拍板）\n",
        "**【建议集合竞价离场标的】**",
    ]
    for ex in exits:
        code = ex.get("code", "")
        name = ex.get("name", code)
        shares = int(ex.get("shares", 0))
        close_p = float(ex.get("close", 0.0))
        pnl_pct = float(ex.get("pnl_pct", 0.0))
        reason = str(ex.get("reason", "破位派发或重大利空"))
        lines.append(
            f"• 卖出 `{code}` {name} | 持仓 {shares} 股 | 昨收 ¥{close_p:.2f} (浮盈 {pnl_pct:+.2f}%)\n"
            f"  **高危依据**: {reason}"
        )
    lines.append("\n🛡️ 离场标的将自动记入单标的冷静期锁，防止短期内重复买回。")
    return {
        "msg_type": "interactive",
        "card": {
            "config": {"wide_screen_mode": True},
            "header": {
                "title": {"tag": "plain_text", "content": f"【{keyword} | 🚨09:15 高危持仓集合竞价离场提醒】"},
                "template": "red",
            },
            "elements": [{"tag": "div", "text": {"tag": "lark_md", "content": "\n".join(lines)}}],
        },
    }


def build_model_guardian_card(
    date_str: str,
    status: str,
    mean_rank_ic: Optional[float],
    weekly_ics: List[Dict[str, Any]],
    advice: str = "",
) -> Dict[str, Any]:
    """周日模型健康哨兵 (Guardian) 衰减预警卡片：提醒在本地高内存 PC 重训并同步 lgb_model.txt。"""
    settings = get_settings()
    keyword = getattr(settings, "FEISHU_KEYWORD", "AIStock")
    st = str(status or "watch").lower()
    is_retired = st == "retired"
    template = "red" if is_retired else "orange"
    badge = "🔴 建议重训 (RETIRED)" if is_retired else "🟡 观察预警 (WATCH)"
    ic_str = f"{mean_rank_ic:+.4f}" if mean_rank_ic is not None else "N/A"
    lines = [
        f"**巡检日期**: {date_str} | **模型状态**: {badge}",
        f"**近 {len(weekly_ics)} 周滚动样本外 RankIC 均值**: `{ic_str}`\n",
        "**【近四周样本外 RankIC 明细】**",
    ]
    for wk in weekly_ics:
        w_date = wk.get("date", "")
        w_ic = wk.get("rank_ic")
        w_n = wk.get("samples", 0)
        ic_fmt = f"{float(w_ic):+.4f}" if w_ic is not None else "N/A"
        lines.append(f"• {w_date} 截面 ({w_n} 只): RankIC = `{ic_fmt}`")
    action_text = advice or (
        "请在本机高内存 PC 上运行 `python scripts/sync_and_retrain_local.py` 完成全量增量重训，并将新版 `storage/models/lgb_model.txt` 同步至云端（切勿在 1.7GB 云主机直接重训）。"
    )
    lines.append(f"\n📌 **【运维建议】**: {action_text}")
    return {
        "msg_type": "interactive",
        "card": {
            "config": {"wide_screen_mode": True},
            "header": {
                "title": {"tag": "plain_text", "content": f"【{keyword} | {'🔴' if is_retired else '🟡'}模型健康哨兵预警】"},
                "template": template,
            },
            "elements": [{"tag": "div", "text": {"tag": "lark_md", "content": "\n".join(lines)}}],
        },
    }


def build_circuit_breaker_card(
    date_str: str,
    index_close: float,
    index_ma20: float,
    actions: List[Dict],
    *,
    indices: Optional[Dict[str, Any]] = None,
    market_light: Optional[Dict[str, Any]] = None,
    exec_date_str: Optional[str] = None,
) -> Dict[str, Any]:
    """场景 4：大盘系统性熔断防守减仓/清仓卡片（展示三大指数明细与执行窗口）"""
    settings = get_settings()
    keyword = getattr(settings, "FEISHU_KEYWORD", "AIStock")
    if exec_date_str:
        date_line = f"**核算基准日**: {date_str} 盘后 | **执行窗口**: 今日 ({exec_date_str}) 09:15–09:25 集合竞价"
    else:
        date_line = f"**核算基准日**: {date_str} 盘后"

    content_lines = [date_line]
    idx_lines = _format_three_indices_lines(indices, market_light)
    if idx_lines:
        content_lines.append("\n**【三大核心指数 20MA 状态】**")
        content_lines.extend(idx_lines)
        content_lines.append("")
    else:
        content_lines.append(f"**创业板综指 (399102.SZ)**: {index_close:.2f} (跌破 20MA {index_ma20:.2f})")

    content_lines.append("**状态**: 新买入全面冻结 (0%)，闲置现金严禁抄底！存量老仓按防守规则分流（上限 50%）。\n")
    content_lines.append("**【在手标的执行计划】**")

    if actions:
        for act in actions:
            a_type = act.get("action")
            if a_type == "AUCTION_CLEAR":
                action_name = "集合竞价全额清仓"
            elif a_type == "AUCTION_HALF_REDUCE":
                action_name = "集合竞价半仓减持"
            elif act.get("washout_guard"):
                action_name = "提级风控至 -4%（防洗盘暂不清仓）"
            else:
                action_name = "提级风控至 -4%"
            c_code = act.get("code", act.get("stock_code", ""))
            content_lines.append(f"• `{c_code}` {act.get('name','')} -> **{action_name}**")
            desc_txt = str(act.get("description") or "").strip()
            if desc_txt:
                content_lines.append(f"  依据: {desc_txt}")
    else:
        content_lines.append("• 当前无在手持仓防守指令（维持空仓/现金观望）")

    return {
        "msg_type": "interactive",
        "card": {
            "config": {"wide_screen_mode": True},
            "header": {"title": {"tag": "plain_text", "content": f"【{keyword} | 大盘系统性熔断启动】"}},
            "elements": [{"tag": "div", "text": {"tag": "lark_md", "content": "\n".join(content_lines)}}]
        }
    }


def build_trailing_profit_card(
    stock_code: str,
    stock_name: str,
    max_gain_pct: float,
    drawdown_pct: float,
    shares: int
) -> Dict[str, Any]:
    """场景：单票浮盈突破 15% 后自高点回撤 >= 5% 触发追踪止盈卡片"""
    settings = get_settings()
    keyword = getattr(settings, "FEISHU_KEYWORD", "AIStock")
    return {
        "msg_type": "interactive",
        "card": {
            "config": {"wide_screen_mode": True},
            "header": {
                "title": {"tag": "plain_text", "content": f"【{keyword} | 追踪止盈平仓提醒】"},
                "template": "orange"
            },
            "elements": [{
                "tag": "div",
                "text": {
                    "tag": "lark_md",
                    "content": (
                        f"**止盈标的**: `{stock_code}` {stock_name}\n"
                        f"**最高浮盈**: +{max_gain_pct*100:.2f}% | **自高点回撤**: -{drawdown_pct*100:.2f}%\n"
                        f"**执行指令**: 请及时平仓止盈 {shares} 股，锁定超额收益！"
                    )
                }
            }]
        }
    }


def build_intraday_heartbeat_card(
    timestamp_str: str,
    total_asset: float,
    cash: float,
    positions_details: List[Dict[str, Any]],
    alerts_count: int = 0,
    interval_minutes: int = 5,
    *,
    watchlist_details: Optional[List[Dict[str, Any]]] = None,
    market_light: Optional[str] = None,
) -> Dict[str, Any]:
    """场景：盘中持仓与自选观察池定时巡检心跳播报卡片 (默认每 5 分钟)"""
    settings = get_settings()
    keyword = getattr(settings, "FEISHU_KEYWORD", "AIStock")
    status_text = f"🚨 触发 {alerts_count} 条风控预警" if alerts_count > 0 else "🟢 全仓风控安全"
    template = "red" if alerts_count > 0 else "blue"

    light_suffix = f" | **大盘灯态**: {_format_market_light_label(market_light, None)}" if market_light else ""
    content_lines = [
        f"**巡检时间**: {timestamp_str}{light_suffix}",
        f"**账户总资产**: ¥{total_asset:,.2f} | **可用现金**: ¥{cash:,.2f}",
        f"**持仓标的数**: {len(positions_details)} 只 | **风控状态**: {status_text}\n",
        "**【在手持仓实时风控明细】**"
    ]
    if positions_details:
        for item in positions_details:
            code = item.get("code", "")
            name = item.get("name", "标的")
            curr_p = float(item.get("current_price", 0.0))
            cost_p = float(item.get("cost_price", 0.0))
            stop_p = float(item.get("stop_loss_price", round(cost_p * (1.0 + settings.STOP_LOSS_THRESHOLD), 2)))
            buf_pct = float(item.get("buffer_pct", 0.0))
            pnl_pct = float(item.get("pnl_pct", 0.0))
            pnl_amt = float(item.get("pnl_amount", 0.0))
            shares = int(item.get("total_shares", 0))
            lock_tag = "🔒T+1锁定" if item.get("lock_status") == "T1_LOCKED" else "🔓可用可卖"
            risk_tag = "🚨预警" if item.get("is_alert") else "🟢安全"
            content_lines.append(
                f"• `{code}` **{name}** ({shares}股) | 现价: ¥{curr_p:.2f} (成本 ¥{cost_p:.2f}, 浮盈: {pnl_pct:+.2f}% / ¥{pnl_amt:+,.2f})\n"
                f"  止损线: ¥{stop_p:.2f} (缓冲: {buf_pct:+.2f}%) | {lock_tag} | {risk_tag}"
            )
    else:
        content_lines.append("• 当前空仓防守（0 只实盘持仓）")

    if watchlist_details:
        content_lines.append("\n**【自选观察池实时跟踪】(仅观察，不计入实盘资产)**")
        for w in watchlist_details:
            w_code = w.get("code", "")
            w_name = w.get("name", w_code)
            w_badge = str(w.get("grade_badge") or "⚪ 待评级")
            w_score = w.get("midterm_score")
            score_str = f" {float(w_score):.0f}分" if w_score is not None else ""
            w_curr = float(w.get("current_price") or 0.0)
            w_day = w.get("day_change_pct")
            day_str = f"{float(w_day):+.2f}%" if w_day is not None else "-"
            w_chg = float(w.get("watch_change_pct") or 0.0)
            watch_str = f"{w_chg:+.2f}%"
            w_buy = w.get("ideal_buy")
            w_dist = w.get("dist_to_buy_pct")
            if w_buy is not None and float(w_buy) > 0:
                dist_part = f" (距买点 {float(w_dist):+.2f}%)" if w_dist is not None else ""
                sniper_str = f"¥{float(w_buy):.2f}{dist_part}"
            else:
                sniper_str = "待评级"
            w_stop = w.get("stop_loss")
            stop_str = f"¥{float(w_stop):.2f}" if (w_stop is not None and float(w_stop) > 0) else "-"
            st_tag = str(w.get("status_tag") or "👀 跟踪中")
            content_lines.append(
                f"• `{w_code}` **{w_name}** [{w_badge}{score_str}] | 现价: ¥{w_curr:.2f} (日涨跌 {day_str} / 距关注 {watch_str})\n"
                f"  狙击参考: {sniper_str} | 止损参考: {stop_str} | 状态: **{st_tag}**"
            )

    return {
        "msg_type": "interactive",
        "card": {
            "config": {"wide_screen_mode": True},
            "header": {
                "title": {"tag": "plain_text", "content": f"【{keyword} | 盘中持仓巡检播报 (每{interval_minutes}分钟)】"},
                "template": template
            },
            "elements": [{
                "tag": "div",
                "text": {"tag": "lark_md", "content": "\n".join(content_lines)}
            }]
        }
    }


def build_watchlist_sniper_alert_card(
    item: Dict[str, Any],
    *,
    mode: str = "TRIGGER",
) -> Dict[str, Any]:
    """自选观察股盘中狙击触发 (TRIGGER) 与失效撤回 (INVALIDATE) 独立提醒卡片。"""
    settings = get_settings()
    keyword = getattr(settings, "FEISHU_KEYWORD", "AIStock")
    code = str(item.get("code") or "")
    name = str(item.get("name") or code)
    ind = str(item.get("industry") or "")
    badge = str(item.get("grade_badge") or item.get("grade") or "")
    score = item.get("midterm_score")
    score_part = f" · {float(score):.0f}分" if score is not None else ""
    curr_p = float(item.get("current_price") or 0.0)
    day_chg = item.get("day_change_pct")
    day_str = f"{float(day_chg):+.2f}%" if day_chg is not None else "N/A"
    ts_str = str(item.get("timestamp") or "")
    ml_lbl = _format_market_light_label(item.get("market_light"), None)

    if str(mode or "TRIGGER").upper() == "INVALIDATE":
        inv_type = str(item.get("invalidation_type") or "机会失效")
        trig_p = item.get("trigger_price")
        trig_str = f"¥{float(trig_p):.2f}" if trig_p is not None else "N/A"
        reason = str(item.get("reason") or "盘面已脱离有效买点区间")
        lines = [
            f"**撤回时间**: {ts_str} | **大盘灯态**: {ml_lbl}",
            f"**观察标的**: `{code}` **{name}** ({ind}) | [{badge}{score_part}]",
            f"**失效类型**: **{inv_type}**",
            f"**现价 / 早先触发价**: ¥{curr_p:.2f} (日涨跌 {day_str}) / {trig_str}",
            f"**失效原因**: {reason}",
            "\n⛔ **今日早先的狙击提醒已作废，请勿跟进追高或抄底！**",
        ]
        return {
            "msg_type": "interactive",
            "card": {
                "config": {"wide_screen_mode": True},
                "header": {
                    "title": {"tag": "plain_text", "content": f"【{keyword} | ⛔自选观察股·狙击失效请勿跟进】"},
                    "template": "orange",
                },
                "elements": [{"tag": "div", "text": {"tag": "lark_md", "content": "\n".join(lines)}}],
            },
        }

    stop_p = item.get("stop_loss")
    entry_upper = item.get("entry_upper")
    chase_cap = item.get("chase_cap")
    ideal_buy = item.get("ideal_buy")
    band_str = (
        f"¥{float(stop_p):.2f} ~ ¥{float(entry_upper):.2f}"
        if (stop_p is not None and entry_upper is not None)
        else (f"<= ¥{float(entry_upper):.2f}" if entry_upper is not None else "以盘后狙击价为准")
    )
    chase_str = f"¥{float(chase_cap):.2f}" if chase_cap is not None else "理想买点 +2%"
    hint = str(item.get("price_cap_hint") or "").strip()
    lines = [
        f"**触发时间**: {ts_str} | **大盘灯态**: {ml_lbl}",
        f"**观察标的**: `{code}` **{name}** ({ind}) | [{badge}{score_part}]",
        f"**当前现价**: ¥{curr_p:.2f} (日涨跌 {day_str} | 盘后理想狙击 ¥{float(ideal_buy):.2f})" if ideal_buy else f"**当前现价**: ¥{curr_p:.2f} (日涨跌 {day_str})",
        f"**有效买价区间**: **{band_str}**（涨超 **{chase_str}** 请勿追高）",
        f"**参考止损位**: ¥{float(stop_p):.2f}" if stop_p is not None else "**参考止损位**: 以盘后评级为准",
    ]
    if hint:
        lines.append(f"⚠️ **小资金提示**: {hint}")
    lines.append("\n🧭 *本提醒仅面向观察池（不占用实盘槽位）；若盘中拉飞超过防追高上限或破位急跌，系统会自动补发失效撤回提醒。*")
    return {
        "msg_type": "interactive",
        "card": {
            "config": {"wide_screen_mode": True},
            "header": {
                "title": {"tag": "plain_text", "content": f"【{keyword} | 🎯自选观察股·盘中狙击区触发】"},
                "template": "green",
            },
            "elements": [{"tag": "div", "text": {"tag": "lark_md", "content": "\n".join(lines)}}],
        },
    }


def build_portfolio_sync_card(
    total_asset: float,
    cash: float,
    positions_count: int,
    action_desc: Optional[str] = None,
    positions: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """实盘账本同步成功确认卡片"""
    settings = get_settings()
    keyword = getattr(settings, "FEISHU_KEYWORD", "AIStock")
    lines = []
    if action_desc:
        lines.append(f"**本次变更**: {action_desc}")
    lines.extend([
        f"**当前总资产**: {total_asset:,.2f} 元",
        f"**可用现金**: {cash:,.2f} 元",
        f"**在手持仓标的数**: {positions_count} 只"
    ])
    if positions:
        stop_pct_label = f"{settings.STOP_LOSS_THRESHOLD * 100:.1f}".rstrip("0").rstrip(".")
        lines.append("\n**【当前在手持仓】**")
        for code, pos in positions.items():
            name = pos.get("name", pos.get("stock_name", "自选股"))
            shares = int(pos.get("total_shares", pos.get("shares", 0)))
            cost_p = float(pos.get("cost_price", 0.0))
            stop_p = float(pos.get("stop_loss_price", round(cost_p * (1.0 + settings.STOP_LOSS_THRESHOLD), 2)))
            lock_tag = "🔒T+1锁定" if pos.get("lock_status") == "T1_LOCKED" else "🔓可用可卖"
            lines.append(f"• `{code}` {name} | {shares}股 | 成本 ¥{cost_p:.2f} | {stop_pct_label}%止损 ¥{stop_p:.2f} | {lock_tag}")
    lines.append("盘中风控与止损监控已同步生效。")

    return {
        "msg_type": "interactive",
        "card": {
            "config": {"wide_screen_mode": True},
            "header": {"title": {"tag": "plain_text", "content": f"【{keyword} | 实盘账本同步成功】"}},
            "elements": [{
                "tag": "div",
                "text": {"tag": "lark_md", "content": "\n".join(lines)}
            }]
        }
    }


def build_watchlist_opportunity_card(
    date_str: str,
    market_light: str,
    promoted_items: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """场景：自选观察股新晋升 🟢A级 买点机会提醒卡片（仅作辅助决策，不自动下单）"""
    settings = get_settings()
    keyword = getattr(settings, "FEISHU_KEYWORD", "AIStock")
    ml = str(market_light or "GREEN").upper()
    ml_lbl = "🟢 绿灯" if ml == "GREEN" else ("🟡 黄灯" if ml == "YELLOW" else "🔴 红灯")

    lines = [
        f"**评估日期**: {date_str} | **大盘灯态**: {ml_lbl}",
        f"**触发数量**: **{len(promoted_items)} 只** 观察股新晋升 **🟢 A级（建议关注买入）**\n",
    ]
    for it in promoted_items:
        code = str(it.get("code") or "")
        name = str(it.get("name") or code)
        ind = str(it.get("industry") or "其他")
        src = "AI推荐" if str(it.get("source") or "").upper() == "AI_RECOMMENDED" else "自选"
        px = float(it.get("current_price") or 0.0)
        ideal_buy = float(it.get("ideal_buy") or px)
        sec_buy = float(it.get("secondary_buy") or px)
        sl = float(it.get("stop_loss") or 0.0)
        rank = it.get("model_rank")
        total = it.get("model_total")
        rank_pct = it.get("model_rank_pct")
        score = it.get("model_score")
        rank_txt = (
            f"#{rank}/{total} (前{float(rank_pct)*100:.1f}%)"
            if rank is not None and total and rank_pct is not None
            else (f"#{rank}" if rank is not None else "-")
        )
        score_txt = f"{float(score):.4f}" if score is not None else "-"
        ma20 = it.get("ma20")
        cmf20 = it.get("cmf20")
        ma20_txt = f"¥{float(ma20):.2f}" if ma20 is not None else "-"
        cmf_txt = f"{float(cmf20):+.2f}" if cmf20 is not None else "-"
        tags = str(it.get("strategy_tags") or "-")
        hint = str(it.get("price_cap_hint") or "").strip()

        lines.append(f"**🟢 `{code}` {name}**（{ind} | 来源：{src}）")
        mt_score = it.get("midterm_score")
        sb = it.get("score_breakdown") if isinstance(it.get("score_breakdown"), dict) else None
        if mt_score is not None:
            sb_txt = (
                f"（质地{sb.get('fundamental', 0):.0f}/趋势{sb.get('trend', 0):.0f}/资金{sb.get('capital', 0):.0f}/买点模型{sb.get('entry_model', 0):.0f}）"
                if sb
                else ""
            )
            lines.append(f"• 中线综合分: **`{float(mt_score):.1f}/100`** {sb_txt}")
        lines.append(f"• 现价: `¥{px:.2f}` | 模型排名: `{rank_txt}` | 得分: `{score_txt}`")
        lines.append(f"• 狙击买点: `¥{ideal_buy:.2f}` | 次选: `¥{sec_buy:.2f}` | 参考止损: `¥{sl:.2f}`")
        lines.append(f"• 趋势资金: MA20 `{ma20_txt}` / CMF20 `{cmf_txt}` | 共振: {tags}")
        if hint:
            lines.append(f"• 提示: {hint}")
        lines.append("")

    lines.append(
        "> ⚠️ **独立隔离声明**：仅作观察池买点机会参考，**不会自动下单**，也不占用实盘 2 票槽位。"
        "如需建仓，请登录 Web 控制台 Tab 1 点击「转入实盘买入表单」。"
    )

    return {
        "msg_type": "interactive",
        "card": {
            "config": {"wide_screen_mode": True},
            "header": {
                "title": {
                    "tag": "plain_text",
                    "content": f"【{keyword}】👀 观察池买点机会提醒 | {len(promoted_items)} 只晋升 🟢A级 ({date_str})",
                },
                "template": "green",
            },
            "elements": [{
                "tag": "div",
                "text": {"tag": "lark_md", "content": "\n".join(lines)},
            }],
        },
    }


def build_task_completion_card(
    task_id: str,
    task_name: str,
    duration_sec: float,
    summary: str,
    metrics: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    """场景：定时调度任务执行成功通知卡片"""
    settings = get_settings()
    keyword = getattr(settings, "FEISHU_KEYWORD", "AIStock")
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    content_lines = [
        f"**任务名称**: `{task_name}` (`{task_id}`)",
        f"**完成时间**: {now_str}",
        f"**执行耗时**: {duration_sec:.2f} 秒",
        "**执行状态**: 🟢 **执行成功**",
        f"**结果摘要**: {summary}"
    ]
    if metrics:
        content_lines.append("\n**【关键指标 / 产物详情】**")
        for k, v in metrics.items():
            content_lines.append(f"• **{k}**: {v}")

    return {
        "msg_type": "interactive",
        "card": {
            "config": {"wide_screen_mode": True},
            "header": {
                "title": {"tag": "plain_text", "content": f"【{keyword} | 定时任务完成】"},
                "template": "green"
            },
            "elements": [{
                "tag": "div",
                "text": {"tag": "lark_md", "content": "\n".join(content_lines)}
            }]
        }
    }


def build_task_error_card(
    task_id: str,
    task_name: str,
    error_msg: str,
    detail_trace: str = ""
) -> Dict[str, Any]:
    """场景：定时调度任务执行失败告警卡片"""
    settings = get_settings()
    keyword = getattr(settings, "FEISHU_KEYWORD", "AIStock")
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    trace_snippet = detail_trace[-800:] if len(detail_trace) > 800 else detail_trace

    content_lines = [
        f"**告警任务**: 🚨 `{task_name}` (`{task_id}`)",
        f"**发生时间**: {now_str}",
        "**执行状态**: 🔴 **执行异常中断**",
        f"**错误描述**: {error_msg}\n"
    ]
    if trace_snippet:
        content_lines.append(f"**【错误日志堆栈】**\n```text\n{trace_snippet}\n```")
    content_lines.append("**建议排查**: 请登录 Web 控制台 Tab 6 查看完整日志流。")

    return {
        "msg_type": "interactive",
        "card": {
            "config": {"wide_screen_mode": True},
            "header": {
                "title": {"tag": "plain_text", "content": f"【{keyword} | 🚨定时任务执行异常告警】"},
                "template": "red"
            },
            "elements": [{
                "tag": "div",
                "text": {"tag": "lark_md", "content": "\n".join(content_lines)}
            }]
        }
    }


def notify_task_finished(
    task_id: str,
    task_name: str,
    success: bool,
    duration_sec: float,
    summary: str,
    error_msg: Optional[str] = None,
    metrics: Optional[Dict[str, Any]] = None,
    detail_trace: str = ""
) -> bool:
    """向飞书统一发送任务完成或异常报警卡片"""
    try:
        if success:
            card = build_task_completion_card(task_id, task_name, duration_sec, summary, metrics)
            return send_feishu_card(card)
        card = build_task_error_card(task_id, task_name, error_msg or summary, detail_trace)
        return send_feishu_card(card, priority="critical")
    except Exception as e:
        logger.error(f"[飞书任务通知下发失败]: {e}")
        return False


def send_feishu_card(
    card_json: Dict[str, Any],
    webhook_url: Optional[str] = None,
    *,
    event_key: Optional[str] = None,
    priority: str = "normal",
    cooldown_sec: int = 300,
    db_path: Optional[str] = None,
) -> bool:
    """
    发送飞书卡片：
    - 支持 FEISHU_SECRET 官方 HMAC-SHA256 签名
    - 自动注入自定义关键字与 wide_screen_mode
    - >18KB 自动分片顺序发送
    - 支持免打扰时段（紧急止损/熔断/异常绝不静音）与 SQLite 防刷屏去重（失败自动释放认领）
    - 严禁静默吞咽 429 与网络异常
    """
    settings = get_settings()
    settings.reload_from_env()
    url = webhook_url if webhook_url is not None else settings.FEISHU_WEBHOOK_URL
    if not url:
        logger.info(f"[飞书控制台日志]: {card_json}")
        return True

    is_critical = _is_critical_card(card_json, priority)
    quiet_spec = getattr(settings, "FEISHU_QUIET_HOURS", "")
    if not is_critical and _is_in_quiet_hours(quiet_spec):
        logger.info(f"[飞书免打扰时段] 处于 {quiet_spec} 静默窗口，已抑制普通通知卡片发送。")
        return True

    claimed = False
    if event_key and db_path:
        if not _claim_notify_slot(db_path, event_key, cooldown_sec):
            logger.info(f"[飞书防刷屏去重] 冷却期内跳过重复通知 ({event_key})。")
            return True
        claimed = True

    try:
        prepared = copy.deepcopy(card_json)
        if prepared.get("msg_type") == "interactive":
            prepared.setdefault("card", {}).setdefault("config", {"wide_screen_mode": True})

        keyword = getattr(settings, "FEISHU_KEYWORD", "")
        if keyword:
            payload_str = str(prepared)
            if keyword not in payload_str:
                if prepared.get("msg_type") == "interactive":
                    header = prepared.setdefault("card", {}).setdefault("header", {})
                    title_obj = header.setdefault("title", {"tag": "plain_text", "content": ""})
                    title_obj["content"] = f"【{keyword}】" + title_obj.get("content", "")
                elif prepared.get("msg_type") == "text":
                    content = prepared.setdefault("content", {})
                    content["text"] = f"[{keyword}] " + content.get("text", "")

        cards_to_send = split_feishu_card_if_oversized(prepared)
        secret = getattr(settings, "FEISHU_SECRET", "").strip()

        for part in cards_to_send:
            outgoing = copy.deepcopy(part)
            if secret:
                ts_str = str(int(time.time()))
                outgoing["timestamp"] = ts_str
                outgoing["sign"] = _build_feishu_sign(ts_str, secret)

            resp = requests.post(url, json=outgoing, timeout=10)
            if resp.status_code == 429:
                logger.error("飞书推送触发 429 Too Many Requests 限流，请减缓发送频次！")
                raise RuntimeError("Feishu Webhook Rate Limited (HTTP 429)")
            if resp.status_code != 200:
                logger.error(f"飞书推送失败, HTTP {resp.status_code}: {resp.text}")
                resp.raise_for_status()

            try:
                res_data = resp.json()
                if res_data.get("code", 0) != 0 or res_data.get("StatusCode", 0) != 0:
                    err_msg = res_data.get("msg") or res_data.get("StatusMessage") or str(res_data)
                    logger.error(f"飞书 API 拒绝下发: {err_msg} (code: {res_data.get('code')})")
                    raise RuntimeError(f"Feishu API Rejected: {err_msg}")
            except ValueError:
                pass

        if claimed and event_key and db_path:
            _mark_notify_sent(db_path, event_key)
        return True
    except Exception as e:
        if claimed and event_key and db_path:
            try:
                _release_notify_claim(db_path, event_key)
            except Exception:
                pass
        logger.error(f"飞书网络请求异常: {e}")
        raise
