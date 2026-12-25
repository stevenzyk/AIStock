"""
同花顺官方 Financial-API (fuyao.aicubes.cn) 轻量客户端与容灾适配器：
- 严格遵循官方 REST 契约：HTTP 200 且响应体 code == 0 才视为成功；
- 强制 allow_redirects=False 与 SSRF 校验，防止重定向泄露 X-api-key；
- 显式区分 429/4001 秒级限流 (rate_limited，有限退避) 与日限额 (daily_limited，立即终止)；
- 错误消息与日志绝不包含 API Key 明文，严禁静默吞错。
"""

from __future__ import annotations

import datetime
import logging
import time
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

import requests

from src.config import get_settings
from src.data.circuit_breaker import DATA_SOURCE_BREAKERS
from src.risk.intelligence_client import validate_safe_public_url
from src.utils.sanitize import sanitize_diagnostic_text

logger = logging.getLogger(__name__)

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")
DEFAULT_HITHINK_BASE = "https://fuyao.aicubes.cn"
_RETRYABLE_BUSINESS_CODES = {5001, 5002, 5003}


class HithinkApiError(RuntimeError):
    """同花顺 Financial-API 调用异常（严禁静默吞咽 HTTP 错误、业务错误码或限流）。"""

    def __init__(
        self,
        message: str,
        *,
        http_status: Optional[int] = None,
        code: Optional[int] = None,
        request_id: str = "",
        is_rate_limited: bool = False,
        is_daily_limited: bool = False,
    ) -> None:
        super().__init__(message)
        self.http_status = http_status
        self.code = code
        self.message = message
        self.request_id = request_id
        self.is_rate_limited = is_rate_limited
        self.is_daily_limited = is_daily_limited


def to_thscode(code: str) -> str:
    """将 6 位代码或 sh/sz/bj 前后缀代码规范化为同花顺标准 thscode（如 600519.SH）。"""
    raw = str(code or "").strip().upper()
    if not raw:
        raise ValueError("股票代码不能为空")

    if "." in raw:
        num_part, suffix = raw.split(".", 1)
        clean_num = num_part.strip().zfill(6)
        suf = suffix.strip().upper()
        if suf in ("SH", "SZ", "BJ"):
            return f"{clean_num}.{suf}"
        raw = clean_num

    for prefix, suf in (("SH", "SH"), ("SZ", "SZ"), ("BJ", "BJ")):
        if raw.startswith(prefix) and len(raw) > 2 and raw[2:].isdigit():
            return f"{raw[2:].zfill(6)}.{suf}"

    clean = raw.zfill(6)
    if clean.startswith(("92", "4", "8")):
        return f"{clean}.BJ"
    if clean.startswith(("6", "9")):
        return f"{clean}.SH"
    return f"{clean}.SZ"


def date_to_shanghai_ms(date_str: str) -> int:
    """将 YYYY-MM-DD 日期字符串转换为 Asia/Shanghai 零点毫秒 Unix 时间戳。"""
    clean = str(date_str or "").strip()[:10]
    dt_obj = datetime.datetime.strptime(clean, "%Y-%m-%d").replace(tzinfo=SHANGHAI_TZ)
    return int(dt_obj.timestamp() * 1000)


def is_hithink_configured(settings: Any = None) -> bool:
    """检查同花顺 API 开关与密钥是否均已就绪。"""
    s = settings if settings is not None else get_settings()
    enabled = bool(getattr(s, "HITHINK_API_ENABLED", False))
    api_key = str(getattr(s, "HITHINK_FINANCE_API_KEY", "") or "").strip()
    return enabled and bool(api_key)


def _hithink_get(
    path: str,
    params: Optional[Dict[str, Any]] = None,
    *,
    timeout: float = 6.0,
    max_retries: int = 2,
    settings: Any = None,
) -> Dict[str, Any]:
    """底层 GET 请求：携带 X-api-key，禁止重定向，强制校验 HTTP 状态与业务 code == 0。"""
    s = settings if settings is not None else get_settings()
    api_key = str(getattr(s, "HITHINK_FINANCE_API_KEY", "") or "").strip()
    if not api_key:
        raise HithinkApiError("HITHINK_FINANCE_API_KEY 未配置，无法调用同花顺 Financial-API", code=2001)

    base_url = str(getattr(s, "HITHINK_API_BASE", DEFAULT_HITHINK_BASE) or DEFAULT_HITHINK_BASE).strip().rstrip("/")
    rel_path = path if path.startswith("/") else f"/{path}"
    url = f"{base_url}{rel_path}"
    validate_safe_public_url(url)

    clean_params = {k: v for k, v in (params or {}).items() if v is not None}
    headers = {"X-api-key": api_key, "Accept": "application/json"}
    attempts = max(1, int(max_retries) + 1)

    breaker = DATA_SOURCE_BREAKERS["hithink_api"]
    if not breaker.can_execute():
        rem_sec = breaker.get_snapshot().get("cooldown_remaining_sec", 0)
        raise HithinkApiError(f"同花顺 API (hithink_api) 处于熔断冷却期 (OPEN)，剩余 {rem_sec}s")

    t0 = time.monotonic()
    last_err: Optional[HithinkApiError] = None
    for attempt in range(attempts):
        try:
            resp = requests.get(
                url,
                params=clean_params,
                headers=headers,
                timeout=timeout,
                allow_redirects=False,
            )
        except requests.RequestException as exc:
            err_msg = sanitize_diagnostic_text(str(exc)).replace(api_key, "***")
            last_err = HithinkApiError(f"同花顺 API 网络异常 ({rel_path}): {err_msg}")
            if attempt < attempts - 1:
                time.sleep(0.5 * (2 ** attempt))
                continue
            breaker.record_failure(last_err.message, duration_ms=(time.monotonic() - t0) * 1000.0)
            raise last_err from exc

        status_code = int(getattr(resp, "status_code", 0) or 0)
        if 300 <= status_code < 400:
            err = HithinkApiError(
                f"同花顺 API 返回重定向 (HTTP {status_code})，已按安全策略拦截以防凭据泄露",
                http_status=status_code,
            )
            breaker.record_failure(err.message, duration_ms=(time.monotonic() - t0) * 1000.0)
            raise err

        payload: Optional[Dict[str, Any]] = None
        try:
            raw_json = resp.json()
            if isinstance(raw_json, dict):
                payload = raw_json
        except Exception:
            payload = None

        biz_code: Optional[int] = None
        biz_msg = ""
        req_id = ""
        if payload is not None:
            raw_code = payload.get("code")
            try:
                biz_code = int(raw_code) if raw_code is not None else None
            except (TypeError, ValueError):
                biz_code = None
            biz_msg = sanitize_diagnostic_text(str(payload.get("message") or "")).replace(api_key, "***")
            req_id = str(payload.get("request_id") or "")

        msg_lower = biz_msg.lower()
        if status_code == 429 or biz_code == 4001:
            is_daily = "daily_limited" in msg_lower
            detail = f"同花顺 API {'日额度耗尽 (daily_limited)' if is_daily else '触发限流 (rate_limited)'}: {biz_msg or f'HTTP {status_code}'}"
            if req_id:
                detail += f" [request_id={req_id}]"
            err = HithinkApiError(
                detail,
                http_status=status_code,
                code=biz_code if biz_code is not None else 4001,
                request_id=req_id,
                is_rate_limited=True,
                is_daily_limited=is_daily,
            )
            if is_daily or attempt >= attempts - 1:
                breaker.record_failure(err.message, duration_ms=(time.monotonic() - t0) * 1000.0)
                raise err
            time.sleep(0.5 * (2 ** attempt))
            last_err = err
            continue

        if status_code != 200:
            detail = f"同花顺 API HTTP {status_code} ({rel_path}): {biz_msg or '请求失败'}"
            if req_id:
                detail += f" [request_id={req_id}]"
            err = HithinkApiError(detail, http_status=status_code, code=biz_code, request_id=req_id)
            breaker.record_failure(err.message, duration_ms=(time.monotonic() - t0) * 1000.0)
            raise err

        if payload is None:
            err = HithinkApiError(f"同花顺 API 返回非 JSON 响应 ({rel_path})", http_status=status_code)
            breaker.record_failure(err.message, duration_ms=(time.monotonic() - t0) * 1000.0)
            raise err

        if biz_code != 0:
            detail = f"同花顺 API 业务错误 ({rel_path}, code={biz_code}): {biz_msg}"
            if req_id:
                detail += f" [request_id={req_id}]"
            err = HithinkApiError(detail, http_status=status_code, code=biz_code, request_id=req_id)
            if biz_code in _RETRYABLE_BUSINESS_CODES and attempt < attempts - 1:
                time.sleep(0.5 * (2 ** attempt))
                last_err = err
                continue
            breaker.record_failure(err.message, duration_ms=(time.monotonic() - t0) * 1000.0)
            raise err

        breaker.record_success(duration_ms=(time.monotonic() - t0) * 1000.0)
        data = payload.get("data")
        return data if isinstance(data, dict) else {}

    final_err = last_err or HithinkApiError(f"同花顺 API 请求失败 ({rel_path})")
    breaker.record_failure(final_err.message, duration_ms=(time.monotonic() - t0) * 1000.0)
    raise final_err


def fetch_hithink_limit_breadth(
    date_str: Optional[str] = None,
    *,
    timeout: float = 6.0,
    settings: Any = None,
) -> Dict[str, Any]:
    """
    获取全市场真实涨停/跌停/炸板家数与封板率（page=1, size=1 仅读 pagination.total，零冗余带宽与内存）。
    """
    params: Dict[str, Any] = {"page": 1, "size": 1}
    if date_str:
        params["date_ms"] = date_to_shanghai_ms(date_str)

    up_data = _hithink_get("/api/a-share/special-data/limit-up-pool", params=params, timeout=timeout, settings=settings)
    down_data = _hithink_get("/api/a-share/special-data/limit-down-pool", params=params, timeout=timeout, settings=settings)
    break_data = _hithink_get("/api/a-share/special-data/limit-break-pool", params=params, timeout=timeout, settings=settings)

    def _extract_total(data_obj: Dict[str, Any]) -> int:
        pg = data_obj.get("pagination")
        if isinstance(pg, dict) and pg.get("total") is not None:
            return max(0, int(pg["total"]))
        items = data_obj.get("item")
        return len(items) if isinstance(items, list) else 0

    up_cnt = _extract_total(up_data)
    down_cnt = _extract_total(down_data)
    break_cnt = _extract_total(break_data)
    denom = up_cnt + break_cnt
    seal_rate = round(up_cnt / denom, 4) if denom > 0 else None
    break_rate = round(break_cnt / denom, 4) if denom > 0 else None

    return {
        "date": str(date_str or datetime.datetime.now(SHANGHAI_TZ).strftime("%Y-%m-%d")),
        "limit_up_count": up_cnt,
        "limit_down_count": down_cnt,
        "limit_break_count": break_cnt,
        "seal_rate": seal_rate,
        "break_rate": break_rate,
        "source": "hithink_fuyao",
    }


def _safe_pos_float(val: Any) -> float:
    try:
        f = float(val)
        return f if f > 0 else 0.0
    except (TypeError, ValueError):
        return 0.0


def fetch_hithink_auction_open_quotes(
    codes: List[str],
    *,
    stage: str = "final",
    timeout: float = 6.0,
    settings: Any = None,
) -> Dict[str, Dict[str, Any]]:
    """
    批量获取集合竞价/开盘价快照（每批 <=100 只，未就绪标的回退 prices/snapshot）。
    返回结构兼容 daemon._fetch_auction_open_quotes：{clean_code: {"open", "last_close", "price", "source"}}。
    """
    clean_codes: List[str] = []
    seen = set()
    for c in codes or []:
        cc = str(c or "").split(".")[0].strip()
        for pfx in ("sh", "sz", "bj", "SH", "SZ", "BJ"):
            if cc.startswith(pfx) and len(cc) > 2 and cc[2:].isdigit():
                cc = cc[2:]
                break
        cc = cc.zfill(6) if cc.isdigit() else cc
        if cc and cc not in seen:
            seen.add(cc)
            clean_codes.append(cc)

    if not clean_codes:
        return {}

    quotes: Dict[str, Dict[str, Any]] = {}
    for idx in range(0, len(clean_codes), 100):
        batch = clean_codes[idx: idx + 100]
        thscodes = ",".join(to_thscode(c) for c in batch)
        data = _hithink_get(
            "/api/a-share/auction/snapshot",
            params={"thscodes": thscodes, "stage": stage},
            timeout=timeout,
            settings=settings,
        )
        for item in (data.get("item") or []):
            if not isinstance(item, dict):
                continue
            ticker = str(item.get("ticker") or str(item.get("thscode") or "").split(".")[0]).strip().zfill(6)
            open_p = _safe_pos_float(item.get("open_price")) or _safe_pos_float(item.get("auction_price"))
            prev_c = _safe_pos_float(item.get("pre_close_price"))
            last_p = _safe_pos_float(item.get("last_price")) or open_p
            if open_p > 0:
                quotes[ticker] = {
                    "open": round(open_p, 2),
                    "last_close": round(prev_c, 2) if prev_c > 0 else 0.0,
                    "price": round(last_p, 2),
                    "source": "hithink_fuyao",
                }

    missing = [c for c in clean_codes if c not in quotes]
    if missing:
        for idx in range(0, len(missing), 100):
            batch = missing[idx: idx + 100]
            thscodes = ",".join(to_thscode(c) for c in batch)
            snap_data = _hithink_get(
                "/api/a-share/prices/snapshot",
                params={"thscodes": thscodes},
                timeout=timeout,
                settings=settings,
            )
            for item in (snap_data.get("item") or []):
                if not isinstance(item, dict):
                    continue
                ticker = str(item.get("ticker") or str(item.get("thscode") or "").split(".")[0]).strip().zfill(6)
                open_p = _safe_pos_float(item.get("open_price")) or _safe_pos_float(item.get("last_price"))
                prev_c = _safe_pos_float(item.get("prev_price"))
                last_p = _safe_pos_float(item.get("last_price")) or open_p
                if open_p > 0:
                    quotes[ticker] = {
                        "open": round(open_p, 2),
                        "last_close": round(prev_c, 2) if prev_c > 0 else 0.0,
                        "price": round(last_p, 2),
                        "source": "hithink_fuyao",
                    }

    return quotes


def _parse_hithink_notice_time(raw_time: Any, raw_date: Any) -> str:
    """兼容科学计数法秒级时间戳字符串（如 '1.792685248233885E9'）及日期回退。"""
    if raw_time is not None and str(raw_time).strip():
        try:
            ts_val = float(str(raw_time).strip())
            if ts_val > 1e12:
                ts_val /= 1000.0
            dt_obj = datetime.datetime.fromtimestamp(ts_val, tz=SHANGHAI_TZ)
            return dt_obj.strftime("%Y-%m-%d %H:%M:%S")
        except (TypeError, ValueError, OSError, OverflowError):
            pass
    d_str = str(raw_date or "").strip()
    if d_str:
        return f"{d_str[:10]} 00:00:00"
    return ""


def fetch_hithink_announcements(
    codes: List[str],
    *,
    limit: int = 10,
    timeout: float = 6.0,
    settings: Any = None,
) -> List[Dict[str, Any]]:
    """
    拉取定向股票最新官方公告列表（仅限前 17 只，严格绑定查询 code 防串台）。
    """
    clean_codes = [str(c).split(".")[0].strip().zfill(6) for c in (codes or [])[:17] if str(c or "").strip()]
    if not clean_codes:
        return []

    eff_limit = max(1, min(100, int(limit)))
    items: List[Dict[str, Any]] = []
    for code in clean_codes:
        data = _hithink_get(
            "/api/news/notice/list",
            params={"thscode": to_thscode(code), "ctime": "0", "limit": eff_limit, "classify": "all"},
            timeout=timeout,
            settings=settings,
        )
        for entry in (data.get("items") or []):
            if not isinstance(entry, dict):
                continue
            title = str(entry.get("title") or "").strip()
            if not title:
                continue
            items.append({
                "code": code,
                "sec_name": "",
                "title": title,
                "content": "",
                "publish_time": _parse_hithink_notice_time(entry.get("time"), entry.get("date")),
                "source": "10jqka.com.cn",
                "url": str(entry.get("pc_url") or ""),
            })
    return items
