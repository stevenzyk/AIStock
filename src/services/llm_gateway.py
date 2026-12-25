from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List, Optional

import requests

from src.config import get_settings
from src.risk.intelligence_client import validate_safe_public_url

logger = logging.getLogger(__name__)

_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)

# 吸收 ai-berkshire 芒格逆向红线核查清单 (Inversion Red Lines)：仅用于单向排雷，绝不驱动买入
INVERSION_RED_LINES: tuple[str, ...] = (
    "FRAUD_OR_INVESTIGATION",
    "DELISTING_OR_ST",
    "CONTROLLER_DETENTION",
    "FUND_MISAPPROPRIATION_OR_GUARANTEE",
    "EARNINGS_CLIFF_OR_IMPAIRMENT",
    "MAJOR_SHAREHOLDER_DUMP",
    "DEBT_OR_LIQUIDITY_CRISIS",
)
_VALID_INFO_SUFFICIENCY = ("SUFFICIENT", "GRAY_ZONE", "INSUFFICIENT")


def _empty_audit_result(status: str, code: str, summary: str = "", info_sufficiency: str = "INSUFFICIENT") -> Dict[str, Any]:
    return {
        "status": status,
        "code": code,
        "veto_buy": False,
        "risk_level": "NONE",
        "evidence_titles": [],
        "inversion_flags": [],
        "info_sufficiency": info_sufficiency,
        "gray_zone_note": "",
        "summary": summary,
    }


def strip_leading_think_wrapper(text: str) -> str:
    """剥离 DeepSeek-R1 / Qwen 推理模型输出的 <think>...</think> 标签及 Markdown 代码围栏。"""
    if not text:
        return ""
    cleaned = _THINK_TAG_RE.sub("", text).strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[len("```json"):].strip()
    elif cleaned.startswith("```"):
        cleaned = cleaned[len("```"):].strip()
    end_idx = cleaned.rfind("```")
    if end_idx >= 0:
        cleaned = cleaned[:end_idx].strip()
    return cleaned


def _extract_json_dict(text: str) -> Optional[Dict[str, Any]]:
    cleaned = strip_leading_think_wrapper(text)
    if not cleaned:
        return None
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    candidates: List[Dict[str, Any]] = []
    idx = 0
    while idx < len(cleaned):
        pos = cleaned.find("{", idx)
        if pos < 0:
            break
        try:
            obj, end = decoder.raw_decode(cleaned, pos)
            if isinstance(obj, dict):
                candidates.append(obj)
            idx = end
        except json.JSONDecodeError:
            idx = pos + 1
    if not candidates:
        return None
    for obj in reversed(candidates):
        if "veto_buy" in obj or "risk_level" in obj:
            return obj
    return candidates[-1]


def _parse_audit_json(raw_content: str, reasoning_content: str = "") -> Optional[Dict[str, Any]]:
    for candidate in (raw_content, reasoning_content):
        obj = _extract_json_dict(candidate)
        if obj is not None:
            return obj
    return None


def audit_risk_announcements(
    code: str,
    name: str,
    docs: List[Dict[str, Any]],
    timeout_sec: int = 180,
    mock_response: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    可选离线国产推理模型 (DeepSeek / Qwen) 只读公告排雷网关（遵循 .agents/rules/llm.md 与决策 4-B）：
    - 仅允许输出负向风控 JSON (veto_buy, risk_level, evidence_titles, summary)
    - 任何 veto_buy=True 但缺乏有效 evidence_titles 引用的结果将被单向护栏驳回
    - 未启用、无 API Key 或超时均平滑退回确定性内核，绝不阻塞主选股流水线
    """
    settings = get_settings()
    if mock_response is None:
        if not getattr(settings, "LLM_RISK_AUDIT_ENABLED", False) or not getattr(settings, "LLM_API_KEY", "").strip():
            return _empty_audit_result("disabled", code)

    if not docs:
        return _empty_audit_result("no_docs", code, info_sufficiency="INSUFFICIENT")

    if mock_response is not None:
        raw_content = str(mock_response.get("content") or "")
        reasoning = str(mock_response.get("reasoning_content") or "")
        parsed = _parse_audit_json(raw_content, reasoning)
    else:
        api_base = (getattr(settings, "LLM_API_BASE", "") or "https://api.deepseek.com/v1").rstrip("/")
        api_key = getattr(settings, "LLM_API_KEY", "").strip()
        model = getattr(settings, "LLM_MODEL", "deepseek-chat").strip() or "deepseek-chat"
        endpoint = f"{api_base}/chat/completions"

        titles_text = "\n".join(
            f"- [{d.get('publish_time', '未知时间')}] {d.get('title', '')} {d.get('content', '')[:120]}"
            for d in docs[:10]
        )
        red_lines_text = ", ".join(INVERSION_RED_LINES)
        system_prompt = (
            "你是中国A股芒格逆向排雷审计员。请严格采用逆向思考（先问这笔持仓可能如何发生永久本金损失），"
            f"对照以下 7 项逆向红线逐条核查客观公告标题/摘要：[{red_lines_text}]。"
            "若公告证据不足以排除或确认风险，必须如实标为 GRAY_ZONE 或 INSUFFICIENT，严禁脑补！"
            "严禁给出买入推荐或目标价！必须输出严格 JSON 对象："
            '{"veto_buy": true/false, "risk_level": "HIGH|MEDIUM|NONE", '
            '"evidence_titles": ["原文标题"], "inversion_flags": ["命中的红线代码"], '
            '"info_sufficiency": "SUFFICIENT|GRAY_ZONE|INSUFFICIENT", '
            '"gray_zone_note": "灰区或证据不足说明", "summary": "简短依据"}。'
        )
        user_prompt = f"标的: {code} {name}\n近期公告与快讯:\n{titles_text}"
        payload: Dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.1,
        }
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

        effective_timeout = max(180, int(timeout_sec))
        try:
            validate_safe_public_url(endpoint)
            resp = requests.post(endpoint, json=payload, headers=headers, timeout=effective_timeout)
            if resp.status_code == 400 and "temperature" in resp.text.lower():
                payload.pop("temperature", None)
                resp = requests.post(endpoint, json=payload, headers=headers, timeout=effective_timeout)
            if resp.status_code == 429:
                logger.warning(f"[LLM排雷] {code} 触发 HTTP 429 限流，退回确定性内核")
                return _empty_audit_result("rate_limited_fallback", code)
            if resp.status_code != 200:
                logger.warning(f"[LLM排雷] {code} HTTP {resp.status_code}，退回确定性内核")
                return _empty_audit_result("error_fallback", code)
            msg = ((resp.json().get("choices") or [{}])[0].get("message") or {})
            parsed = _parse_audit_json(str(msg.get("content") or ""), str(msg.get("reasoning_content") or ""))
        except Exception as exc:
            logger.warning(f"[LLM排雷] {code} 请求异常 ({exc})，退回确定性内核")
            return _empty_audit_result("error_fallback", code)

    if not parsed:
        return _empty_audit_result("parse_failed_fallback", code)

    veto_buy = bool(parsed.get("veto_buy", False))
    evidence = [str(x).strip() for x in (parsed.get("evidence_titles") or []) if str(x).strip()]
    risk_level = str(parsed.get("risk_level", "NONE")).upper()
    if risk_level not in ("HIGH", "MEDIUM", "NONE"):
        risk_level = "NONE"

    raw_flags = parsed.get("inversion_flags") or []
    inversion_flags = [
        str(f).strip().upper()
        for f in (raw_flags if isinstance(raw_flags, list) else [])
        if str(f).strip().upper() in INVERSION_RED_LINES
    ]
    # 去重并保序
    inversion_flags = list(dict.fromkeys(inversion_flags))

    raw_suff = str(parsed.get("info_sufficiency", "SUFFICIENT")).strip().upper()
    info_sufficiency = raw_suff if raw_suff in _VALID_INFO_SUFFICIENCY else "SUFFICIENT"
    gray_zone_note = str(parsed.get("gray_zone_note", "") or "")[:200]

    # 单向与证据门禁：声称一票否决但拿不出任何引用标题 -> 判定无效并驳回
    if veto_buy and not evidence:
        return _empty_audit_result(
            "rejected_missing_evidence",
            code,
            summary="LLM 否决缺少原文证据引用，已按护栏驳回",
            info_sufficiency="GRAY_ZONE",
        )

    return {
        "status": "ok",
        "code": code,
        "veto_buy": veto_buy,
        "risk_level": risk_level,
        "evidence_titles": evidence,
        "inversion_flags": inversion_flags,
        "info_sufficiency": info_sufficiency,
        "gray_zone_note": gray_zone_note,
        "summary": str(parsed.get("summary", ""))[:300],
    }
