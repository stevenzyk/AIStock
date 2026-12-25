from __future__ import annotations

import re

_WEBHOOK_PATTERN = re.compile(r"(https?://open\.feishu\.cn/open-apis/bot/v2/hook/)[A-Za-z0-9\-_]+", re.IGNORECASE)
_BEARER_PATTERN = re.compile(r"(Bearer\s+)[A-Za-z0-9\-._~+/=]+", re.IGNORECASE)
_KEY_PARAM_PATTERN = re.compile(r"([?&](?:api_key|token|secret|password|key)=)[^&\s]+", re.IGNORECASE)
_ASSIGN_SECRET_PATTERN = re.compile(
    r"((?:FEISHU_SECRET|LLM_API_KEY|DEPLOY_PASSWORD|API_KEY|SECRET|PASSWORD)\s*[=:]\s*['\"]?)([^\s'\"\r\n]+)",
    re.IGNORECASE,
)


def sanitize_diagnostic_text(text: str) -> str:
    """
    日志与诊断输出脱敏（吸收 DSA sanitize.py）：遮蔽飞书 Webhook Token、Bearer、API Key 与密码。
    """
    if not text:
        return ""
    out = _WEBHOOK_PATTERN.sub(r"\1<redacted>", text)
    out = _BEARER_PATTERN.sub(r"\1<redacted>", out)
    out = _KEY_PARAM_PATTERN.sub(r"\1<redacted>", out)
    out = _ASSIGN_SECRET_PATTERN.sub(r"\1<redacted>", out)
    return out
