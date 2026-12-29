from __future__ import annotations

import datetime
import hashlib
import ipaddress
import logging
import os
import re
import socket
import time
from typing import Any, Dict, List, Optional
from urllib.parse import urlencode, urlparse

import requests

from src.config import get_settings
from src.storage.json_storage import atomic_write_json, read_json_safe
from src.utils.sanitize import sanitize_diagnostic_text

logger = logging.getLogger(__name__)

_CNINFO_ORGID_CACHE: Dict[str, str] = {}
_CNINFO_ORGID_CACHE_TS: float = 0.0
_CNINFO_ORGID_TTL_SEC: float = 7 * 86400.0


class IntelligenceFetchError(RuntimeError):
    """舆情与公告检索异常（严禁静默吞咽 429/超时为无利空）。"""


def validate_safe_public_url(url: str) -> str:
    """
    SSRF 安全防护：仅允许公网 http/https URL，拦截回环、内网、链路本地与保留 IP。
    """
    parsed = urlparse((url or "").strip())
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"非法 URL 协议或主机名: {sanitize_diagnostic_text(url)}")

    host = parsed.hostname.strip().lower()
    if host in ("localhost", "127.0.0.1", "::1", "0.0.0.0"):
        raise ValueError(f"SSRF 拦截本地地址: {host}")

    try:
        ip_obj = ipaddress.ip_address(host)
        if ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local or ip_obj.is_reserved or ip_obj.is_multicast:
            raise ValueError(f"SSRF 拦截私有/保留 IP: {host}")
    except ValueError as e:
        if "SSRF" in str(e):
            raise
        # 域名解析核查
        try:
            infos = socket.getaddrinfo(host, None)
            for info in infos:
                addr = info[4][0].split("%")[0]
                ip_obj = ipaddress.ip_address(addr)
                if ip_obj.is_private or ip_obj.is_loopback or ip_obj.is_link_local or ip_obj.is_reserved or ip_obj.is_multicast:
                    raise ValueError(f"SSRF 拦截域名解析至内网 IP: {host} -> {addr}")
        except socket.gaierror:
            pass
    return url


def _safe_http_get(url: str, *, params: Optional[Dict[str, Any]] = None, headers: Optional[Dict[str, str]] = None, timeout: float = 8.0) -> requests.Response:
    validate_safe_public_url(url)
    resp = requests.get(
        url,
        params=params,
        headers=headers or {"User-Agent": "Mozilla/5.0"},
        timeout=timeout,
        allow_redirects=False,
    )
    if resp.status_code == 429:
        raise IntelligenceFetchError(f"舆情源触发 HTTP 429 限流: {sanitize_diagnostic_text(url)}")
    if 300 <= resp.status_code < 400:
        raise IntelligenceFetchError(f"舆情源返回重定向被安全策略拦截 (HTTP {resp.status_code})")
    if resp.status_code != 200:
        raise IntelligenceFetchError(f"舆情源请求失败 (HTTP {resp.status_code}): {sanitize_diagnostic_text(url)}")
    return resp


def _get_cninfo_org_id_map(timeout: float = 8.0, force_refresh: bool = False) -> Dict[str, str]:
    """
    获取巨潮资讯全市场 A 股 code -> orgId 映射表（带 7 天本地 JSON + 内存缓存）。
    巨潮 hisAnnouncement/query 接口必须传入 "{code},{orgId}"，否则服务端会忽略 stock 过滤并返回全市场串台公告。
    """
    global _CNINFO_ORGID_CACHE, _CNINFO_ORGID_CACHE_TS
    now_ts = time.time()
    if not force_refresh and _CNINFO_ORGID_CACHE and (now_ts - _CNINFO_ORGID_CACHE_TS) < _CNINFO_ORGID_TTL_SEC:
        return _CNINFO_ORGID_CACHE

    cache_file = ""
    try:
        settings = get_settings()
        cache_file = os.path.join(settings.DATA_DIR, "cninfo_orgid_cache.json")
    except Exception:
        cache_file = ""

    if not force_refresh and cache_file and os.path.exists(cache_file):
        try:
            mtime = os.path.getmtime(cache_file)
            if (now_ts - mtime) < _CNINFO_ORGID_TTL_SEC:
                cached = read_json_safe(cache_file, {}) or {}
                if isinstance(cached, dict) and len(cached) > 100:
                    _CNINFO_ORGID_CACHE = {str(k).zfill(6): str(v) for k, v in cached.items() if v}
                    _CNINFO_ORGID_CACHE_TS = mtime
                    return _CNINFO_ORGID_CACHE
        except Exception as exc:
            logger.warning(f"[巨潮 orgId 缓存读取失败]: {exc}")

    url = "http://www.cninfo.com.cn/new/data/szse_stock.json"
    resp = _safe_http_get(
        url,
        headers={"User-Agent": "Mozilla/5.0", "Referer": "http://www.cninfo.com.cn"},
        timeout=timeout,
    )
    payload = resp.json()
    stock_list = payload.get("stockList") or []
    mapping: Dict[str, str] = {}
    for entry in stock_list:
        c = str(entry.get("code", "")).split(".")[0].strip().zfill(6)
        oid = str(entry.get("orgId", "")).strip()
        if c and oid:
            mapping[c] = oid

    if mapping:
        _CNINFO_ORGID_CACHE = mapping
        _CNINFO_ORGID_CACHE_TS = now_ts
        if cache_file:
            try:
                atomic_write_json(cache_file, mapping)
            except Exception as exc:
                logger.warning(f"[巨潮 orgId 缓存写入失败]: {exc}")
    return mapping


def fetch_cninfo_announcements(codes: List[str], timeout: float = 8.0) -> List[Dict[str, Any]]:
    """
    从巨潮资讯 (cninfo.com.cn) 拉取定向股票最新官方公告列表（仅限入围 Top-15 与在手标的）。
    双道防串台护栏：
    1. 请求体严格携带 "{code},{orgId}"；
    2. 解析响应时强制校验 ann["secCode"] == code，任何非目标公司公告一律物理丢弃。
    """
    clean_codes = [str(c).split(".")[0].zfill(6) for c in codes[:17] if c]
    if not clean_codes:
        return []

    org_map: Dict[str, str] = {}
    try:
        org_map = _get_cninfo_org_id_map(timeout=timeout)
    except Exception as exc:
        logger.warning(f"[巨潮 orgId 映射拉取失败，将仅放行 secCode 严格匹配项]: {exc}")

    items: List[Dict[str, Any]] = []
    url = "http://www.cninfo.com.cn/new/hisAnnouncement/query"
    validate_safe_public_url(url)
    for code in clean_codes:
        org_id = org_map.get(code, "")
        if org_map and not org_id:
            logger.warning(f"[巨潮公告跳过] 未在全市场 orgId 映射中找到标的 {code}，跳过以防跨股串台。")
            continue
        payload = {
            "stock": f"{code},{org_id}",
            "tabName": "fulltext",
            "pageSize": 10,
            "pageNum": 1,
            "column": "szse" if code.startswith(("0", "3")) else "sse",
            "category": "",
            "seDate": "",
            "isHLtitle": "true",
        }
        try:
            resp = requests.post(
                url,
                data=payload,
                headers={"User-Agent": "Mozilla/5.0", "Referer": "http://www.cninfo.com.cn"},
                timeout=timeout,
                allow_redirects=False,
            )
            if resp.status_code == 429:
                raise IntelligenceFetchError("巨潮资讯触发 HTTP 429 限流")
            if 300 <= resp.status_code < 400:
                raise IntelligenceFetchError(f"巨潮资讯返回重定向被安全策略拦截 (HTTP {resp.status_code})")
            if resp.status_code != 200:
                raise IntelligenceFetchError(f"巨潮资讯 HTTP {resp.status_code}")
            data = resp.json()
            for ann in data.get("announcements") or []:
                ann_sec_code = str(ann.get("secCode") or "").split(".")[0].strip()
                if ann_sec_code:
                    ann_sec_code = ann_sec_code.zfill(6)
                if ann_sec_code != code:
                    logger.warning(
                        f"[巨潮防串台拦截] 丢弃跨股公告: queried={code}, actual={ann_sec_code or 'MISSING'}, "
                        f"title={str(ann.get('announcementTitle', ''))[:40]}"
                    )
                    continue
                ts_ms = ann.get("announcementTime")
                pub_time = ""
                pub_date = ""
                if ts_ms:
                    dt_obj = datetime.datetime.fromtimestamp(float(ts_ms) / 1000.0)
                    pub_time = dt_obj.strftime("%Y-%m-%d %H:%M:%S")
                    pub_date = dt_obj.strftime("%Y-%m-%d")
                ann_id = str(ann.get("announcementId", "") or "")
                ann_org = str(ann.get("orgId") or org_id or "")
                detail_url = (
                    f"http://www.cninfo.com.cn/new/disclosure/detail"
                    f"?stockCode={code}&announcementId={ann_id}&orgId={ann_org}&announcementTime={pub_date}"
                )
                items.append({
                    "code": code,
                    "sec_name": str(ann.get("secName") or ""),
                    "title": str(ann.get("announcementTitle", "")).replace("<em>", "").replace("</em>", ""),
                    "content": "",
                    "publish_time": pub_time,
                    "source": "cninfo.com.cn",
                    "url": detail_url,
                })
        except IntelligenceFetchError:
            raise
        except Exception as exc:
            raise IntelligenceFetchError(f"巨潮公告抓取异常 [{code}]: {sanitize_diagnostic_text(str(exc))}") from exc
    return items


def fetch_eastmoney_7x24(timeout: float = 8.0) -> List[Dict[str, Any]]:
    """
    拉取东方财富 7x24 快讯（无密钥免费公开接口，替代已下线 404 的财联社旧接口，显式暴露 429/网络异常）。
    """
    url = "https://np-listapi.eastmoney.com/comm/web/getFastNewsList"
    resp = _safe_http_get(
        url,
        params={
            "client": "web",
            "biz": "web_724",
            "fastColumn": "102",
            "sortEnd": "",
            "pageSize": 30,
            "req_trace": "1",
        },
        headers={"User-Agent": "Mozilla/5.0", "Referer": "https://kuaixun.eastmoney.com/"},
        timeout=timeout,
    )
    data = resp.json()
    items: List[Dict[str, Any]] = []
    fast_list = (data.get("data") or {}).get("fastNewsList") or []
    for entry in fast_list:
        pub_time = str(entry.get("showTime") or "").strip()
        news_code = str(entry.get("code") or "").strip()
        items.append({
            "code": "",
            "title": str(entry.get("title") or ""),
            "content": str(entry.get("summary") or entry.get("title") or ""),
            "publish_time": pub_time,
            "source": "eastmoney.com",
            "url": f"https://finance.eastmoney.com/a/{news_code}.html" if news_code else "https://kuaixun.eastmoney.com/",
        })
    return items


_SHANGHAI_TZ = datetime.timezone(datetime.timedelta(hours=8))
_CLS_CODE_PREFIX_RE = re.compile(r"^(?:sh|sz|bj)", re.IGNORECASE)


def _normalize_cls_related_codes(stock_list: Any) -> List[str]:
    if not isinstance(stock_list, list):
        return []
    codes: List[str] = []
    for entry in stock_list:
        raw = ""
        if isinstance(entry, dict):
            raw = str(entry.get("StockID") or entry.get("code") or entry.get("secCode") or "").strip()
        elif isinstance(entry, str):
            raw = entry.strip()
        if not raw:
            continue
        cleaned = _CLS_CODE_PREFIX_RE.sub("", raw).split(".")[0].strip()
        if cleaned.isdigit() and len(cleaned) <= 6:
            cleaned = cleaned.zfill(6)
        if cleaned and cleaned not in codes:
            codes.append(cleaned)
    return codes


def fetch_cls_7x24(timeout: float = 8.0, count: int = 30) -> List[Dict[str, Any]]:
    """
    拉取财联社 7x24 官方电报 (https://www.cls.cn/v1/roll/get_roll_list)。
    纯 HTTP + 标准库动态签名 (md5(sha1(urlencode(params))))，走 _safe_http_get 严守 SSRF 与 429 显式报错。
    """
    url = "https://www.cls.cn/v1/roll/get_roll_list"
    rn = str(max(1, min(int(count), 50)))
    params: Dict[str, Any] = {
        "app": "CailianpressWeb",
        "category": "",
        "last_time": int(time.time()),
        "os": "web",
        "refresh_type": "1",
        "rn": rn,
        "sv": "8.4.6",
    }
    params["sign"] = hashlib.md5(
        hashlib.sha1(urlencode(params).encode("utf-8")).hexdigest().encode("utf-8")
    ).hexdigest()
    resp = _safe_http_get(
        url,
        params=params,
        headers={"User-Agent": "Mozilla/5.0", "Referer": "https://www.cls.cn/telegraph"},
        timeout=timeout,
    )
    payload = resp.json()
    if (
        not isinstance(payload, dict)
        or not isinstance(payload.get("data"), dict)
        or "roll_data" not in payload["data"]
    ):
        raise IntelligenceFetchError(
            f"财联社 7x24 返回契约异常: {sanitize_diagnostic_text(str(payload)[:160])}"
        )
    roll_data = payload["data"].get("roll_data") or []
    items: List[Dict[str, Any]] = []
    for entry in roll_data:
        if not isinstance(entry, dict):
            continue
        pub_time = ""
        ctime = entry.get("ctime")
        if ctime is not None and str(ctime).strip() != "":
            try:
                dt_obj = datetime.datetime.fromtimestamp(float(ctime), tz=_SHANGHAI_TZ)
                pub_time = dt_obj.strftime("%Y-%m-%d %H:%M:%S")
            except (TypeError, ValueError, OSError):
                pub_time = ""
        brief = str(entry.get("brief") or "").strip()
        title = str(entry.get("title") or "").strip() or brief[:60]
        content = str(entry.get("content") or brief or title).strip()
        item_id = entry.get("id")
        share_url = str(entry.get("shareurl") or "").strip()
        if not share_url:
            share_url = f"https://www.cls.cn/detail/{item_id}" if item_id else "https://www.cls.cn/telegraph"
        items.append({
            "code": "",
            "title": title,
            "content": content,
            "publish_time": pub_time,
            "source": "cls.cn",
            "url": share_url,
            "related_codes": _normalize_cls_related_codes(entry.get("stock_list")),
        })
    return items


def fetch_cls_telegraph(timeout: float = 8.0) -> List[Dict[str, Any]]:
    """
    财联社 7x24 电报拉取兼容入口（已恢复直连 v1/roll/get_roll_list）。
    """
    return fetch_cls_7x24(timeout=timeout)


def fetch_stock_intelligence_bundle(target_stocks: List[Dict[str, str]], timeout: float = 8.0) -> Dict[str, Any]:
    """
    对周频候选 Top-15 与在手持仓统一拉取免费中文一手信源（巨潮公告 + 东财 7x24 + 财联社 7x24），
    返回含 status/error/items/sources_used/market_flashes 的三态结果包。
    """
    codes = [str(s.get("code", "")).split(".")[0].zfill(6) for s in target_stocks if s.get("code")]
    if not codes:
        return {"status": "UNCONFIGURED", "items": [], "errors": []}

    all_items: List[Dict[str, Any]] = []
    errors: List[str] = []
    sources_used: List[str] = []
    market_flashes: List[Dict[str, Any]] = []
    any_success = False

    try:
        cn_items = fetch_cninfo_announcements(codes, timeout=timeout)
        all_items.extend(cn_items)
        sources_used.append("cninfo.com.cn")
        any_success = True
    except Exception as exc:
        cn_err = str(exc)
        errors.append(cn_err)
        try:
            from src.data.hithink_provider import fetch_hithink_announcements, is_hithink_configured

            if is_hithink_configured():
                ht_items = fetch_hithink_announcements(codes, timeout=timeout)
                all_items.extend(ht_items)
                sources_used.append("fuyao.aicubes.cn(fallback)")
                any_success = True
                errors.append(f"巨潮失败已切换同花顺公告备源 (获取 {len(ht_items)} 条): {cn_err}")
                logger.warning(f"[舆情公告容灾] 巨潮公告抓取失败，已切换同花顺公告备源获取 {len(ht_items)} 条: {cn_err}")
        except Exception as h_exc:
            errors.append(f"同花顺公告备源亦失败: {h_exc}")
            logger.warning(f"[舆情公告容灾] 同花顺公告备源亦失败: {h_exc}")

    # 双快讯源独立抓取：东财 7x24 + 财联社 7x24（单边失败显式记入 errors，另一源继续兜底）
    raw_flashes: List[Dict[str, Any]] = []
    try:
        em_items = fetch_eastmoney_7x24(timeout=timeout)
        raw_flashes.extend(em_items)
        sources_used.append("eastmoney.com")
        any_success = True
    except Exception as exc:
        errors.append(f"东财7x24快讯抓取失败: {exc}")

    try:
        cls_items = fetch_cls_7x24(timeout=timeout)
        raw_flashes.extend(cls_items)
        sources_used.append("cls.cn")
        any_success = True
    except Exception as exc:
        errors.append(f"财联社7x24电报抓取失败: {exc}")

    seen_flashes = set()
    dedup_flashes: List[Dict[str, Any]] = []
    for entry in raw_flashes:
        src = str(entry.get("source", "") or "")
        ttl = str(entry.get("title", "") or "")
        pt = str(entry.get("publish_time", "") or "")
        dedup_key = (src, ttl[:80], pt)
        if dedup_key in seen_flashes:
            continue
        seen_flashes.add(dedup_key)
        dedup_flashes.append(entry)

    dedup_flashes.sort(key=lambda x: str(x.get("publish_time", "") or ""), reverse=True)

    for entry in dedup_flashes:
        text = f"{entry.get('title', '')} {entry.get('content', '')}"
        related_codes = set(entry.get("related_codes") or [])
        matched_codes: List[str] = []
        for s in target_stocks:
            c = str(s.get("code", "")).split(".")[0].zfill(6)
            n = str(s.get("name", "")).strip()
            if (c and c in related_codes) or (c and c in text) or (n and len(n) >= 2 and n in text):
                if c not in matched_codes:
                    matched_codes.append(c)
                matched = dict(entry)
                matched["code"] = c
                all_items.append(matched)
        if len(market_flashes) < 50:
            market_flashes.append({
                "title": str(entry.get("title", "") or "")[:160],
                "content": str(entry.get("content", "") or "")[:240],
                "publish_time": str(entry.get("publish_time", "") or ""),
                "source": str(entry.get("source", "") or ""),
                "url": str(entry.get("url", "") or ""),
                "matched_codes": matched_codes,
            })

    if not any_success or (not all_items and errors):
        return {
            "status": "FETCH_FAILED",
            "items": [],
            "errors": errors,
            "sources_used": sources_used,
            "market_flashes": market_flashes,
        }
    if not all_items:
        return {
            "status": "EMPTY",
            "items": [],
            "errors": errors,
            "sources_used": sources_used,
            "market_flashes": market_flashes,
        }
    return {
        "status": "AVAILABLE",
        "items": all_items,
        "errors": errors,
        "sources_used": sources_used,
        "market_flashes": market_flashes,
    }
