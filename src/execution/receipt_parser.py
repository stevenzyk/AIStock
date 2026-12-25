from __future__ import annotations

import hashlib
import io
import re
from typing import Any, Dict, List
import pandas as pd


def compute_receipt_dedup_hash(trade_date: str, code: str, action: str, shares: int, price: float) -> str:
    payload = f"{trade_date.strip()}|{str(code).split('.')[0].zfill(6)}|{action.upper()}|{int(shares)}|{float(price):.4f}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def parse_receipt_text(text: str, default_date: str = "") -> List[Dict[str, Any]]:
    """
    解析券商 App 复制粘贴的成交回报文本（例如：'买入 300001 特锐德 1200股 成交均价 18.52'）。
    """
    if not text or not text.strip():
        return []

    results: List[Dict[str, Any]] = []
    for raw_line in text.strip().splitlines():
        line = raw_line.strip()
        if not line:
            continue

        action = "BUY"
        if any(k in line for k in ("卖出", "证券卖出", "SELL")) or re.search(r"\bS\b", line, re.IGNORECASE):
            action = "SELL"

        code_m = re.search(r"\b(60\d{4}|00\d{4}|30\d{4}|68\d{4}|[489]\d{5})\b", line)
        if not code_m:
            continue
        code = code_m.group(1)

        date_m = re.search(r"(\d{4}[-/]\d{2}[-/]\d{2})", line)
        trade_date = date_m.group(1).replace("/", "-") if date_m else default_date

        shares_m = re.search(r"(\d+)\s*股", line)
        if not shares_m:
            # 兜底提取 100 整数倍数字
            nums = [int(x) for x in re.findall(r"\b(\d{3,7})\b", line) if x != code and int(x) % 100 == 0]
            shares = nums[0] if nums else 0
        else:
            shares = int(shares_m.group(1))

        # 价格通常含小数点或跟在 价格/均价/成交价 后
        price_m = re.search(r"(?:成交均价|成交价|均价|价格|@)\s*[:：]?\s*(\d+(?:\.\d+)?)", line)
        if price_m:
            price = float(price_m.group(1))
        else:
            dec_nums = [float(x) for x in re.findall(r"\b(\d+\.\d{1,4})\b", line)]
            price = dec_nums[0] if dec_nums else 0.0

        name = ""
        name_m = re.search(rf"{code}\s+([\u4e00-\u9fa5A-Za-z0-9\*]+)", line)
        if name_m:
            cand_name = name_m.group(1)
            if not re.match(r"^\d+股?$", cand_name):
                name = cand_name

        if shares > 0 and price > 0:
            results.append({
                "date": trade_date,
                "code": code,
                "name": name,
                "action": action,
                "shares": shares,
                "price": round(price, 4),
                "dedup_hash": compute_receipt_dedup_hash(trade_date, code, action, shares, price),
            })
    return results


_CODE_COLS = ("证券代码", "股票代码", "代码", "code", "symbol")
_NAME_COLS = ("证券名称", "股票名称", "名称", "name")
_ACTION_COLS = ("买卖标志", "操作", "方向", "业务名称", "action", "direction")
_PRICE_COLS = ("成交均价", "成交价格", "成交价", "price", "exec_price")
_SHARES_COLS = ("成交数量", "成交股数", "数量", "股数", "shares", "volume")
_DATE_COLS = ("成交日期", "日期", "委托日期", "date", "trade_date")


def _find_col(cols: List[str], candidates: tuple[str, ...]) -> str | None:
    lower_map = {str(c).strip().lower(): str(c) for c in cols}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def parse_broker_csv(data: bytes, default_date: str = "") -> List[Dict[str, Any]]:
    """
    解析国投/华泰/中信等券商交割单 CSV（兼容 UTF-8-SIG 与 GBK 编码）并生成 dedup_hash 防重复入账。
    """
    if not data:
        return []

    text = None
    for enc in ("utf-8-sig", "gbk", "gb18030", "utf-8"):
        try:
            text = data.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        raise ValueError("无法识别 CSV 文件编码，请导出 UTF-8 或 GBK 格式")

    df = pd.read_csv(io.StringIO(text), sep=None, engine="python", dtype=str).fillna("")
    if df.empty:
        return []

    cols = list(df.columns)
    c_code = _find_col(cols, _CODE_COLS)
    c_name = _find_col(cols, _NAME_COLS)
    c_act = _find_col(cols, _ACTION_COLS)
    c_price = _find_col(cols, _PRICE_COLS)
    c_shares = _find_col(cols, _SHARES_COLS)
    c_date = _find_col(cols, _DATE_COLS)

    if not c_code or not c_price or not c_shares:
        raise ValueError("CSV 缺少必需列（证券代码 / 成交均价 / 成交数量）")

    items: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        raw_code = re.sub(r"\D", "", str(row[c_code]).strip())
        if len(raw_code) != 6:
            continue
        act_raw = str(row[c_act]).strip().upper() if c_act else "BUY"
        action = "SELL" if any(k in act_raw for k in ("卖", "SELL", "S")) else "BUY"
        try:
            price = float(str(row[c_price]).replace(",", "").strip())
            shares = abs(int(float(str(row[c_shares]).replace(",", "").strip())))
        except (ValueError, TypeError):
            continue
        if price <= 0 or shares <= 0:
            continue

        t_date = str(row[c_date]).strip().replace("/", "-") if c_date else default_date
        if re.match(r"^\d{8}$", t_date):
            t_date = f"{t_date[:4]}-{t_date[4:6]}-{t_date[6:8]}"
        name = str(row[c_name]).strip() if c_name else ""

        items.append({
            "date": t_date,
            "code": raw_code,
            "name": name,
            "action": action,
            "shares": shares,
            "price": round(price, 4),
            "dedup_hash": compute_receipt_dedup_hash(t_date, raw_code, action, shares, price),
        })
    return items
