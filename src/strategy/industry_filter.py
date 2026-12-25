from typing import List, Dict, Any, Set, Optional

_UNKNOWN_LABELS = {"其他", "未知", "", "None", "nan", "NAN"}


def _industry_key(ind: Any) -> str:
    s = str(ind or "").strip()
    return "__UNKNOWN__" if s in _UNKNOWN_LABELS else s


def select_top_candidates_with_industry_exclusion(
    ranked_stocks: List[Dict[str, Any]],
    n: int = 2,
    existing_industries: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    chosen = []
    used_industries = {_industry_key(x) for x in existing_industries} if existing_industries else set()

    for stock in ranked_stocks:
        key = _industry_key(stock.get("industry", "未知"))
        if key not in used_industries:
            chosen.append(stock)
            used_industries.add(key)
            if len(chosen) >= n:
                break
    return chosen
