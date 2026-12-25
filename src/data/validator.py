from typing import Tuple, Dict, Any, List
import pandas as pd

def cross_validate_closing_prices(
    df_primary: pd.DataFrame, 
    df_secondary: pd.DataFrame, 
    tolerance: float = 0.002
) -> Tuple[bool, Dict[str, Any]]:
    merged = pd.merge(
        df_primary[["code", "close"]], 
        df_secondary[["code", "close"]], 
        on="code", 
        suffixes=("_pri", "_sec")
    )
    if merged.empty:
        return False, {"error": "No overlapping stock codes between feeds", "discrepancies": []}
    
    merged["diff_ratio"] = (merged["close_pri"] - merged["close_sec"]).abs() / merged["close_pri"]
    violations = merged[merged["diff_ratio"] > tolerance]
    
    discrepancies: List[Dict[str, Any]] = []
    for _, row in violations.iterrows():
        discrepancies.append({
            "code": row["code"],
            "primary_close": float(row["close_pri"]),
            "secondary_close": float(row["close_sec"]),
            "diff_ratio": float(row["diff_ratio"])
        })
    
    is_valid = len(discrepancies) == 0
    return is_valid, {
        "total_checked": len(merged),
        "violations_count": len(discrepancies),
        "discrepancies": discrepancies
    }
