import os
import sys
import tempfile
from pathlib import Path
from typing import Dict, Any, Optional
from dotenv import load_dotenv

load_dotenv(override=True)

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass


def _parse_bool(val: Any, default: bool = False) -> bool:
    if isinstance(val, bool):
        return val
    if val is None:
        return default
    return str(val).strip().lower() in ("1", "true", "yes", "on")


def _format_env_value(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if val is None:
        return ""
    s = str(val).replace("\r", "").replace("\n", "")
    if any(ch in s for ch in (" ", "\t", "#", '"', "'", "$")):
        escaped = s.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    return s


class Settings:
    def __init__(self):
        self.PROJECT_ROOT = os.getenv("PROJECT_ROOT", str(Path(__file__).resolve().parent.parent))
        self.ENV_FILE = os.path.join(self.PROJECT_ROOT, ".env")
        self.COMMISSION_RATE = 0.00025
        self.MIN_COMMISSION = 5.0
        self.TRANSFER_FEE_RATE = 0.00008
        self.STAMP_DUTY_RATE = 0.0005
        self.SLIPPAGE_RATE = 0.001
        self.BUFFER_BUY_MARGIN = 0.015

        # v5 通达信专业财务质地排雷门禁阈值
        self.MAX_DEBT_RATIO = 0.70          # 资产负债率 > 70% 剔除
        self.MAX_GOODWILL_RATIO = 0.30      # 商誉占净资产 > 30% 剔除

        self.STORAGE_DIR = os.path.join(self.PROJECT_ROOT, "storage")
        self.DATA_DIR = os.path.join(self.PROJECT_ROOT, "data")
        self.PORTFOLIO_DIR = os.path.join(self.STORAGE_DIR, "portfolio")
        self.MODELS_DIR = os.path.join(self.STORAGE_DIR, "models")
        self.LOGS_DIR = os.path.join(self.STORAGE_DIR, "logs")
        self.LOG_DIR = self.LOGS_DIR
        self.FINANCE_DIR = os.path.join(self.DATA_DIR, "finance_parquet")
        self.QLIB_DIR = os.path.join(self.DATA_DIR, "qlib_bin")
        self.TDX_DIR = os.path.join(self.PROJECT_ROOT, "vipdoc", "cw")

        self.LIVE_PORTFOLIO_FILE = os.path.join(self.PORTFOLIO_DIR, "live_portfolio.json")
        self.SIMULATION_PORTFOLIO_FILE = os.path.join(self.PORTFOLIO_DIR, "simulation_portfolio.json")
        self.PENDING_ORDERS_FILE = os.path.join(self.PORTFOLIO_DIR, "pending_orders.json")
        self.COOLDOWN_LOCKS_FILE = os.path.join(self.PORTFOLIO_DIR, "cooldown_locks.json")
        self.EOD_EXIT_PLAN_FILE = os.path.join(self.PORTFOLIO_DIR, "eod_exit_plan.json")
        self.MARKET_LIGHT_HISTORY_FILE = os.path.join(self.PORTFOLIO_DIR, "market_light_history.json")
        self.MIDWEEK_FILLIN_PLAN_FILE = os.path.join(self.PORTFOLIO_DIR, "midweek_fillin_plan.json")
        self.WATCHLIST_FILE = os.path.join(self.PORTFOLIO_DIR, "watchlist.json")
        self.INTELLIGENCE_AUDIT_FILE = os.path.join(self.PORTFOLIO_DIR, "intelligence_audit.json")
        self.DB_FILE = os.path.join(self.STORAGE_DIR, "portfolio.db")

        self.WEB_PORT = int(os.getenv("WEB_PORT", "8601"))
        self.WEB_HOST = os.getenv("WEB_HOST", "0.0.0.0")
        self.WEB_ADMIN_USERNAME = os.getenv("WEB_ADMIN_USERNAME", "admin")
        self.WEB_ADMIN_PASSWORD_HASH = os.getenv("WEB_ADMIN_PASSWORD_HASH", "cc2c3f955a618f371c6cbf7e5e136c5006e69ab185e0423c7652d2bb41b7a73a")
        self.WEB_ADMIN_SALT = os.getenv("WEB_ADMIN_SALT", "0123456789abcdef0123456789abcdef")

        self._load_dynamic_fields()
        self._env_signature = self._get_env_signature()

    def _load_dynamic_fields(self) -> None:
        self.TOTAL_CAPITAL = float(os.getenv("TOTAL_CAPITAL", "50000.0"))
        self.TARGET_POSITIONS = int(os.getenv("TARGET_POSITIONS", "2"))
        self.STOP_LOSS_THRESHOLD = float(os.getenv("STOP_LOSS_THRESHOLD", "-0.08"))
        self.STOP_LOSS_NEAR_RATIO = float(os.getenv("STOP_LOSS_NEAR_RATIO", "0.8"))
        self.BREAKEVEN_TRIGGER_GAIN_PCT = float(os.getenv("BREAKEVEN_TRIGGER_GAIN_PCT", "0.10"))
        self.BREAKEVEN_LOCK_STOP_PCT = float(os.getenv("BREAKEVEN_LOCK_STOP_PCT", "0.00"))
        self.EOD_TREND_EXIT_CMF20_THRESHOLD = float(os.getenv("EOD_TREND_EXIT_CMF20_THRESHOLD", "-0.05"))
        self.STOP_LOSS_COOLDOWN_DAYS = max(0, int(os.getenv("STOP_LOSS_COOLDOWN_DAYS", "5")))
        self.ACCOUNT_STOPLOSS_GUARD_WINDOW_DAYS = max(1, int(os.getenv("ACCOUNT_STOPLOSS_GUARD_WINDOW_DAYS", "15")))
        self.ACCOUNT_STOPLOSS_GUARD_LIMIT = max(0, int(os.getenv("ACCOUNT_STOPLOSS_GUARD_LIMIT", "2")))
        self.MIN_CASHFLOW_TO_ASSETS = float(os.getenv("MIN_CASHFLOW_TO_ASSETS", "-0.04"))
        self.BUFFER_KEEP_TOP = int(os.getenv("BUFFER_KEEP_TOP", "8"))
        self.BUFFER_DROP_TOP = int(os.getenv("BUFFER_DROP_TOP", "15"))
        self.MAX_PRICE_LIMIT = float(os.getenv("MAX_PRICE_LIMIT", "30.0"))
        self.ALLOW_CHINEXT = _parse_bool(os.getenv("ALLOW_CHINEXT", "false"), default=False)
        self.MIN_PRICE_LIMIT = float(os.getenv("MIN_PRICE_LIMIT", "2.0"))
        self.LOW_PRICE_ROE_CHECK_LIMIT = float(os.getenv("LOW_PRICE_ROE_CHECK_LIMIT", "3.0"))
        self.CRASH_BAR_5D_MAIN_PCT = float(os.getenv("CRASH_BAR_5D_MAIN_PCT", "-9.5"))
        self.CRASH_BAR_5D_CHINEXT_PCT = float(os.getenv("CRASH_BAR_5D_CHINEXT_PCT", "-11.5"))
        self.MIN_ORDER_AMOUNT_LIMIT = float(os.getenv("MIN_ORDER_AMOUNT_LIMIT", "15000.0"))
        self.MIN_TRADE_AMOUNT = self.MIN_ORDER_AMOUNT_LIMIT

        self.FEISHU_WEBHOOK_URL = os.getenv("FEISHU_WEBHOOK_URL", "")
        self.FEISHU_SECRET = os.getenv("FEISHU_SECRET", "")
        self.FEISHU_KEYWORD = os.getenv("FEISHU_KEYWORD", "AIStock")
        self.FEISHU_QUIET_HOURS = os.getenv("FEISHU_QUIET_HOURS", "")
        self.INTRADAY_HEARTBEAT_ENABLED = _parse_bool(os.getenv("INTRADAY_HEARTBEAT_ENABLED", "true"), default=True)
        self.INTRADAY_HEARTBEAT_INTERVAL_MINUTES = max(1, int(os.getenv("INTRADAY_HEARTBEAT_INTERVAL_MINUTES", "5")))
        self.MAX_BIAS_MA5_PCT = float(os.getenv("MAX_BIAS_MA5_PCT", "5.0"))
        self.OPEN_GAP_DOWN_SKIP_PCT = float(os.getenv("OPEN_GAP_DOWN_SKIP_PCT", "-0.03"))
        self.OPEN_GAP_UP_SKIP_PCT = float(os.getenv("OPEN_GAP_UP_SKIP_PCT", "0.05"))
        self.ENABLE_TOP20_CHIP_FLOW = _parse_bool(os.getenv("ENABLE_TOP20_CHIP_FLOW", "true"), default=True)
        self.STRICT_MISSING_FINANCIALS = _parse_bool(os.getenv("STRICT_MISSING_FINANCIALS", "true"), default=True)
        self.LLM_RISK_AUDIT_ENABLED = _parse_bool(os.getenv("LLM_RISK_AUDIT_ENABLED", "false"), default=False)
        self.LLM_API_BASE = os.getenv("LLM_API_BASE", "")
        self.LLM_API_KEY = os.getenv("LLM_API_KEY", "")
        self.LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat")
        self.WEEKEND_RETRAIN_ENABLED = _parse_bool(os.getenv("WEEKEND_RETRAIN_ENABLED", "true"), default=True)
        self.ENABLE_TRAILING_TAKE_PROFIT = _parse_bool(os.getenv("ENABLE_TRAILING_TAKE_PROFIT", "false"), default=False)
        self.MIDWEEK_FILLIN_ENABLED = _parse_bool(os.getenv("MIDWEEK_FILLIN_ENABLED", "true"), default=True)
        self.MIDWEEK_FILLIN_CONFIRM_DAYS = max(1, int(os.getenv("MIDWEEK_FILLIN_CONFIRM_DAYS", "2")))
        self.MIDWEEK_FILLIN_STRONG_SCORE = float(os.getenv("MIDWEEK_FILLIN_STRONG_SCORE", "65.0"))
        self.MIDWEEK_FILLIN_MIN_CASH = float(os.getenv("MIDWEEK_FILLIN_MIN_CASH", "20000.0"))
        self.WATCHLIST_ALERT_ENABLED = _parse_bool(os.getenv("WATCHLIST_ALERT_ENABLED", "true"), default=True)
        self.WATCHLIST_GRADE_A_TOP_PCT = float(os.getenv("WATCHLIST_GRADE_A_TOP_PCT", "0.10"))
        self.HITHINK_FINANCE_API_KEY = os.getenv("HITHINK_FINANCE_API_KEY", "").strip()
        self.HITHINK_API_BASE = os.getenv("HITHINK_API_BASE", "https://fuyao.aicubes.cn").strip().rstrip("/")
        self.HITHINK_API_ENABLED = _parse_bool(
            os.getenv("HITHINK_API_ENABLED", "true" if self.HITHINK_FINANCE_API_KEY else "false"),
            default=bool(self.HITHINK_FINANCE_API_KEY),
        )

    def _get_env_signature(self):
        try:
            if not os.path.exists(self.ENV_FILE):
                return None
            st = os.stat(self.ENV_FILE)
            return (st.st_mtime_ns, st.st_size, st.st_ino)
        except OSError:
            return None

    def reload_from_env(self, force: bool = False) -> bool:
        """检测 .env 变更并热重载配置（基于 mtime_ns/size/inode 签名，杜绝同秒精度漏检）"""
        current_sig = self._get_env_signature()
        if not force and current_sig == self._env_signature:
            return False
        if os.path.exists(self.ENV_FILE):
            load_dotenv(self.ENV_FILE, override=True)
        self._load_dynamic_fields()
        self._env_signature = current_sig
        return True

    def save_env_updates(self, updates: Dict[str, Any], env_path: Optional[str] = None) -> str:
        """原子更新 .env 中的指定配置项，保留注释、清理换行与特殊字符、去重同名 Key，并触发热重载"""
        target_path = env_path or self.ENV_FILE
        formatted: Dict[str, str] = {}
        raw_env_values: Dict[str, str] = {}
        for k, v in updates.items():
            formatted[k] = _format_env_value(v)
            if isinstance(v, bool):
                raw_env_values[k] = "true" if v else "false"
            elif v is None:
                raw_env_values[k] = ""
            else:
                raw_env_values[k] = str(v).replace("\r", "").replace("\n", "")

        existing_lines = []
        if os.path.exists(target_path):
            with open(target_path, "r", encoding="utf-8") as f:
                existing_lines = f.readlines()

        remaining = dict(formatted)
        updated_keys = set(formatted.keys())
        new_lines = []
        for line in existing_lines:
            stripped = line.strip()
            if stripped and not stripped.startswith("#") and "=" in stripped:
                lhs = stripped.split("=", 1)[0].strip()
                if lhs.startswith("export "):
                    key_part = lhs[len("export "):].strip()
                else:
                    key_part = lhs
                if key_part in updated_keys:
                    if key_part in remaining:
                        new_lines.append(f"{key_part}={remaining.pop(key_part)}\n")
                    # 同名重复旧行直接丢弃，防止 load_dotenv 后值覆盖新值
                    continue
            new_lines.append(line)

        if new_lines and not new_lines[-1].endswith("\n"):
            new_lines[-1] = new_lines[-1] + "\n"
        for k, v in remaining.items():
            new_lines.append(f"{k}={v}\n")

        parent_dir = os.path.dirname(os.path.abspath(target_path))
        os.makedirs(parent_dir, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(prefix=".env_tmp_", dir=parent_dir)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as tmp_f:
                tmp_f.writelines(new_lines)
            os.replace(tmp_path, target_path)
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

        if os.path.abspath(target_path) == os.path.abspath(self.ENV_FILE):
            for k, v in raw_env_values.items():
                os.environ[k] = v
            self.reload_from_env(force=True)
        return target_path

    def init_directories(self):
        for p in [self.STORAGE_DIR, self.DATA_DIR, self.PORTFOLIO_DIR, self.MODELS_DIR, self.LOGS_DIR, self.FINANCE_DIR, self.QLIB_DIR]:
            os.makedirs(p, exist_ok=True)

_settings = None

def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
        _settings.init_directories()
    return _settings
