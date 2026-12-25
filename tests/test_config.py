import os
from pathlib import Path
from src.config import Settings, get_settings

def test_settings_default_values(monkeypatch):
    monkeypatch.delenv("FEISHU_KEYWORD", raising=False)
    settings = Settings()
    assert settings.TOTAL_CAPITAL == 50000.0
    assert settings.TARGET_POSITIONS == 2
    assert settings.COMMISSION_RATE == 0.00025
    assert settings.MIN_COMMISSION == 5.0
    assert settings.STAMP_DUTY_RATE == 0.0005
    assert settings.SLIPPAGE_RATE == 0.001
    assert settings.STOP_LOSS_THRESHOLD == -0.08
    assert settings.BUFFER_KEEP_TOP == 8
    assert settings.BUFFER_DROP_TOP == 15
    assert settings.MAX_PRICE_LIMIT == 30.0
    assert settings.MIN_ORDER_AMOUNT_LIMIT == 15000.0
    assert settings.MIN_TRADE_AMOUNT == 15000.0
    assert settings.LOG_DIR == settings.LOGS_DIR
    assert settings.MAX_DEBT_RATIO == 0.70
    assert settings.MAX_GOODWILL_RATIO == 0.30
    assert settings.FEISHU_KEYWORD == "AIStock"

def test_storage_paths_creation(tmp_path):
    os.environ["PROJECT_ROOT"] = str(tmp_path)
    settings = Settings()
    settings.init_directories()
    assert Path(settings.STORAGE_DIR).exists()
    assert Path(settings.PORTFOLIO_DIR).exists()
    assert Path(settings.MODELS_DIR).exists()
    assert Path(settings.DATA_DIR).exists()
    assert Path(settings.FINANCE_DIR).exists()
    assert Path(settings.QLIB_DIR).exists()

def test_settings_admin_auth_defaults(tmp_path, monkeypatch):
    for key in ("WEB_ADMIN_USERNAME", "WEB_ADMIN_PASSWORD_HASH", "WEB_ADMIN_SALT"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("PROJECT_ROOT", str(tmp_path))
    settings = Settings()
    assert settings.WEB_ADMIN_USERNAME == "admin"
    assert settings.WEB_ADMIN_SALT == "0123456789abcdef0123456789abcdef"
    assert settings.WEB_ADMIN_PASSWORD_HASH == "cc2c3f955a618f371c6cbf7e5e136c5006e69ab185e0423c7652d2bb41b7a73a"


def test_settings_heartbeat_defaults_and_env_persistence(tmp_path, monkeypatch):
    # 使用 monkeypatch 彻底隔离所有可能被 .env 改动的环境变量，防止污染后续测试
    for key in (
        "PROJECT_ROOT",
        "INTRADAY_HEARTBEAT_ENABLED",
        "INTRADAY_HEARTBEAT_INTERVAL_MINUTES",
        "FEISHU_KEYWORD",
        "STOP_LOSS_THRESHOLD",
        "EXISTING_KEY",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("PROJECT_ROOT", str(tmp_path))

    env_file = tmp_path / ".env"
    env_file.write_text(
        "# Keep comment\n"
        "EXISTING_KEY=hello\n"
        "FEISHU_KEYWORD=旧哨兵1\n"
        "export FEISHU_KEYWORD=旧哨兵2\n",
        encoding="utf-8"
    )

    s1 = Settings()
    s2 = Settings()
    assert s1.INTRADAY_HEARTBEAT_ENABLED is True
    assert s1.INTRADAY_HEARTBEAT_INTERVAL_MINUTES == 5

    # 保存更新到 .env：验证换行清理、特殊字符引号转义、重复 Key 去重以及原注释保留
    s1.save_env_updates({
        "FEISHU_KEYWORD": "AIStock 哨兵#1\n",
        "INTRADAY_HEARTBEAT_ENABLED": False,
        "INTRADAY_HEARTBEAT_INTERVAL_MINUTES": 15,
        "STOP_LOSS_THRESHOLD": -0.06,
    })
    content = env_file.read_text(encoding="utf-8")
    assert "# Keep comment" in content
    assert "EXISTING_KEY=hello" in content
    assert content.count("FEISHU_KEYWORD=") == 1
    assert 'FEISHU_KEYWORD="AIStock 哨兵#1"' in content
    assert "INTRADAY_HEARTBEAT_ENABLED=false" in content
    assert "INTRADAY_HEARTBEAT_INTERVAL_MINUTES=15" in content
    assert s1.FEISHU_KEYWORD == "AIStock 哨兵#1"
    assert s1.INTRADAY_HEARTBEAT_ENABLED is False
    assert s1.INTRADAY_HEARTBEAT_INTERVAL_MINUTES == 15
    assert s1.STOP_LOSS_THRESHOLD == -0.06

    # 验证跨实例 reload_from_env(force=False) 基于 inode/mtime_ns 签名自动检测到 .env 变更
    assert s2.reload_from_env(force=False) is True
    assert s2.FEISHU_KEYWORD == "AIStock 哨兵#1"
    assert s2.INTRADAY_HEARTBEAT_INTERVAL_MINUTES == 15
    assert s2.INTRADAY_HEARTBEAT_ENABLED is False
    assert s2.STOP_LOSS_THRESHOLD == -0.06
    # 文件未变化时再次调用返回 False
    assert s2.reload_from_env(force=False) is False
