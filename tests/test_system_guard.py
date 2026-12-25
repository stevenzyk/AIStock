import pytest

from src.utils import system_guard


def test_check_retrain_ram_guard_blocks_low_ram(monkeypatch):
    monkeypatch.setattr(system_guard, "get_system_total_ram_mb", lambda: 1707.0)
    ok, ram_mb, msg = system_guard.check_retrain_ram_guard()
    assert ok is False
    assert ram_mb == 1707.0
    assert "1707 MB" in msg
    assert "2500 MB" in msg

    # force=True 允许显式绕过
    ok_force, _, msg_force = system_guard.check_retrain_ram_guard(force=True)
    assert ok_force is True
    assert msg_force == ""


def test_check_retrain_ram_guard_allows_high_ram(monkeypatch):
    monkeypatch.setattr(system_guard, "get_system_total_ram_mb", lambda: 4096.0)
    ok, ram_mb, msg = system_guard.check_retrain_ram_guard()
    assert ok is True
    assert ram_mb == 4096.0
    assert msg == ""


def test_train_pipeline_fails_fast_on_low_ram(monkeypatch, tmp_path):
    monkeypatch.setattr(system_guard, "get_system_total_ram_mb", lambda: 1707.0)
    from scripts.train_model import train_pipeline

    # 故意传入不存在的 data_path：应先触发低内存熔断，而非先读盘报 FileNotFoundError
    with pytest.raises(system_guard.LowMemoryGuardError, match="1707 MB"):
        train_pipeline(data_path=str(tmp_path / "does_not_exist.parquet"))


def test_sync_historical_panel_fails_fast_on_low_ram(monkeypatch, tmp_path):
    monkeypatch.setattr(system_guard, "get_system_total_ram_mb", lambda: 1707.0)
    from src.data.history_panel import sync_historical_panel

    with pytest.raises(system_guard.LowMemoryGuardError, match="5 年全市场历史行情回补"):
        sync_historical_panel(output_path=str(tmp_path / "kline_panel.parquet"))


def test_sync_and_retrain_local_account_gate_and_dry_run(monkeypatch, tmp_path):
    from types import SimpleNamespace
    import scripts.sync_and_retrain_local as srl

    # 1. account.txt 解析（不硬编码密码）
    acc = tmp_path / "account.txt"
    acc.write_text("username: root\npassword: Secret!123\nip: 1.2.3.4\nport: 2222\n", encoding="utf-8")
    parsed = srl.parse_cloud_account(acc)
    assert parsed == {"host": "1.2.3.4", "port": 2222, "user": "root", "password": "Secret!123"}

    # 2. 模型质检门禁
    mdl_file = tmp_path / "lgb_model.txt"
    mdl_file.write_text("tree\n", encoding="utf-8")
    ok, msg = srl.validate_trained_model(
        SimpleNamespace(summary={"num_trees": 50, "oos_rank_ic": 0.04}),
        mdl_file,
        min_rank_ic=0.0,
    )
    assert ok is True and "trees=50" in msg

    bad_ok, bad_msg = srl.validate_trained_model(
        SimpleNamespace(summary={"num_trees": 50, "oos_rank_ic": -0.02}),
        mdl_file,
        min_rank_ic=0.0,
    )
    assert bad_ok is False and "RankIC" in bad_msg

    # 3. 低内存保护拦截
    monkeypatch.setattr(system_guard, "get_system_total_ram_mb", lambda: 1707.0)
    with pytest.raises(system_guard.LowMemoryGuardError):
        srl.run_sync_and_retrain(skip_pull=True, dry_run=True)

    # 4. 高内存 --skip-pull --dry-run 不触发 SSH，完整闭环
    monkeypatch.setattr(system_guard, "get_system_total_ram_mb", lambda: 16384.0)
    fake_settings = SimpleNamespace(MODELS_DIR=str(tmp_path))
    monkeypatch.setattr(srl, "get_settings", lambda: fake_settings)

    def fake_train(output_path=None):
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("tree\n")
        return SimpleNamespace(summary={"num_trees": 80, "oos_rank_ic": 0.055})

    monkeypatch.setattr(srl, "train_pipeline", fake_train)
    res = srl.run_sync_and_retrain(skip_pull=True, dry_run=True)
    assert res["push_result"] == "DRY_RUN_SKIPPED"
    assert "trees=80" in res["quality_msg"]
