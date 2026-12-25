from __future__ import annotations

import time
import pandas as pd
import pytest

from src.data.circuit_breaker import (
    DATA_SOURCE_BREAKERS,
    BreakerState,
    format_breaker_snapshots_for_display,
    get_all_breaker_snapshots,
    set_breaker_health_path,
)
from src.data.tdx_provider import TdxProvider
from src.storage.json_storage import atomic_write_json, read_json_safe


def _clear_breaker_in_memory(name: str) -> None:
    """模拟新启动进程的内存初始态（不触发磁盘写入）。"""
    br = DATA_SOURCE_BREAKERS[name]
    with br._lock:
        br._state = BreakerState.CLOSED
        br._failure_count = 0
        br._opened_at = None
        br._opened_at_epoch = None
        br._last_success_at = None
        br._last_error = ""
        br._last_duration_ms = None
        br._updated_at = None
        br._last_persisted_at = 0.0
        br._half_open_probe_in_flight = False


@pytest.fixture
def isolated_breakers(tmp_path):
    health_path = str(tmp_path / "breaker_health.json")
    set_breaker_health_path(health_path)
    for name in list(DATA_SOURCE_BREAKERS.keys()):
        _clear_breaker_in_memory(name)
    try:
        yield health_path
    finally:
        set_breaker_health_path(None)
        for name in list(DATA_SOURCE_BREAKERS.keys()):
            _clear_breaker_in_memory(name)


def test_format_breaker_snapshots_for_display_columns_and_states(isolated_breakers):
    snaps = get_all_breaker_snapshots(include_persisted=False)
    assert len(snaps) == 7
    assert "hithink_api" in snaps

    rows = format_breaker_snapshots_for_display(snaps)
    assert len(rows) == 7
    expected_cols = ["数据源", "健康状态", "连续失败", "冷却剩余", "最近耗时", "最近成功时间", "上报进程", "最近报错"]
    assert list(rows[0].keys()) == expected_cols
    assert all(r["健康状态"] == "⚪ 待命中 (CLOSED)" for r in rows)

    DATA_SOURCE_BREAKERS["tdx_quotes"].record_success(duration_ms=42.6)
    for _ in range(3):
        DATA_SOURCE_BREAKERS["akshare_em"].record_failure("HTTP 429 rate limit")

    updated_rows = format_breaker_snapshots_for_display(get_all_breaker_snapshots(include_persisted=False))
    by_src = {r["数据源"]: r for r in updated_rows}

    tdx_row = next(v for k, v in by_src.items() if "[tdx_quotes]" in k)
    assert tdx_row["健康状态"] == "🟢 正常 (CLOSED)"
    assert tdx_row["最近耗时"] == "43 ms"
    assert tdx_row["最近成功时间"] != "暂无记录"
    assert tdx_row["最近报错"] == "无"

    em_row = next(v for k, v in by_src.items() if "[akshare_em]" in k)
    assert em_row["健康状态"] == "🔴 熔断冷却 (OPEN)"
    assert em_row["连续失败"] == "3"
    assert em_row["冷却剩余"].endswith("s")
    assert "429" in em_row["最近报错"]


def test_cross_process_persistence_merge_and_cooldown_expiry(isolated_breakers, monkeypatch):
    # 模拟后台 daemon 进程写入 tdx_quotes 成功与 akshare_em 熔断
    monkeypatch.setenv("AISTOCK_PROCESS_ROLE", "daemon")
    DATA_SOURCE_BREAKERS["tdx_quotes"].record_success(duration_ms=88.2)
    for _ in range(3):
        DATA_SOURCE_BREAKERS["akshare_em"].record_failure("connect timeout")

    # 模拟全新启动的 web 进程（内存为空）读取持久化状态
    _clear_breaker_in_memory("tdx_quotes")
    _clear_breaker_in_memory("akshare_em")
    monkeypatch.setenv("AISTOCK_PROCESS_ROLE", "web")

    merged = get_all_breaker_snapshots(include_persisted=True)
    assert merged["tdx_quotes"]["last_duration_ms"] == 88.2
    assert merged["tdx_quotes"]["last_success_at"] is not None
    assert merged["tdx_quotes"]["process"] == "daemon"
    assert merged["akshare_em"]["state"] == "OPEN"
    assert merged["akshare_em"]["cooldown_remaining_sec"] > 0

    # 模拟磁盘上 akshare_em 的 opened_at_epoch 已过期 -> 动态转为 HALF_OPEN
    doc = read_json_safe(isolated_breakers, {})
    doc["breakers"]["akshare_em"]["opened_at_epoch"] = time.time() - 600.0
    doc["breakers"]["akshare_em"]["updated_at"] = time.time() + 1.0
    atomic_write_json(isolated_breakers, doc)

    merged_after_exp = get_all_breaker_snapshots(include_persisted=True)
    assert merged_after_exp["akshare_em"]["state"] == "HALF_OPEN"
    assert merged_after_exp["akshare_em"]["cooldown_remaining_sec"] == 0

    # 模拟 web 进程更新 hithink_api -> atomic_update_json 不可覆盖 daemon 的 tdx_quotes 记录
    DATA_SOURCE_BREAKERS["hithink_api"].record_success(duration_ms=120.0)
    final_doc = read_json_safe(isolated_breakers, {})
    assert final_doc["breakers"]["tdx_quotes"]["last_duration_ms"] == 88.2
    assert final_doc["breakers"]["tdx_quotes"]["process"] == "daemon"
    assert final_doc["breakers"]["hithink_api"]["last_duration_ms"] == 120.0
    assert final_doc["breakers"]["hithink_api"]["process"] == "web"


def test_tdx_fetch_realtime_price_updates_breaker(isolated_breakers, monkeypatch):
    provider = TdxProvider()

    class _FakeClient:
        def __init__(self, mode):
            self.mode = mode

        def minute(self, symbol):
            if self.mode == "ok":
                return pd.DataFrame({"price": [25.5, 25.88]})
            if self.mode == "empty":
                return pd.DataFrame()
            raise TimeoutError("tcp timeout")

    # 1. 成功路径记录耗时与成功时间
    monkeypatch.setattr(provider, "get_client", lambda: _FakeClient("ok"))
    assert provider.fetch_realtime_price("600685") == 25.88
    snap_ok = DATA_SOURCE_BREAKERS["tdx_quotes"].get_snapshot()
    assert snap_ok["last_success_at"] is not None
    assert snap_ok["last_duration_ms"] is not None
    assert snap_ok["failure_count"] == 0

    # 2. 空 DataFrame（如停牌）走 record_inconclusive，不累计失败
    monkeypatch.setattr(provider, "get_client", lambda: _FakeClient("empty"))
    assert provider.fetch_realtime_price("600685") is None
    assert DATA_SOURCE_BREAKERS["tdx_quotes"].get_snapshot()["failure_count"] == 0

    # 3. 异常路径累计失败次数与报错摘要
    monkeypatch.setattr(provider, "get_client", lambda: _FakeClient("err"))
    assert provider.fetch_realtime_price("600685") is None
    snap_err = DATA_SOURCE_BREAKERS["tdx_quotes"].get_snapshot()
    assert snap_err["failure_count"] == 1
    assert "tcp timeout" in snap_err["last_error"]
