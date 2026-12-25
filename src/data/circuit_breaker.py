from __future__ import annotations

import datetime
import logging
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from enum import Enum
from typing import Any, Callable, Dict, List, Optional
from zoneinfo import ZoneInfo

from src.storage.json_storage import atomic_update_json, read_json_safe

logger = logging.getLogger(__name__)

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")
_PERSIST_MIN_INTERVAL_SEC = 15.0
_PERSIST_PATH_OVERRIDE: Optional[str] = None

BREAKER_DISPLAY_LABELS: Dict[str, str] = {
    "akshare_tx": "AkShare-腾讯 (主源)",
    "akshare_em": "AkShare-东财 (备用)",
    "baostock": "BaoStock (对账源)",
    "tdx_quotes": "通达信-行情 (盘中)",
    "tdx_finance": "通达信-财务 (PIT)",
    "em_chip_flow": "东财-筹码资金流",
    "hithink_api": "同花顺-API (容灾/广度/公告)",
}


def _detect_process_role() -> str:
    env_role = str(os.environ.get("AISTOCK_PROCESS_ROLE") or "").strip()
    if env_role:
        return env_role
    argv_joined = " ".join(str(a) for a in (sys.argv or [])).lower()
    if "run_scheduler" in argv_joined or "daemon" in argv_joined:
        return "daemon"
    if "streamlit" in argv_joined or "web_trade_confirm" in argv_joined or "src/web/app.py" in argv_joined or "src\\web\\app.py" in argv_joined:
        return "web"
    return "cli"


def set_breaker_health_path(path: Optional[str]) -> None:
    """显式设置断路器跨进程状态文件路径（供测试隔离或定制部署调用）。"""
    global _PERSIST_PATH_OVERRIDE
    _PERSIST_PATH_OVERRIDE = path


def get_breaker_health_path() -> Optional[str]:
    if _PERSIST_PATH_OVERRIDE is not None:
        return _PERSIST_PATH_OVERRIDE
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return None
    from src.config import get_settings
    return os.path.join(get_settings().STORAGE_DIR, "breaker_health.json")


def _persist_breaker_snapshot(snapshot: Dict[str, Any]) -> None:
    path = get_breaker_health_path()
    if not path:
        return
    name = str(snapshot.get("name") or "")
    if not name:
        return
    try:
        def _merge(doc: Any) -> Dict[str, Any]:
            base = doc if isinstance(doc, dict) else {}
            breakers = base.get("breakers") if isinstance(base.get("breakers"), dict) else {}
            existing = breakers.get(name) if isinstance(breakers.get(name), dict) else {}
            new_ts = float(snapshot.get("updated_at") or 0.0)
            old_ts = float(existing.get("updated_at") or 0.0)
            if new_ts >= old_ts:
                breakers[name] = dict(snapshot)
            base["breakers"] = breakers
            base["file_updated_at"] = time.time()
            return base

        atomic_update_json(path, _merge, default={"breakers": {}})
    except Exception as exc:
        logger.warning(f"持久化数据源断路器状态失败 ({name}): {exc}")


class BreakerState(str, Enum):
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


class DataSourceCircuitBreaker:
    """
    线程安全三态数据源熔断器 (吸收 DSA CircuitBreaker 设计):
    - CLOSED: 正常放行
    - OPEN: 连续失败达到阈值后冷却 cooldown_sec 秒，期间快速拒绝请求
    - HALF_OPEN: 冷却期满放行单次半开探测；支持 record_inconclusive() 防停牌/空标误杀
    """

    def __init__(
        self,
        name: str,
        failure_threshold: int = 3,
        cooldown_sec: int = 300,
        persist: bool = False,
    ):
        self.name = name
        self.failure_threshold = max(1, int(failure_threshold))
        self.cooldown_sec = max(1, int(cooldown_sec))
        self._persist = bool(persist)
        self._lock = threading.Lock()
        self._state = BreakerState.CLOSED
        self._failure_count = 0
        self._opened_at: Optional[float] = None
        self._opened_at_epoch: Optional[float] = None
        self._last_success_at: Optional[float] = None
        self._last_error: str = ""
        self._last_duration_ms: Optional[float] = None
        self._updated_at: Optional[float] = None
        self._last_persisted_at: float = 0.0
        self._half_open_probe_in_flight = False

    def _build_snapshot_locked(self) -> Dict[str, Any]:
        cooldown_remaining = 0
        if self._state == BreakerState.OPEN and self._opened_at is not None:
            cooldown_remaining = max(0, int(self.cooldown_sec - (time.monotonic() - self._opened_at)))
        return {
            "name": self.name,
            "state": self._state.value,
            "failure_count": self._failure_count,
            "cooldown_remaining_sec": cooldown_remaining,
            "cooldown_sec": self.cooldown_sec,
            "opened_at_epoch": self._opened_at_epoch,
            "last_error": self._last_error,
            "last_duration_ms": self._last_duration_ms,
            "last_success_at": self._last_success_at,
            "updated_at": self._updated_at,
            "process": _detect_process_role(),
        }

    def _maybe_prepare_persist_locked(self, force: bool) -> Optional[Dict[str, Any]]:
        if not self._persist:
            return None
        now_mono = time.monotonic()
        if force or (now_mono - self._last_persisted_at) >= _PERSIST_MIN_INTERVAL_SEC:
            self._last_persisted_at = now_mono
            return self._build_snapshot_locked()
        return None

    def can_execute(self) -> bool:
        snap_to_persist: Optional[Dict[str, Any]] = None
        allowed = False
        with self._lock:
            if self._state == BreakerState.CLOSED:
                allowed = True
            elif self._state == BreakerState.OPEN:
                if self._opened_at is not None and (time.monotonic() - self._opened_at) >= self.cooldown_sec:
                    self._state = BreakerState.HALF_OPEN
                    self._half_open_probe_in_flight = True
                    self._updated_at = time.time()
                    snap_to_persist = self._maybe_prepare_persist_locked(force=True)
                    allowed = True
                else:
                    allowed = False
            else:
                # HALF_OPEN: 仅允许单个探测并发通过
                if not self._half_open_probe_in_flight:
                    self._half_open_probe_in_flight = True
                    allowed = True
                else:
                    allowed = False
        if snap_to_persist is not None:
            _persist_breaker_snapshot(snap_to_persist)
        return allowed

    def record_success(self, duration_ms: Optional[float] = None) -> None:
        snap_to_persist: Optional[Dict[str, Any]] = None
        with self._lock:
            prev_state = self._state
            prev_updated = self._updated_at
            now_epoch = time.time()
            self._state = BreakerState.CLOSED
            self._failure_count = 0
            self._opened_at = None
            self._opened_at_epoch = None
            self._last_error = ""
            self._last_success_at = now_epoch
            self._updated_at = now_epoch
            self._half_open_probe_in_flight = False
            if duration_ms is not None:
                self._last_duration_ms = round(float(duration_ms), 2)
            force = (prev_state != BreakerState.CLOSED) or (prev_updated is None)
            snap_to_persist = self._maybe_prepare_persist_locked(force=force)
        if snap_to_persist is not None:
            _persist_breaker_snapshot(snap_to_persist)

    def record_failure(self, error: Any = "", duration_ms: Optional[float] = None) -> None:
        snap_to_persist: Optional[Dict[str, Any]] = None
        with self._lock:
            now_epoch = time.time()
            self._failure_count += 1
            self._last_error = str(error)[:300]
            self._half_open_probe_in_flight = False
            self._updated_at = now_epoch
            if duration_ms is not None:
                self._last_duration_ms = round(float(duration_ms), 2)
            if self._state == BreakerState.HALF_OPEN or self._failure_count >= self.failure_threshold:
                self._state = BreakerState.OPEN
                self._opened_at = time.monotonic()
                self._opened_at_epoch = now_epoch
            snap_to_persist = self._maybe_prepare_persist_locked(force=True)
        if snap_to_persist is not None:
            _persist_breaker_snapshot(snap_to_persist)

    def record_inconclusive(self) -> None:
        """
        停牌/无成交等非数据源本身故障时，不累计失败、不触发熔断。
        """
        snap_to_persist: Optional[Dict[str, Any]] = None
        with self._lock:
            prev_state = self._state
            self._half_open_probe_in_flight = False
            self._updated_at = time.time()
            if self._state == BreakerState.HALF_OPEN:
                self._state = BreakerState.OPEN
                self._opened_at = time.monotonic()
                self._opened_at_epoch = self._updated_at
            snap_to_persist = self._maybe_prepare_persist_locked(force=(prev_state != self._state))
        if snap_to_persist is not None:
            _persist_breaker_snapshot(snap_to_persist)

    def reset(self) -> None:
        snap_to_persist: Optional[Dict[str, Any]] = None
        with self._lock:
            self._state = BreakerState.CLOSED
            self._failure_count = 0
            self._opened_at = None
            self._opened_at_epoch = None
            self._last_error = ""
            self._updated_at = time.time()
            self._half_open_probe_in_flight = False
            snap_to_persist = self._maybe_prepare_persist_locked(force=True)
        if snap_to_persist is not None:
            _persist_breaker_snapshot(snap_to_persist)

    def get_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return self._build_snapshot_locked()


# 全局数据源熔断器注册表
DATA_SOURCE_BREAKERS: Dict[str, DataSourceCircuitBreaker] = {
    "akshare_tx": DataSourceCircuitBreaker("akshare_tx", failure_threshold=3, cooldown_sec=300, persist=True),
    "akshare_em": DataSourceCircuitBreaker("akshare_em", failure_threshold=3, cooldown_sec=300, persist=True),
    "baostock": DataSourceCircuitBreaker("baostock", failure_threshold=3, cooldown_sec=300, persist=True),
    "tdx_quotes": DataSourceCircuitBreaker("tdx_quotes", failure_threshold=3, cooldown_sec=180, persist=True),
    "tdx_finance": DataSourceCircuitBreaker("tdx_finance", failure_threshold=3, cooldown_sec=300, persist=True),
    "em_chip_flow": DataSourceCircuitBreaker("em_chip_flow", failure_threshold=3, cooldown_sec=600, persist=True),
    "hithink_api": DataSourceCircuitBreaker("hithink_api", failure_threshold=3, cooldown_sec=300, persist=True),
}


def _recompute_persisted_cooldown(snap: Dict[str, Any], default_cooldown_sec: int = 300) -> Dict[str, Any]:
    merged = dict(snap)
    if merged.get("state") == BreakerState.OPEN.value:
        opened_epoch = merged.get("opened_at_epoch")
        cooldown_sec = int(merged.get("cooldown_sec") or default_cooldown_sec)
        if opened_epoch is not None:
            try:
                rem = max(0, int(cooldown_sec - (time.time() - float(opened_epoch))))
            except (TypeError, ValueError):
                rem = int(merged.get("cooldown_remaining_sec") or 0)
            merged["cooldown_remaining_sec"] = rem
            if rem == 0:
                merged["state"] = BreakerState.HALF_OPEN.value
    return merged


def get_all_breaker_snapshots(include_persisted: bool = True) -> Dict[str, Dict[str, Any]]:
    snapshots: Dict[str, Dict[str, Any]] = {
        name: br.get_snapshot() for name, br in DATA_SOURCE_BREAKERS.items()
    }
    if not include_persisted:
        return snapshots

    path = get_breaker_health_path()
    if not path or not os.path.exists(path):
        return snapshots

    persisted_doc = read_json_safe(path, {})
    disk_breakers = persisted_doc.get("breakers") if isinstance(persisted_doc, dict) else None
    if not isinstance(disk_breakers, dict):
        return snapshots

    for name, disk_snap in disk_breakers.items():
        if not isinstance(disk_snap, dict):
            continue
        mem_snap = snapshots.get(name)
        disk_ts = disk_snap.get("updated_at")
        mem_ts = mem_snap.get("updated_at") if mem_snap else None
        use_disk = False
        if mem_snap is None:
            use_disk = True
        elif disk_ts is not None and mem_ts is None:
            use_disk = True
        elif disk_ts is not None and mem_ts is not None:
            try:
                use_disk = float(disk_ts) > float(mem_ts)
            except (TypeError, ValueError):
                use_disk = False
        if use_disk:
            default_cd = DATA_SOURCE_BREAKERS[name].cooldown_sec if name in DATA_SOURCE_BREAKERS else 300
            snapshots[name] = _recompute_persisted_cooldown(disk_snap, default_cooldown_sec=default_cd)

    return snapshots


def format_breaker_snapshots_for_display(snapshots: Dict[str, Dict[str, Any]]) -> List[Dict[str, str]]:
    """
    将断路器快照 dict 格式化为适合 Web 表格展示的“一行一数据源、中文表头”列表。
    """
    from src.utils.sanitize import sanitize_diagnostic_text

    ordered_names = [n for n in DATA_SOURCE_BREAKERS.keys() if n in snapshots]
    ordered_names.extend(n for n in snapshots.keys() if n not in ordered_names)

    role_map = {
        "daemon": "后台守护 (daemon)",
        "web": "Web 控制台 (web)",
        "cli": "脚本/CLI (cli)",
    }

    rows: List[Dict[str, str]] = []
    for name in ordered_names:
        snap = snapshots.get(name) or {}
        state = str(snap.get("state") or BreakerState.CLOSED.value)
        fail_cnt = int(snap.get("failure_count") or 0)
        rem_sec = int(snap.get("cooldown_remaining_sec") or 0)
        dur = snap.get("last_duration_ms")
        last_ok = snap.get("last_success_at")
        updated_at = snap.get("updated_at")
        proc_raw = str(snap.get("process") or "")
        err_raw = str(snap.get("last_error") or "").strip()

        if state == BreakerState.OPEN.value:
            state_lbl = "🔴 熔断冷却 (OPEN)"
        elif state == BreakerState.HALF_OPEN.value:
            state_lbl = "🟡 半开探测 (HALF_OPEN)"
        elif last_ok is None and fail_cnt == 0:
            state_lbl = "⚪ 待命中 (CLOSED)"
        else:
            state_lbl = "🟢 正常 (CLOSED)"

        if last_ok is not None:
            try:
                ok_str = datetime.datetime.fromtimestamp(float(last_ok), tz=SHANGHAI_TZ).strftime("%Y-%m-%d %H:%M:%S")
            except (TypeError, ValueError, OSError, OverflowError):
                ok_str = str(last_ok)
        else:
            ok_str = "暂无记录"

        if dur is not None:
            try:
                dur_str = f"{float(dur):.0f} ms"
            except (TypeError, ValueError):
                dur_str = str(dur)
        else:
            dur_str = "-"

        label = BREAKER_DISPLAY_LABELS.get(name, name)
        proc_lbl = role_map.get(proc_raw, proc_raw) if (updated_at is not None and proc_raw) else "-"
        err_str = sanitize_diagnostic_text(err_raw)[:120] if err_raw else "无"

        rows.append({
            "数据源": f"{label} [{name}]",
            "健康状态": state_lbl,
            "连续失败": str(fail_cnt),
            "冷却剩余": f"{rem_sec}s" if rem_sec > 0 else "-",
            "最近耗时": dur_str,
            "最近成功时间": ok_str,
            "上报进程": proc_lbl,
            "最近报错": err_str,
        })
    return rows


_QUARANTINE_SEM = threading.BoundedSemaphore(8)


def run_with_timeout_guard(
    fn: Callable[..., Any],
    *args,
    timeout_sec: float = 20.0,
    breaker: Optional[DataSourceCircuitBreaker] = None,
    **kwargs,
) -> Any:
    """
    带并发槽上限 (BoundedSemaphore) 与单次超时的安全调用保护，防止卡死外部请求无限堆积线程。
    """
    if breaker is not None and not breaker.can_execute():
        raise RuntimeError(f"数据源 {breaker.name} 处于熔断冷却期 (OPEN)")

    acquired = _QUARANTINE_SEM.acquire(timeout=1.0)
    if not acquired:
        raise RuntimeError("数据源并发执行槽位已满，请稍后重试")

    t0 = time.monotonic()
    executor = ThreadPoolExecutor(max_workers=1)
    try:
        future = executor.submit(fn, *args, **kwargs)
        result = future.result(timeout=timeout_sec)
        dur_ms = (time.monotonic() - t0) * 1000.0
        if breaker is not None:
            breaker.record_success(duration_ms=dur_ms)
        return result
    except FuturesTimeoutError as exc:
        dur_ms = (time.monotonic() - t0) * 1000.0
        if breaker is not None:
            breaker.record_failure(f"Timeout>{timeout_sec}s", duration_ms=dur_ms)
        raise TimeoutError(f"数据源请求超时 ({timeout_sec}s)") from exc
    except Exception as exc:
        dur_ms = (time.monotonic() - t0) * 1000.0
        if breaker is not None:
            breaker.record_failure(exc, duration_ms=dur_ms)
        raise
    finally:
        executor.shutdown(wait=False)
        _QUARANTINE_SEM.release()
