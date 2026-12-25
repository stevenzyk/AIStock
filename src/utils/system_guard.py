"""系统资源与低内存熔断保护公共模块（共享底层，供 Daemon / Web / CLI / 训练流水线统一调用）。"""

from __future__ import annotations

import os
from typing import Tuple

MIN_RETRAIN_RAM_MB: float = 2500.0


class LowMemoryGuardError(RuntimeError):
    """主机物理内存低于安全阈值时抛出的熔断保护异常。"""


def get_system_total_ram_mb() -> float:
    """读取系统总物理内存（MB），无法读取时返回 0.0。"""
    try:
        if os.path.exists("/proc/meminfo"):
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        parts = line.split()
                        if len(parts) >= 2:
                            return float(parts[1]) / 1024.0
        if os.name == "nt":
            import ctypes

            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return float(stat.ullTotalPhys) / (1024.0 * 1024.0)
    except Exception:
        return 0.0
    return 0.0


def check_low_ram_guard(
    operation_name: str = "全市场 LightGBM 重训",
    min_ram_mb: float = MIN_RETRAIN_RAM_MB,
    force: bool = False,
) -> Tuple[bool, float, str]:
    """
    校验当前主机总物理内存是否满足高内存全量操作的安全门槛。
    Returns:
        (allowed, total_ram_mb, reason_message)
    """
    total_ram_mb = get_system_total_ram_mb()
    if (not force) and total_ram_mb > 0.0 and total_ram_mb < float(min_ram_mb):
        msg = (
            f"低内存熔断拦截：当前主机总物理内存 {total_ram_mb:.0f} MB < {float(min_ram_mb):.0f} MB 安全阈值，"
            f"已禁止执行{operation_name}以防 OOM 死机。"
            "请在本地高内存 PC 完成训练后同步 storage/models/lgb_model.txt，或升级主机内存至 >= 4GB。"
        )
        return False, total_ram_mb, msg
    return True, total_ram_mb, ""


def check_retrain_ram_guard(
    min_ram_mb: float = MIN_RETRAIN_RAM_MB,
    force: bool = False,
) -> Tuple[bool, float, str]:
    """校验当前主机总物理内存是否满足全市场 LightGBM 重训安全门槛。"""
    return check_low_ram_guard(
        operation_name="全市场 LightGBM 重训",
        min_ram_mb=min_ram_mb,
        force=force,
    )
