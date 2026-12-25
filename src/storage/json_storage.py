import copy
import json
import os
import time
import uuid
from contextlib import contextmanager
from typing import Any, Callable, Dict, Generator


@contextmanager
def _file_lock(lock_path: str) -> Generator[None, None, None]:
    """
    跨平台文件互斥锁（Windows msvcrt.locking / Linux fcntl.flock），防止并发写临时文件互相踩踏。
    """
    dir_name = os.path.dirname(lock_path)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)
    lock_file = open(lock_path, "a+", encoding="utf-8")
    try:
        if os.name == "nt":
            import msvcrt
            lock_file.seek(0)
            msvcrt.locking(lock_file.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        yield
    finally:
        try:
            if os.name == "nt":
                import msvcrt
                lock_file.seek(0)
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        lock_file.close()


def atomic_write_json(file_path: str, data: Any) -> None:
    """
    原子写入 JSON：跨平台文件锁 + PID/UUID 独立临时文件 + fsync + os.replace。
    """
    dir_name = os.path.dirname(file_path)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)
    lock_path = f"{file_path}.lock"
    tmp_path = f"{file_path}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp"

    with _file_lock(lock_path):
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
                f.flush()
                os.fsync(f.fileno())
            for attempt in range(5):
                try:
                    os.replace(tmp_path, file_path)
                    break
                except PermissionError:
                    if attempt == 4:
                        raise
                    time.sleep(0.02 * (attempt + 1))
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass


def atomic_update_json(
    file_path: str,
    updater: Callable[[Any], Any],
    default: Any = None,
) -> Any:
    """
    单锁原子读-改-写 JSON：防止跨进程合并更新时互相覆盖，同时避免 Windows msvcrt 嵌套加锁。
    """
    dir_name = os.path.dirname(file_path)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)
    lock_path = f"{file_path}.lock"
    tmp_path = f"{file_path}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp"

    with _file_lock(lock_path):
        try:
            current: Any
            if os.path.exists(file_path):
                try:
                    with open(file_path, "r", encoding="utf-8") as f:
                        current = json.load(f)
                except Exception:
                    current = copy.deepcopy(default) if default is not None else {}
            else:
                current = copy.deepcopy(default) if default is not None else {}

            new_data = updater(current)

            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(new_data, f, ensure_ascii=False, indent=2)
                f.flush()
                os.fsync(f.fileno())
            for attempt in range(5):
                try:
                    os.replace(tmp_path, file_path)
                    break
                except PermissionError:
                    if attempt == 4:
                        raise
                    time.sleep(0.02 * (attempt + 1))
            return new_data
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass


def read_json_safe(file_path: str, default: Any = None) -> Any:
    if not os.path.exists(file_path):
        return default if default is not None else {}
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default if default is not None else {}
