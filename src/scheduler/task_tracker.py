import os
import datetime
from typing import Dict, Any, Optional
from src.config import get_settings
from src.storage.json_storage import read_json_safe, atomic_write_json


class TaskExecutionTracker:
    """
    后台守护调度任务执行状态跟踪器 (Tab 6 与飞书通知共享状态源)
    记录 8 阶段任务的最新执行时间、状态、耗时、摘要与异常堆栈。
    持久化于 storage/logs/task_execution_status.json。
    """
    def __init__(self, status_file: Optional[str] = None):
        settings = get_settings()
        self.status_file = status_file or os.path.join(settings.LOG_DIR, "task_execution_status.json")

    def _load_data(self) -> Dict[str, Any]:
        return read_json_safe(self.status_file, {}) or {}

    def _save_data(self, data: Dict[str, Any]) -> None:
        os.makedirs(os.path.dirname(self.status_file), exist_ok=True)
        atomic_write_json(self.status_file, data)

    def record_task_start(self, task_id: str, task_name: str, schedule_desc: str) -> None:
        data = self._load_data()
        item = data.setdefault(task_id, {})
        item["task_id"] = task_id
        item["task_name"] = task_name
        item["schedule_desc"] = schedule_desc
        item["last_run_time"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        item["status"] = "RUNNING"
        item["error_msg"] = None
        self._save_data(data)

    def record_task_success(
        self,
        task_id: str,
        duration_sec: float,
        summary: str,
        detail_log: str = ""
    ) -> None:
        data = self._load_data()
        item = data.setdefault(task_id, {})
        item["status"] = "SUCCESS"
        item["duration_sec"] = round(duration_sec, 2)
        item["summary"] = summary
        item["detail_log"] = detail_log
        item["error_msg"] = None
        item["completed_at"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self._save_data(data)

    def record_task_failure(
        self,
        task_id: str,
        duration_sec: float,
        error_msg: str,
        detail_log: str = ""
    ) -> None:
        data = self._load_data()
        item = data.setdefault(task_id, {})
        item["status"] = "FAILED"
        item["duration_sec"] = round(duration_sec, 2)
        item["summary"] = f"执行失败: {error_msg}"
        item["error_msg"] = error_msg
        item["detail_log"] = detail_log
        item["completed_at"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self._save_data(data)

    def get_all_statuses(self) -> Dict[str, Dict[str, Any]]:
        return self._load_data()

    def get_task_status(self, task_id: str) -> Optional[Dict[str, Any]]:
        return self._load_data().get(task_id)

    def recover_stale_running_tasks(self, reason: str = "进程重启中断，原运行态已自动重置") -> int:
        """守护进程启动自愈：将上次崩溃/重启前滞留在 RUNNING 的僵死任务标记为 FAILED。"""
        data = self._load_data()
        recovered = 0
        now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        for item in data.values():
            if isinstance(item, dict) and item.get("status") == "RUNNING":
                item["status"] = "FAILED"
                item["error_msg"] = reason
                item["summary"] = f"中断恢复: {reason}"
                item["completed_at"] = now_str
                recovered += 1
        if recovered > 0:
            self._save_data(data)
        return recovered


task_tracker = TaskExecutionTracker()
