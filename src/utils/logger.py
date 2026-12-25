import os
import logging
from pathlib import Path
from src.config import get_settings

def setup_quant_logger(name: str = "quant") -> logging.Logger:
    """
    统一量化系统日志初始化与落盘工具:
    将日志流同时输出至控制台并持久化追加至 storage/logs/quant.log (UTF-8 编码)
    供 Web 控制台 Tab 6 (Log Streamer) 滚动读取展示。
    """
    settings = get_settings()
    log_dir = Path(settings.LOG_DIR)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "quant.log"

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    # 检查是否已挂载该日志文件的 FileHandler，防止重复追加
    file_handler_exists = False
    for handler in logger.handlers:
        if isinstance(handler, logging.FileHandler):
            try:
                if Path(handler.baseFilename).resolve() == log_file.resolve():
                    file_handler_exists = True
                    break
            except Exception:
                pass

    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    logger.propagate = False

    if not file_handler_exists:
        fh = logging.FileHandler(str(log_file), encoding="utf-8")
        fh.setLevel(logging.INFO)
        fh.setFormatter(formatter)
        logger.addHandler(fh)


    # 同时为 root logger 挂载该 FileHandler，使所有第三方与子模块 info 均能流转入 quant.log
    root_logger = logging.getLogger()
    root_file_exists = False
    for handler in root_logger.handlers:
        if isinstance(handler, logging.FileHandler):
            try:
                if Path(handler.baseFilename).resolve() == log_file.resolve():
                    root_file_exists = True
                    break
            except Exception:
                pass
    if not root_file_exists:
        fh_root = logging.FileHandler(str(log_file), encoding="utf-8")
        fh_root.setLevel(logging.INFO)
        fh_root.setFormatter(formatter)
        root_logger.addHandler(fh_root)

    return logger
