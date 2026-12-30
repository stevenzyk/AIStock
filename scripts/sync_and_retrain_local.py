"""
本机高内存 PC 一键闭环工具：
1. 从云端低内存主机拉取最新行情与通达信财务数据 (kline_panel.parquet / finance_parquet / industry_sw.parquet)
2. 校验本机物理内存 (>= 2500 MB) 后运行 8 线程 LightGBM Huber Walk-Forward 重训
3. 校验产物完整性与样本外 RankIC 质检门禁
4. 原子回传新模型 storage/models/lgb_model.txt 至云端（自动保留远端备份）
"""

from __future__ import annotations

import argparse
import base64
import datetime
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.train_model import train_pipeline
from src.config import get_settings
from src.utils.logger import setup_quant_logger
from src.utils.system_guard import LowMemoryGuardError, check_retrain_ram_guard

logger = setup_quant_logger("quant")

DEFAULT_ACCOUNT_FILE = PROJECT_ROOT / "docs" / "cloudEnvironment" / "account.txt"
DEFAULT_REMOTE_ROOT = "/root/AIStock"
SYNC_DATA_REL_PATHS = (
    "data/kline_panel.parquet",
    "data/industry_sw.parquet",
    "data/finance_parquet/finance_panel.parquet",
    "data/finance_parquet/finance_indicators.parquet",
)


def parse_cloud_account(account_file: Optional[Path] = None) -> Dict[str, Any]:
    """从 account.txt 或环境变量解析云主机 SSH 连接信息（绝不硬编码密钥）。"""
    env_host = os.getenv("AISTOCK_CLOUD_HOST", "").strip()
    env_port = os.getenv("AISTOCK_CLOUD_PORT", "").strip()
    env_user = os.getenv("AISTOCK_CLOUD_USER", "").strip()
    env_pwd = os.getenv("AISTOCK_CLOUD_PASSWORD", "").strip()

    info: Dict[str, Any] = {
        "host": env_host,
        "port": int(env_port) if env_port else 22,
        "user": env_user or "root",
        "password": env_pwd,
    }
    target = account_file or DEFAULT_ACCOUNT_FILE
    if target.exists():
        text = target.read_text(encoding="utf-8")
        patterns = {
            "host": r"(?:ip|host)\s*[：:]\s*(\S+)",
            "port": r"port\s*[：:]\s*(\d+)",
            "user": r"(?:username|user)\s*[：:]\s*(\S+)",
            "password": r"(?:password|密码)\s*[：:]\s*(\S+)",
        }
        for key, pat in patterns.items():
            if key == "port" and not env_port:
                m = re.search(pat, text, re.IGNORECASE)
                if m:
                    info["port"] = int(m.group(1))
            elif not info.get(key):
                m = re.search(pat, text, re.IGNORECASE)
                if m:
                    info[key] = m.group(1).strip()

    if not info["host"] or not info["password"]:
        raise RuntimeError(f"缺少云主机连接信息，请检查 {target} 或设置 AISTOCK_CLOUD_HOST / AISTOCK_CLOUD_PASSWORD。")
    return info


def _run_ssh_command(
    conn_info: Dict[str, Any],
    remote_cmd: str,
    stdin_text: Optional[str] = None,
) -> subprocess.CompletedProcess:
    """使用系统 ssh 与临时 SSH_ASKPASS 脚本安全执行远端命令（完成后立即清理临时文件）。"""
    fd, askpass_path = tempfile.mkstemp(prefix="aistock_askpass_", suffix=".bat" if os.name == "nt" else ".sh")
    os.close(fd)
    askpass_file = Path(askpass_path)
    try:
        if os.name == "nt":
            askpass_file.write_text(f"@echo off\r\necho {conn_info['password']}\r\n", encoding="ascii")
        else:
            askpass_file.write_text(f"#!/bin/sh\nprintf '%s\\n' '{conn_info['password']}'\n", encoding="utf-8")
            os.chmod(askpass_file, 0o700)

        env = os.environ.copy()
        env["SSH_ASKPASS"] = str(askpass_file)
        env["SSH_ASKPASS_REQUIRE"] = "force"
        env["DISPLAY"] = "none"

        cmd = [
            "ssh",
            "-p", str(conn_info["port"]),
            "-o", "StrictHostKeyChecking=no",
            "-o", "BatchMode=no",
            f"{conn_info['user']}@{conn_info['host']}",
            remote_cmd,
        ]
        return subprocess.run(
            cmd,
            input=stdin_text,
            text=True,
            encoding="utf-8",
            capture_output=True,
            env=env,
            check=False,
        )
    finally:
        if askpass_file.exists():
            askpass_file.unlink()


def _merge_kline_panel_safely(existing_path: Path, incoming_path: Path) -> None:
    """安全合并云端增量/裁剪 kline_panel.parquet 与本地多年历史面板，按 (code, date) 去重并优先保留云端最新行。"""
    import pandas as pd

    df_old = pd.read_parquet(existing_path)
    df_new = pd.read_parquet(incoming_path)
    if df_old.empty:
        os.replace(incoming_path, existing_path)
        return
    if df_new.empty:
        incoming_path.unlink(missing_ok=True)
        return

    for df_x in (df_old, df_new):
        if "code" in df_x.columns:
            df_x["code"] = df_x["code"].astype(str).str.split(".").str[0].str.zfill(6)
        if "date" in df_x.columns:
            df_x["date"] = pd.to_datetime(df_x["date"], errors="coerce").dt.strftime("%Y-%m-%d")

    all_cols = list(dict.fromkeys(list(df_old.columns) + list(df_new.columns)))
    df_old = df_old.reindex(columns=all_cols)
    df_new = df_new.reindex(columns=all_cols)

    df_old["_src"] = 0
    df_new["_src"] = 1
    merged = pd.concat([df_old, df_new], ignore_index=True)
    if {"code", "date"}.issubset(merged.columns):
        merged = (
            merged.sort_values(["code", "date", "_src"])
            .drop_duplicates(subset=["code", "date"], keep="last")
            .sort_values(["code", "date"])
            .reset_index(drop=True)
        )
    merged = merged.drop(columns=["_src"], errors="ignore")

    out_tmp = existing_path.with_suffix(existing_path.suffix + ".merge_tmp")
    merged.to_parquet(out_tmp, compression="snappy", index=False)
    os.replace(out_tmp, existing_path)
    incoming_path.unlink(missing_ok=True)
    logger.info(
        f"已安全合并 kline_panel.parquet: 原 {len(df_old):,} 行 + 云端 {len(df_new):,} 行 -> 合并后 {len(merged):,} 行"
    )


def _count_panel_unique_dates(panel_path: Path) -> int:
    """流式统计 Parquet 面板唯一交易日数，避免全量读盘。"""
    import pandas as pd
    import pyarrow.parquet as pq

    if not panel_path.exists():
        return 0
    pf = pq.ParquetFile(panel_path)
    if "date" not in set(pf.schema_arrow.names):
        return 0
    dates = set()
    for batch in pf.iter_batches(batch_size=200_000, columns=["date"]):
        s = pd.to_datetime(batch.to_pandas()["date"], errors="coerce").dropna().dt.strftime("%Y-%m-%d")
        dates.update(s.unique().tolist())
    return len(dates)


def pull_training_data_from_cloud(
    conn_info: Dict[str, Any],
    local_root: Optional[Path] = None,
    remote_root: str = DEFAULT_REMOTE_ROOT,
) -> List[Path]:
    """从云端打包下载最新行情面板与财务宽表到本地对应目录，返回成功更新的本地文件路径列表。"""
    target_root = local_root or PROJECT_ROOT
    remote_script = f"""
import base64, io, pathlib, sys, zipfile
root = pathlib.Path({remote_root!r})
rels = {list(SYNC_DATA_REL_PATHS)!r}
buf = io.BytesIO()
picked = []
with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for r in rels:
        p = root / r
        if p.exists():
            zf.write(p, arcname=r)
            picked.append(r)
if not picked:
    sys.stderr.write("NO_REMOTE_DATA_FILES\\n")
    sys.exit(2)
sys.stdout.write(base64.b64encode(buf.getvalue()).decode("ascii"))
"""
    res = _run_ssh_command(conn_info, f"{remote_root}/.venv/bin/python -", stdin_text=remote_script)
    if res.returncode != 0:
        raise RuntimeError(f"从云端拉取训练数据失败 (rc={res.returncode}): {res.stderr.strip()}")

    b64_payload = "".join(res.stdout.split())
    if not b64_payload:
        raise RuntimeError("云端返回空数据包，拉取失败。")

    raw_zip = base64.b64decode(b64_payload)
    fd, tmp_zip_path = tempfile.mkstemp(prefix="aistock_pull_", suffix=".zip")
    os.close(fd)
    tmp_zip = Path(tmp_zip_path)
    updated_files: List[Path] = []
    try:
        tmp_zip.write_bytes(raw_zip)
        with zipfile.ZipFile(tmp_zip, "r") as zf:
            for member in zf.namelist():
                norm_rel = member.replace("\\", "/")
                if norm_rel not in SYNC_DATA_REL_PATHS:
                    continue
                dest = target_root / norm_rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp_dest = dest.with_suffix(dest.suffix + ".pull_tmp")
                with zf.open(member) as src, open(tmp_dest, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                if norm_rel == "data/kline_panel.parquet" and dest.exists():
                    try:
                        _merge_kline_panel_safely(dest, tmp_dest)
                    except Exception as m_exc:
                        tmp_dest.unlink(missing_ok=True)
                        raise RuntimeError(f"合并本地历史 kline_panel.parquet 失败，已终止以免截断 5 年面板: {m_exc}") from m_exc
                else:
                    os.replace(tmp_dest, dest)
                updated_files.append(dest)
    finally:
        if tmp_zip.exists():
            tmp_zip.unlink()

    if not updated_files:
        raise RuntimeError("数据包中未包含有效训练文件。")
    return updated_files


def validate_trained_model(
    model: Any,
    model_path: Path,
    min_rank_ic: float = 0.0,
    min_trees: int = 1,
) -> Tuple[bool, str]:
    """质检门禁：校验新训练模型文件存在且非空、树规模及样本外 RankIC 达标。"""
    if not model_path.exists() or model_path.stat().st_size <= 0:
        return False, f"模型文件不存在或为空: {model_path}"
    summary = getattr(model, "summary", {}) or {}
    num_trees = int(summary.get("num_trees") or 0)
    oos_rank_ic = float(summary.get("oos_rank_ic") or 0.0)
    if num_trees < int(min_trees):
        return False, f"模型决策树数不足: {num_trees} < {min_trees}"
    if oos_rank_ic < float(min_rank_ic):
        return False, f"样本外 RankIC 未达标: {oos_rank_ic:.4f} < {min_rank_ic:.4f}"
    return True, f"trees={num_trees}, oos_rank_ic={oos_rank_ic:.4f}, size_kb={model_path.stat().st_size / 1024:.1f}"


def push_model_to_cloud(
    conn_info: Dict[str, Any],
    model_path: Path,
    remote_root: str = DEFAULT_REMOTE_ROOT,
    backup_remote: bool = True,
) -> str:
    """将本地质检通过的 lgb_model.txt 原子覆盖上传至云端（默认保留远端时间戳备份）。"""
    if not model_path.exists() or model_path.stat().st_size <= 0:
        raise FileNotFoundError(f"待上传模型不存在或为空: {model_path}")

    b64_model = base64.b64encode(model_path.read_bytes()).decode("ascii")
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    remote_script = f"""
import base64, os, pathlib, shutil, sys
raw = base64.b64decode("".join(sys.stdin.read().split()))
target = pathlib.Path({remote_root!r}) / "storage" / "models" / "lgb_model.txt"
target.parent.mkdir(parents=True, exist_ok=True)
if {bool(backup_remote)!r} and target.exists():
    bak = target.with_name(f"lgb_model.txt.bak.{ts}")
    shutil.copy2(target, bak)
tmp = target.with_name("lgb_model.txt.upload_tmp")
tmp.write_bytes(raw)
os.replace(tmp, target)
print(f"PUSHED_OK: {{target}} ({{target.stat().st_size}} bytes)")
""".strip()
    script_b64 = base64.b64encode(remote_script.encode("utf-8")).decode("ascii")
    cmd_remote = (
        f"{remote_root}/.venv/bin/python -c "
        "'import base64,sys;exec(base64.b64decode(sys.argv[1]))' "
        f"{script_b64}"
    )
    res = _run_ssh_command(conn_info, cmd_remote, stdin_text=b64_model)
    if res.returncode != 0 or "PUSHED_OK:" not in res.stdout:
        raise RuntimeError(f"模型回传云端失败 (rc={res.returncode}): {res.stderr.strip() or res.stdout.strip()}")
    out_msg = res.stdout.strip()

    meta_path = model_path.with_name("lgb_model_meta.json")
    if meta_path.exists() and meta_path.stat().st_size > 0:
        b64_meta = base64.b64encode(meta_path.read_bytes()).decode("ascii")
        meta_script = f"""
import base64, os, pathlib, sys
raw = base64.b64decode("".join(sys.stdin.read().split()))
target = pathlib.Path({remote_root!r}) / "storage" / "models" / "lgb_model_meta.json"
target.parent.mkdir(parents=True, exist_ok=True)
tmp = target.with_name("lgb_model_meta.json.upload_tmp")
tmp.write_bytes(raw)
os.replace(tmp, target)
print(f"META_PUSHED_OK: {{target}} ({{target.stat().st_size}} bytes)")
""".strip()
        meta_script_b64 = base64.b64encode(meta_script.encode("utf-8")).decode("ascii")
        cmd_meta = (
            f"{remote_root}/.venv/bin/python -c "
            "'import base64,sys;exec(base64.b64decode(sys.argv[1]))' "
            f"{meta_script_b64}"
        )
        m_res = _run_ssh_command(conn_info, cmd_meta, stdin_text=b64_meta)
        if m_res.returncode != 0 or "META_PUSHED_OK:" not in m_res.stdout:
            raise RuntimeError(f"模型元数据回传云端失败 (rc={m_res.returncode}): {m_res.stderr.strip() or m_res.stdout.strip()}")
        out_msg = f"{out_msg} | {m_res.stdout.strip()}"
    return out_msg


def run_sync_and_retrain(
    *,
    skip_pull: bool = False,
    dry_run: bool = False,
    min_rank_ic: float = 0.0,
    min_trees: int = 1,
    backup_remote: bool = True,
    account_file: Optional[Path] = None,
    allow_short_panel: bool = False,
) -> Dict[str, Any]:
    """执行本机拉数、重训、质检与可选回传完整流程。"""
    ram_ok, ram_mb, ram_msg = check_retrain_ram_guard()
    if not ram_ok:
        raise LowMemoryGuardError(ram_msg)

    settings = get_settings()
    model_path = Path(settings.MODELS_DIR) / "lgb_model.txt"
    conn_info: Optional[Dict[str, Any]] = None
    if (not skip_pull) or (not dry_run):
        conn_info = parse_cloud_account(account_file)

    pulled: List[Path] = []
    if not skip_pull and conn_info is not None:
        logger.info("📥 正在从云端拉取最新全市场日线与财务宽表...")
        pulled = pull_training_data_from_cloud(conn_info, local_root=PROJECT_ROOT)
        logger.info(f"✅ 已同步 {len(pulled)} 份最新数据文件到本地: {[p.name for p in pulled]}")

    panel_path = PROJECT_ROOT / "data" / "kline_panel.parquet"
    if not allow_short_panel and panel_path.exists():
        n_dates = _count_panel_unique_dates(panel_path)
        if n_dates < 250:
            raise RuntimeError(
                f"历史面板覆盖不足安全门禁：data/kline_panel.parquet 仅包含 {n_dates} 个交易日 (< 250 日/1年)。"
                "已阻断重训与云端覆盖，防止退化模型覆写多年底座！请先重建多年历史面板或显式传入 --allow-short-panel。"
            )

    logger.info(f"🚀 开始本机 LightGBM Walk-Forward 重训 (可用内存检测: {ram_mb:.0f} MB)...")
    model = train_pipeline(output_path=str(model_path))

    passed, msg = validate_trained_model(
        model,
        model_path=model_path,
        min_rank_ic=min_rank_ic,
        min_trees=min_trees,
    )
    if not passed:
        raise RuntimeError(f"❌ 模型质检门禁未通过，已阻断上传云端: {msg}")
    logger.info(f"🔬 模型质检通过: {msg}")

    push_result = "DRY_RUN_SKIPPED"
    if not dry_run and conn_info is not None:
        logger.info("📤 正在将新模型回传覆盖至云端...")
        push_result = push_model_to_cloud(conn_info, model_path=model_path, backup_remote=backup_remote)
        logger.info(f"🎉 {push_result}")

    return {
        "pulled_files": [str(p) for p in pulled],
        "model_path": str(model_path),
        "quality_msg": msg,
        "push_result": push_result,
        "summary": getattr(model, "summary", {}),
    }


def main():
    parser = argparse.ArgumentParser(description="Local PC sync, retrain, quality check, and push lgb_model.txt to cloud")
    parser.add_argument("--skip-pull", action="store_true", help="Skip downloading data from cloud and train on local files")
    parser.add_argument("--dry-run", action="store_true", help="Train and validate locally without uploading lgb_model.txt")
    parser.add_argument("--min-rank-ic", type=float, default=0.0, help="Minimum OOS RankIC gate before cloud upload")
    parser.add_argument("--min-trees", type=int, default=1, help="Minimum tree count gate before cloud upload")
    parser.add_argument("--no-backup-remote", action="store_true", help="Do not create timestamped remote .bak backup")
    parser.add_argument("--allow-short-panel", action="store_true", help="Allow training on <250 trading days panel")
    args = parser.parse_args()

    result = run_sync_and_retrain(
        skip_pull=args.skip_pull,
        dry_run=args.dry_run,
        min_rank_ic=args.min_rank_ic,
        min_trees=args.min_trees,
        backup_remote=not args.no_backup_remote,
        allow_short_panel=args.allow_short_panel,
    )
    print(f"DONE | {result['quality_msg']} | {result['push_result']}")


if __name__ == "__main__":
    main()
