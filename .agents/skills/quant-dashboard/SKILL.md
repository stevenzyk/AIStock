---
name: quant-dashboard
description: >-
  操作、联调、健康检查与部署 AIStock 8601 端口 Streamlit 量化控制台的标准作业程序（SOP）。
  当用户要求启动本地 Web 控制台、排查控制台运行时报错、验证页面健康状态或增量部署/重启云端 aistock-web 服务时使用；
  静态编码约束与避坑规范见 .agents/rules/streamlit.md。
---

# 技能：量化控制台启动、校验与部署 SOP (Quant Dashboard)

> 控制台 6-Tab 页面约束、`atomic_write_json`、`_load_market_panel_pruned` 与 `session_state`/PyArrow 静态规范已由 `.agents/rules/streamlit.md` 自动加载，本技能专注运维与验证闭环。

## 1. 本地启动与端口检查
统一使用本机 Python 3.13（回退 `python`）启动 `0.0.0.0:8601`：
```powershell
$pyCandidate = Join-Path $env:LOCALAPPDATA "Programs\Python\Python313\python.exe"
$py = if (Test-Path $pyCandidate) { $pyCandidate } else { "python" }
& $py scripts/web_trade_confirm.py
```
- 启动前检查语法：
  ```powershell
  & $py -m py_compile src/web/app.py scripts/web_trade_confirm.py
  ```

## 2. 运行态健康核验
1. 轻量健康探针：请求 `http://127.0.0.1:8601/_stcore/health` 确认返回 `ok`。
2. 功能联调重点核对：
   - **Tab 3 (`Check-Ticker`)**：确认走 `_load_market_panel_pruned(..., max_dates=40)` 而非整表读盘；
   - **Tab 4（回执确认）**：确认下单/成交回执经 `atomic_write_json` 落盘且整手 100 股校验生效；
   - **Tab 5（重训护栏）**：确认在 `< 2500 MB` 环境下通过 `check_retrain_ram_guard()` 自动禁用重训按钮。

## 3. 云端增量部署与重启（1.7 GB 低内存主机）
1. 本地先通过 `pytest` 回归与 `py_compile` 检查；
2. 增量同步改动文件至云主机 `/root/AIStock`（严禁同步本地大体积训练产物以外的临时缓存，且严禁在云端跑全量重训或重型测试）；
3. 重启 `aistock-web` 服务并在云端执行本地健康探针：
   `curl -fsS http://127.0.0.1:8601/_stcore/health`
