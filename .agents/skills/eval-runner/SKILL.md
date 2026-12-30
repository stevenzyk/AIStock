---
name: eval-runner
description: >-
  运行 AIStock 量化回归测试、端到端集成校验与外部数据源真机契约冒烟。
  当修改因子、策略、风控、执行账本或公告抓取接口后，需要验证无未来函数、行业互斥、低内存护栏、止损单调性及通过 pytest 全量回归时使用。
---

# 技能：量化策略评估与可验证性闭环 (Eval Runner)

## 执行协议
在任何量化逻辑或风控改动后，使用本机高内存环境运行可重复的真实回归校验，严禁在 1.7 GB 云主机运行重型测试。

### 1. 本机运行测试与静态检查
优先使用工作区虚拟环境 `.venv\Scripts\python.exe`（包含 `lightgbm`/`akshare` 等完整依赖；若无则回退 C 盘 Python 3.13 / `python`）：
```powershell
$py = if (Test-Path ".venv\Scripts\python.exe") { ".venv\Scripts\python.exe" } elseif (Test-Path "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe") { "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe" } else { "python" }
& $py -m py_compile src/ scripts/
& $py -m pytest tests/ -q --basetemp="$env:TEMP\aistock_pytest"
```
端到端集成校验：
```powershell
& $py scripts/run_e2e_test.py
```
外部数据源真机契约冒烟（改动 `src/risk/intelligence_client.py` 或任何行情/公告抓取接口时必跑，严禁仅靠 Mock 放行）：
```powershell
& $py -c "from src.risk.intelligence_client import fetch_cninfo_announcements; anns = fetch_cninfo_announcements(['600685', '002241']); assert anns and all(a['code'] in ('600685','002241') and 'stockCode='+a['code'] in a['url'] for a in anns); print('CNINFO_CONTRACT_OK', len(anns))"
```
行情面板按年份物理完整性与防撞码巡检（改动行情采集/面板脚本或重训前必跑）：
```powershell
& $py -c "import pyarrow.parquet as pq, pandas as pd; pf=pq.ParquetFile('data/kline_panel.parquet'); yt={}; yc={}; yb={}; yf={}; [None for b in pf.iter_batches(batch_size=300000, columns=['code','date','open','high','low','close','volume','amount']) for c in [b.to_pandas().assign(code=lambda d: d['code'].astype(str).str.split('.').str[0].str.zfill(6), yr=lambda d: pd.to_datetime(d['date'], errors='coerce').dt.year)] for _ in [( [yt.__setitem__(int(y), yt.get(int(y),0)+int(n)) for y,n in c['yr'].value_counts().items() if pd.notna(y)], [yc.__setitem__(int(y), yc.get(int(y),0)+int(n)) for y,n in c.loc[c['code'].str.startswith('000') & ((pd.to_numeric(c['close'],errors='coerce')>800)|((pd.to_numeric(c['close'],errors='coerce')>100)&(pd.to_numeric(c['amount'],errors='coerce')>3e10))), 'yr'].value_counts().items() if pd.notna(y)], [yb.__setitem__(int(y), yb.get(int(y),0)+int(n)) for y,n in c.loc[(pd.to_numeric(c['low'],errors='coerce')<=0)|(pd.to_numeric(c['open'],errors='coerce')<=0)|(pd.to_numeric(c['low'],errors='coerce')>pd.to_numeric(c['close'],errors='coerce')+1e-4)|(pd.to_numeric(c['high'],errors='coerce')+1e-4<pd.to_numeric(c['close'],errors='coerce')), 'yr'].value_counts().items() if pd.notna(y)], [yf.__setitem__(int(y), yf.get(int(y),0)+int(n)) for y,n in c.loc[(pd.to_numeric(c['volume'],errors='coerce').fillna(0)>0)&(pd.to_numeric(c['open'],errors='coerce')==pd.to_numeric(c['close'],errors='coerce'))&(pd.to_numeric(c['high'],errors='coerce')==pd.to_numeric(c['close'],errors='coerce')), 'yr'].value_counts().items() if pd.notna(y)] )]]; [print(f'{y} | total={yt[y]:,} | coll={yc.get(y,0)} | bad_ohlc={yb.get(y,0)} | flat_ohc={yf.get(y,0)} ({yf.get(y,0)/yt[y]:.2%})') for y in sorted(yt)]; assert sum(yb.values())==0 and sum(yc.values())<=20, 'KLINE_CORRUPT'; print('KLINE_INTEGRITY_OK')"
```
实时行情源真实 OHLC 契约冒烟（改动 `src/data/akshare_provider.py` 时必跑）：
```powershell
& $py -c "import datetime; from src.data.akshare_provider import fetch_akshare_daily; df=fetch_akshare_daily(datetime.date.today().strftime('%Y-%m-%d')); act=df[df['volume']>0]; flat=(act['open']==act['close']).mean(); assert len(df)>3000 and (df['low']>0).all() and flat<0.3, f'BAD_LIVE_OHLC len={len(df)} flat={flat:.2%}'; print('LIVE_OHLC_OK', len(df), f'flat={flat:.2%}')"
```

### 2. 核心断言核查清单
1. **时序因果与双源数据**：所有衍生特征严格 `.shift(1)`、PIT 财务按 `effective_date` 截断；AkShare / BaoStock 收盘价容差 `<= 0.2%`。
2. **小资金与行业互斥**：优先 2 只跨申万一级行业标的，单笔预期金额 `< 15,000` 元告警，股价 `<= 30.0` 元且整手向下取整。
3. **风控与调仓状态**：
   - T+1 两路分流止损（历史底仓盘中清仓 vs 当日新仓次日 `09:15` 竞价强平）；
   - 三大指数 `MarketLight` 熔断（冻结买入 + 共振破位强平 / 强势股收紧至 `-4%`）；
   - 动态缓冲带（Top-8 维持 / 跌出 Top-15 换仓）与周一 `09:26` 开盘跳空拦截。
4. **低内存保护**：验证 `< 2500 MB` 主机上 `train_pipeline()` 被 `LowMemoryGuardError` 拦截，且 `kline_panel.parquet` 查询采用 PyArrow 流式分块。
5. **止损单调性、10 重门禁与测试隔离**：验证红灯 `-4%` 收紧绝不拉低已锁定的 A2 保本止损、`cashflow_to_assets >= -4%` 门禁在批量/截面/Web Check-Ticker 三入口一致，以及单测覆写 `Settings` 单例属性时统一使用 `monkeypatch.setattr`（禁止直接赋值导致跨用例污染）。

### 3. 诊断与修复
若存在失败用例或编码/路径异常，先执行全仓调用点审计定位根因并修复，重跑全量回归通过后方可执行增量部署。
