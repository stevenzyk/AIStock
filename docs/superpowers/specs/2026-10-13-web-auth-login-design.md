# AIStock Web 控制台安全登录认证设计规范 (Design Spec)

**文档状态**: Approved by User  
**日期**: 2026-10-13  
**目标版本**: AIStock v6.0  
**适用场景**: 阿里云 ECS 公网部署（纯 HTTP + 端口 8601）安全加固  

---

## 1. 背景与目标 (Background & Goals)

### 1.1 现状与安全挑战
AIStock 当前的 Web 管理控制台（基于 Streamlit 构建，端口 8601）已实现资产看板、系统参数热配置、AI 选股透视、调仓回执确认、数据同步和日志监控等六大功能。然而系统当前处于**完全未授权裸奔状态**。
将系统部署至阿里云 ECS 公网后，若保持纯 HTTP 协议且对外开放 8601 端口，将直接面临以下两类风险：
1. **未授权管理风险**：任何公网访问者均可随意查看实盘持仓账本、一键清空持仓、修改参数、触发 8 线程 CPU 重训（造成拒绝服务 DoS）；
2. **全网自动化扫描与暴力破解**：公网扫描器（如 Shodan、Censys、Masscan）能快速探测到 8601 开放端口并发动字典爆破。

### 1.2 核心目标与约束
- **核心目标**：为 Web 控制台构建原生会话登录认证层与防爆破锁定体系，确保公网部署下无法被恶意攻破；
- **刚性约束**：
  - 保持纯 HTTP 访问，无需配置 HTTPS / SSL 证书；
  - 访问端口维持 8601；
  - 极简单机交付（Karpathy 法则 2），零重量级外部中间件（无需 Nginx）；
  - 开箱即用：系统默认内置管理员账号与密码（Username: `admin`，Password: `ChangeMe@123456`），并以 PBKDF2 安全加盐哈希固化。

---

## 2. 系统架构与组件设计 (Architecture & Components)

### 2.1 整体架构流程

```mermaid
flowchart TD
    Client["客户端浏览器 (HTTP 8601)"] --> Gate["src/web/auth.py :: render_login_gate()"]
    Gate --> CheckAuth{"st.session_state 鉴权令牌有效?"}
    
    CheckAuth -- "是" --> MainApp["放行进入 src/web/app.py 业务逻辑<br>(Tab 1 ~ Tab 6)"]
    MainApp --> LogoutBtn["侧边栏: 当前用户 admin + 【退出登录】按钮"]
    LogoutBtn -- "点击退出" --> ClearSession["销毁会话令牌并重新加载"]
    
    CheckAuth -- "否" --> LockCheck{"当前客户端/账号是否被锁定?"}
    LockCheck -- "是 (锁定中)" --> ShowLock["展示红色倒计时提示:<br>系统已锁定，请在 X 分钟后再试 (拒绝计算)"]
    LockCheck -- "否 (未锁定)" --> ShowForm["渲染安全登录表单 (账号 + 密码)"]
    
    ShowForm --> Submit["提交登录请求"]
    Submit --> Verify["校验 PBKDF2-HMAC-SHA256 加盐哈希"]
    
    Verify -- "密码正确" --> ResetFail["清空失败尝试计数器 -> 写入 session_state 放行"]
    Verify -- "密码错误" --> IncFail["失败计数 +1"]
    IncFail --> CheckMax{"连续失败 >= 5 次?"}
    CheckMax -- "是" --> TriggerLock["触发锁定 15 分钟 (900秒)"]
    CheckMax -- "否" --> ShowWarn["显示警告: 密码错误，还剩 N 次机会"]
```

### 2.2 核心组件划分

1. **安全认证守卫模块 (`src/web/auth.py`)**：
   - `hash_password(password: str, salt: str) -> str`: 基于 `hashlib.pbkdf2_hmac`（`sha256`, 100,000 次迭代）计算单向安全哈希；
   - `verify_password(input_password: str, stored_hash: str, salt: str) -> bool`: 安全常数时间比对（使用 `hmac.compare_digest` 防时序侧信道攻击）；
   - `class BruteForceTracker`: 单例/内存状态机，记录错误尝试次数与锁定到期时间戳；
   - `render_login_gate() -> bool`: Streamlit 顶层门禁函数。如果已认证返回 `True`；否则渲染登录表单并执行 `st.stop()` 阻断页面加载。

2. **密码管理与初始化 CLI (`scripts/set_admin_password.py`)**：
   - 提供命令行交互式修改/重置密码功能；
   - 自动生成 16 字节随机盐并计算 PBKDF2 哈希，原子写入 `.env`，可随时用于应急解锁或修改密码。

3. **系统配置适配 (`src/config.py` & `.env.example`)**：
   - 新增配置字段 `WEB_ADMIN_USERNAME`、`WEB_ADMIN_PASSWORD_HASH`、`WEB_ADMIN_SALT`；
   - 提供开箱即用默认值（对应用户指定账号 `admin` 与密码 `ChangeMe@123456` 的加盐哈希值）。

4. **Streamlit 生产级安全配置 (`.streamlit/config.toml`)**：
   - 禁用 CORS、强制开启 XSRF 防御、关闭客户端详细错误堆栈暴露、关闭外部用量遥测。

---

## 3. 数据与凭证安全模型 (Security & Data Model)

### 3.1 预置凭据与哈希规格
- **默认用户名**: `admin`
- **默认明文密码**: `ChangeMe@123456`（强密码：含大写字母、小写字母、数字及特殊符号 `@`、`#`）
- **加密算法**: `PBKDF2-HMAC-SHA256`
- **迭代轮数**: `100,000`
- **预置加盐 Salt**: `0123456789abcdef0123456789abcdef`
- **预置哈希 Hash**: `cc2c3f955a618f371c6cbf7e5e136c5006e69ab185e0423c7652d2bb41b7a73a`
- **安全保障**: 系统中绝不以明文硬编码形式存储原始密码字符串，而是以 Salt + Hash 形式存储在配置/环境回退层。

### 3.2 防暴力破解状态模型 (`BruteForceTracker`)
- **最大容忍失败次数**: 5 次
- **锁定持续时间**: 15 分钟（900 秒）
- **状态字段**:
  - `failed_count`: int（当前连续失败次数）
  - `locked_until`: float（锁定解除时点的时间戳）
- **重置机制**: 成功输入密码后自动归零；或管理员通过终端 CLI 脚本重置。

---

## 4. 文件改动明细 (Surgical File Change Matrix)

| 操作 | 文件路径 | 变更内容 |
| :--- | :--- | :--- |
| **新建** | `src/web/auth.py` | 认证核心模块：哈希算法、防爆破状态机、登录表单渲染、登出处理 |
| **新建** | `scripts/set_admin_password.py` | 命令行管理员凭据设置/重置工具 |
| **新建** | `.streamlit/config.toml` | 生产级加固：8601端口、禁用 CORS、开启 XSRF 保护、隐藏错误堆栈 |
| **修改** | `src/config.py` | 增加登录凭证环境变量读取及默认预置值 |
| **修改** | `.env.example` | 补充安全凭证配置项示例 |
| **修改** | `src/web/app.py` | 页面顶层接入 `render_login_gate()` 拦截；侧边栏显示登录状态与注销按钮；Tab 2 飞书 Webhook 密码框脱敏 |
| **新建** | `tests/test_web_auth.py` | 单元测试：密码正确性、错误拒绝、连续5次错误锁定断言 |

---

## 5. 错误处理与边缘防御 (Error Handling & Edge Cases)

1. **时序攻击防御**: 哈希比对使用 `hmac.compare_digest`，防止攻击者通过响应时间差异探测哈希长度或前缀；
2. **锁定态防御**: 处于锁定态时直接短路（Short-circuit），不进行任何加密哈希运算，防止攻击者通过海量并发请求耗尽服务器 CPU；
3. **敏感凭据脱敏**: Web 控制台 Tab 2 中原本明文呈现的飞书 Webhook 改用 `type="password"`，防窥屏与截图泄密；
4. **阿里云网络层协同规范**:
   - 阿里云 ECS 安全组入方向：建议将 8601 端口授权范围限定为个人常用 IP 或局域网段，从网络层完全屏蔽公网端口扫描器。

---

## 6. 测试与实测验证方案 (Empirical Verification)

### 6.1 单元测试断言 (`tests/test_web_auth.py`)
- **测试用例 1 (哈希一致性)**: 使用预置 Salt 和默认密码，计算哈希必须与预置 Hash 100% 匹配；
- **测试用例 2 (正确鉴权)**: 输入用户名 `admin` 与密码 `ChangeMe@123456` 返回 `True`；
- **测试用例 3 (错误密码拦截)**: 输入错误密码返回 `False`，失败计数递增；
- **测试用例 4 (防爆破锁定)**: 连续输入 5 次错误密码后，状态进入 `is_locked` 状态；即使第 6 次输入正确密码也必须返回拒绝与锁定提示；
- **测试用例 5 (重置功能)**: 调用 reset 方法后，锁定状态解除，输入正确密码恢复正常。

### 6.2 综合运行测试
- 运行 `pytest tests/test_web_auth.py`，全部测试用例 PASS；
- 启动 `streamlit run src/web/app.py --server.port 8601`，通过本地浏览器验证登录、退出及界面脱敏完整闭环。
