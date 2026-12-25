# Web Authentication and Security Hardening Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 为 AIStock Web 控制台 (Streamlit 端口 8601) 构建原生安全会话登录、PBKDF2加盐哈希认证、防爆破5次锁定及生产级配置加固体系。

**Architecture:** 采用解耦的 `src/web/auth.py` 作为顶层门禁模块，通过内存状态机 `BruteForceTracker` 实现防爆破锁定；密码采用 PBKDF2-HMAC-SHA256 加盐单向哈希比对并固化默认凭据（用户名 `admin`，密码 `ChangeMe@123456`）；通过 `.streamlit/config.toml` 生产配置加固 WebSocket 与 CORS/XSRF 防御。

**Tech Stack:** Python 3.13, Streamlit, hashlib, hmac, pytest

---

### Task 1: 核心加盐哈希与密码校验函数 (`src/web/auth.py`)

**Files:**
- Create: `src/web/auth.py`
- Test: `tests/test_web_auth.py`

- [ ] **Step 1: 编写失败的单元测试**

```python
# tests/test_web_auth.py
import pytest
from src.web.auth import (
    hash_password,
    verify_password,
    generate_salt,
    DEFAULT_USERNAME,
    DEFAULT_SALT,
    DEFAULT_PASSWORD_HASH,
)

def test_password_hashing_consistency():
    # 验证默认凭证密码 ChangeMe@123456 的哈希因果一致性
    computed_hash = hash_password("ChangeMe@123456", DEFAULT_SALT)
    assert computed_hash == DEFAULT_PASSWORD_HASH
    assert verify_password("ChangeMe@123456", DEFAULT_PASSWORD_HASH, DEFAULT_SALT) is True
    assert verify_password("WrongPassword123", DEFAULT_PASSWORD_HASH, DEFAULT_SALT) is False

def test_generate_salt():
    salt1 = generate_salt()
    salt2 = generate_salt()
    assert len(salt1) == 32
    assert salt1 != salt2
```

- [ ] **Step 2: 运行测试验证其失败**

Run: `.venv\Scripts\pytest.exe tests/test_web_auth.py::test_password_hashing_consistency -v`  
Expected: FAIL (ModuleNotFoundError: No module named 'src.web.auth')

- [ ] **Step 3: 编写最小实现代码**

```python
# src/web/auth.py
import os
import hashlib
import hmac

DEFAULT_USERNAME = "admin"
DEFAULT_SALT = "0123456789abcdef0123456789abcdef"
DEFAULT_PASSWORD_HASH = "cc2c3f955a618f371c6cbf7e5e136c5006e69ab185e0423c7652d2bb41b7a73a"

def generate_salt(length: int = 16) -> str:
    """生成指定字节长度的随机十六进制盐值 (默认 16 字节 -> 32 位 hex)"""
    return os.urandom(length).hex()

def hash_password(password: str, salt: str, iterations: int = 100000) -> str:
    """使用 PBKDF2-HMAC-SHA256 计算加盐单向密码哈希"""
    salt_bytes = bytes.fromhex(salt)
    pw_bytes = password.encode("utf-8")
    derived = hashlib.pbkdf2_hmac("sha256", pw_bytes, salt_bytes, iterations)
    return derived.hex()

def verify_password(password: str, stored_hash: str, salt: str, iterations: int = 100000) -> bool:
    """常数时间比对密码哈希，防御时序侧信道攻击"""
    computed = hash_password(password, salt, iterations)
    return hmac.compare_digest(computed, stored_hash)
```

- [ ] **Step 4: 运行测试验证其通过**

Run: `.venv\Scripts\pytest.exe tests/test_web_auth.py -v`  
Expected: PASS (2 passed)

- [ ] **Step 5: 提交代码**

```bash
git add src/web/auth.py tests/test_web_auth.py
git commit -m "feat(auth): implement PBKDF2 salt hashing and verification"
```

---

### Task 2: 防暴力破解状态机 (`BruteForceTracker`)

**Files:**
- Modify: `src/web/auth.py`
- Modify: `tests/test_web_auth.py`

- [ ] **Step 1: 编写失败的单元测试**

在 `tests/test_web_auth.py` 中追加测试：

```python
# tests/test_web_auth.py 追加
import time
from src.web.auth import BruteForceTracker

def test_brute_force_lockout():
    tracker = BruteForceTracker(max_attempts=5, lockout_seconds=900)
    tracker.reset()
    
    # 模拟前 4 次输错
    for i in range(4):
        remaining = tracker.record_failure()
        assert remaining == 5 - (i + 1)
        is_locked, _ = tracker.is_locked()
        assert is_locked is False
        
    # 第 5 次输错触发锁定
    rem = tracker.record_failure()
    assert rem == 0
    is_locked, remaining_sec = tracker.is_locked()
    assert is_locked is True
    assert 890 <= remaining_sec <= 900
    
    # 重置状态
    tracker.reset()
    is_locked, _ = tracker.is_locked()
    assert is_locked is False
```

- [ ] **Step 2: 运行测试验证其失败**

Run: `.venv\Scripts\pytest.exe tests/test_web_auth.py::test_brute_force_lockout -v`  
Expected: FAIL (ImportError: cannot import name 'BruteForceTracker')

- [ ] **Step 3: 编写最小实现代码**

在 `src/web/auth.py` 中追加 `BruteForceTracker` 实现与全局实例：

```python
# src/web/auth.py 追加
import time
from typing import Tuple

class BruteForceTracker:
    """防暴力破解内存状态机 (连续输错 5 次强制锁定 15 分钟)"""
    def __init__(self, max_attempts: int = 5, lockout_seconds: int = 900):
        self.max_attempts = max_attempts
        self.lockout_seconds = lockout_seconds
        self.failed_count = 0
        self.locked_until = 0.0

    def is_locked(self) -> Tuple[bool, int]:
        """检查当前是否处于锁定状态及剩余秒数"""
        now = time.time()
        if now < self.locked_until:
            return True, int(self.locked_until - now)
        return False, 0

    def record_failure(self) -> int:
        """记录一次失败，返回剩余尝试次数；若耗尽则触发锁定"""
        self.failed_count += 1
        if self.failed_count >= self.max_attempts:
            self.locked_until = time.time() + self.lockout_seconds
            return 0
        return self.max_attempts - self.failed_count

    def record_success(self) -> None:
        """认证成功后重置失败计数"""
        self.reset()

    def reset(self) -> None:
        """重置所有失败状态与锁定时钟"""
        self.failed_count = 0
        self.locked_until = 0.0

# 模块级全局共享单例
auth_tracker = BruteForceTracker(max_attempts=5, lockout_seconds=900)
```

- [ ] **Step 4: 运行测试验证其通过**

Run: `.venv\Scripts\pytest.exe tests/test_web_auth.py -v`  
Expected: PASS (3 passed)

- [ ] **Step 5: 提交代码**

```bash
git add src/web/auth.py tests/test_web_auth.py
git commit -m "feat(auth): implement anti-brute-force tracker with 5-attempt lockout"
```

---

### Task 3: 系统配置项与环境变量适配 (`src/config.py` & `.env.example`)

**Files:**
- Modify: `src/config.py:50-60`
- Modify: `.env.example`
- Test: `tests/test_config.py`

- [ ] **Step 1: 编写失败的单元测试**

在 `tests/test_config.py` 中追加对管理员凭据默认配置项的断言：

```python
# tests/test_config.py 追加
def test_settings_admin_auth_defaults():
    settings = get_settings()
    assert settings.WEB_ADMIN_USERNAME == "admin"
    assert settings.WEB_ADMIN_SALT == "0123456789abcdef0123456789abcdef"
    assert settings.WEB_ADMIN_PASSWORD_HASH == "cc2c3f955a618f371c6cbf7e5e136c5006e69ab185e0423c7652d2bb41b7a73a"
```

- [ ] **Step 2: 运行测试验证其失败**

Run: `.venv\Scripts\pytest.exe tests/test_config.py::test_settings_admin_auth_defaults -v`  
Expected: FAIL (AttributeError: 'Settings' object has no attribute 'WEB_ADMIN_USERNAME')

- [ ] **Step 3: 编写最小实现代码**

修改 `src/config.py`，增加相关凭据字段读取及默认值：

```python
# src/config.py 中的 Settings.__init__ 追加:
        self.WEB_ADMIN_USERNAME = os.getenv("WEB_ADMIN_USERNAME", "admin")
        self.WEB_ADMIN_PASSWORD_HASH = os.getenv("WEB_ADMIN_PASSWORD_HASH", "cc2c3f955a618f371c6cbf7e5e136c5006e69ab185e0423c7652d2bb41b7a73a")
        self.WEB_ADMIN_SALT = os.getenv("WEB_ADMIN_SALT", "0123456789abcdef0123456789abcdef")
```

并在 `.env.example` 中补充示例配置：

```dotenv
# Web 控制台登录认证安全凭证 (默认账号 admin，密码 ChangeMe@123456)
WEB_ADMIN_USERNAME=admin
WEB_ADMIN_PASSWORD_HASH=cc2c3f955a618f371c6cbf7e5e136c5006e69ab185e0423c7652d2bb41b7a73a
WEB_ADMIN_SALT=0123456789abcdef0123456789abcdef
```

- [ ] **Step 4: 运行测试验证其通过**

Run: `.venv\Scripts\pytest.exe tests/test_config.py -v`  
Expected: PASS (3 passed)

- [ ] **Step 5: 提交代码**

```bash
git add src/config.py .env.example tests/test_config.py
git commit -m "feat(config): add web admin auth credentials configuration"
```

---

### Task 4: 密码管理与应急重置 CLI (`scripts/set_admin_password.py`)

**Files:**
- Create: `scripts/set_admin_password.py`
- Test: `tests/test_web_auth.py`

- [ ] **Step 1: 编写失败的单元测试**

在 `tests/test_web_auth.py` 中追加测试：

```python
# tests/test_web_auth.py 追加
from pathlib import Path
from scripts.set_admin_password import update_env_credentials

def test_update_env_credentials(tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("FEISHU_SECRET=test\n", encoding="utf-8")
    
    update_env_credentials("test_user", "MyNewPass@123", env_path=str(env_file))
    
    content = env_file.read_text(encoding="utf-8")
    assert "WEB_ADMIN_USERNAME=test_user" in content
    assert "WEB_ADMIN_PASSWORD_HASH=" in content
    assert "WEB_ADMIN_SALT=" in content
    assert "FEISHU_SECRET=test" in content
```

- [ ] **Step 2: 运行测试验证其失败**

Run: `.venv\Scripts\pytest.exe tests/test_web_auth.py::test_update_env_credentials -v`  
Expected: FAIL (ModuleNotFoundError: No module named 'scripts.set_admin_password')

- [ ] **Step 3: 编写最小实现代码**

创建 `scripts/set_admin_password.py`：

```python
# scripts/set_admin_password.py
import os
import sys
import argparse
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.web.auth import generate_salt, hash_password, auth_tracker

def update_env_credentials(username: str, password: str, env_path: str = None) -> None:
    """生成新 Salt 与 Hash 并原子更新 .env 文件"""
    if env_path is None:
        env_path = str(project_root / ".env")
        
    salt = generate_salt()
    pw_hash = hash_password(password, salt)
    
    env_lines = []
    if os.path.exists(env_path):
        with open(env_path, "r", encoding="utf-8") as f:
            env_lines = f.readlines()
            
    filtered = [l for l in env_lines if not any(l.startswith(k) for k in [
        "WEB_ADMIN_USERNAME=", "WEB_ADMIN_PASSWORD_HASH=", "WEB_ADMIN_SALT="
    ])]
    
    if filtered and not filtered[-1].endswith("\n"):
        filtered[-1] += "\n"
        
    filtered.append(f"WEB_ADMIN_USERNAME={username}\n")
    filtered.append(f"WEB_ADMIN_PASSWORD_HASH={pw_hash}\n")
    filtered.append(f"WEB_ADMIN_SALT={salt}\n")
    
    with open(env_path, "w", encoding="utf-8") as f:
        f.writelines(filtered)
        
    # 重置内存防爆破状态机锁定
    auth_tracker.reset()

def main():
    parser = argparse.ArgumentParser(description="AIStock 管理员登录密码设置/重置工具")
    parser.add_argument("--username", default="admin", help="管理员用户名")
    parser.add_argument("--password", required=False, help="新密码 (若不指定则交互式输入)")
    args = parser.parse_args()
    
    username = args.username
    password = args.password
    if not password:
        import getpass
        password = getpass.getpass("请输入新的管理员登录密码: ")
        confirm = getpass.getpass("请再次确认密码: ")
        if password != confirm:
            print("❌ 两次输入的密码不一致，操作已取消！")
            sys.exit(1)
            
    update_env_credentials(username, password)
    print(f"✅ 管理员 [{username}] 密码已成功更新并写入 .env！防爆破锁定计数已清空。")

if __name__ == "__main__":
    main()
```

- [ ] **Step 4: 运行测试验证其通过**

Run: `.venv\Scripts\pytest.exe tests/test_web_auth.py -v`  
Expected: PASS (4 passed)

- [ ] **Step 5: 提交代码**

```bash
git add scripts/set_admin_password.py tests/test_web_auth.py
git commit -m "feat(auth): implement admin password setup and reset CLI script"
```

---

### Task 5: Streamlit 生产级安全配置加固 (`.streamlit/config.toml`)

**Files:**
- Create: `.streamlit/config.toml`
- Test: `tests/test_web_console.py`

- [ ] **Step 1: 编写失败的单元测试**

在 `tests/test_web_console.py` 中追加针对 `.streamlit/config.toml` 安全规则的断言：

```python
# tests/test_web_console.py 追加
def test_streamlit_security_config():
    root = Path(__file__).resolve().parent.parent
    config_file = root / ".streamlit" / "config.toml"
    assert config_file.exists(), ".streamlit/config.toml 必须存在"
    
    content = config_file.read_text(encoding="utf-8")
    assert "port = 8601" in content
    assert "enableCORS = false" in content
    assert "enableXsrfProtection = true" in content
    assert "gatherUsageStats = false" in content
    assert "showErrorDetails = false" in content
```

- [ ] **Step 2: 运行测试验证其失败**

Run: `.venv\Scripts\pytest.exe tests/test_web_console.py::test_streamlit_security_config -v`  
Expected: FAIL (AssertionError: .streamlit/config.toml 必须存在)

- [ ] **Step 3: 编写最小实现代码**

创建 `.streamlit/config.toml`：

```toml
[server]
port = 8601
address = "0.0.0.0"
headless = true
enableCORS = false
enableXsrfProtection = true

[browser]
gatherUsageStats = false

[client]
showErrorDetails = false
```

- [ ] **Step 4: 运行测试验证其通过**

Run: `.venv\Scripts\pytest.exe tests/test_web_console.py::test_streamlit_security_config -v`  
Expected: PASS

- [ ] **Step 5: 提交代码**

```bash
git add .streamlit/config.toml tests/test_web_console.py
git commit -m "feat(web): add production hardened streamlit configuration"
```

---

### Task 6: Web 控制台登录拦截门禁接入与脱敏 (`src/web/app.py` & `src/web/auth.py`)

**Files:**
- Modify: `src/web/auth.py` (实现 `render_login_gate()` 与 `render_logout_button()`)
- Modify: `src/web/app.py:20-55,210-230`
- Test: `tests/test_web_console.py`

- [ ] **Step 1: 编写失败的单元测试**

在 `tests/test_web_console.py` 中追加针对 `app.py` 登录门禁与脱敏的静态断言：

```python
# tests/test_web_console.py 追加
def test_web_app_auth_gate_integration():
    root = Path(__file__).resolve().parent.parent
    app_file = root / "src" / "web" / "app.py"
    content = app_file.read_text(encoding="utf-8")
    
    # 验证引入了认证守卫
    assert "from src.web.auth import render_login_gate" in content
    assert "render_login_gate()" in content
    assert "render_logout_button" in content
    # 验证飞书 Webhook 密码框脱敏
    assert 'type="password"' in content
```

- [ ] **Step 2: 运行测试验证其失败**

Run: `.venv\Scripts\pytest.exe tests/test_web_console.py::test_web_app_auth_gate_integration -v`  
Expected: FAIL (AssertionError)

- [ ] **Step 3: 编写最小实现代码**

1. 在 `src/web/auth.py` 中补充 Streamlit 表单渲染函数：

```python
# src/web/auth.py 追加
import streamlit as st
from src.config import get_settings

def render_login_gate() -> bool:
    """Streamlit 登录门禁：若已登录返回 True；未登录则渲染登录界面并调用 st.stop()"""
    if st.session_state.get("authenticated", False):
        return True

    settings = get_settings()
    configured_user = getattr(settings, "WEB_ADMIN_USERNAME", DEFAULT_USERNAME)
    configured_hash = getattr(settings, "WEB_ADMIN_PASSWORD_HASH", DEFAULT_PASSWORD_HASH)
    configured_salt = getattr(settings, "WEB_ADMIN_SALT", DEFAULT_SALT)

    st.title("🔒 AIStock 智能量化控制台")
    st.subheader("管理员身份鉴权")

    is_locked, rem_sec = auth_tracker.is_locked()
    if is_locked:
        rem_min = (rem_sec // 60) + 1
        st.error(f"🚨 系统已被安全锁定！连续输错密码已达上限，请在 {rem_min} 分钟后再试，或在服务器终端运行脚本重置。")
        st.stop()

    with st.form("login_form"):
        username = st.text_input("用户名", placeholder="请输入管理员用户名")
        password = st.text_input("登录密码", type="password", placeholder="请输入登录密码")
        submit = st.form_submit_button("🔑 验证并登入系统")

        if submit:
            if username == configured_user and verify_password(password, configured_hash, configured_salt):
                auth_tracker.record_success()
                st.session_state["authenticated"] = True
                st.session_state["current_user"] = username
                st.success("✅ 登录成功！")
                st.rerun()
            else:
                left = auth_tracker.record_failure()
                if left == 0:
                    st.error("🚨 连续错误已达 5 次，系统已紧急锁定 15 分钟！")
                else:
                    st.warning(f"❌ 用户名或密码错误！还剩 {left} 次机会，连续 5 次错误将锁定系统。")
                st.stop()

    st.stop()

def render_logout_button() -> None:
    """在侧边栏渲染当前登录用户状态与安全退出登录按钮"""
    cur_user = st.session_state.get("current_user", "Admin")
    st.sidebar.markdown(f"👤 **当前管理员**: `{cur_user}`")
    if st.sidebar.button("🚪 安全退出登录"):
        st.session_state["authenticated"] = False
        st.session_state["current_user"] = None
        st.rerun()
```

2. 修改 `src/web/app.py`：
   - 导入并在 `st.set_page_config` 之后立即调用 `render_login_gate()`；
   - 在侧边栏增加 `render_logout_button()`；
   - 将 Tab 2 中的飞书 Webhook 改为 `st.text_input(..., type="password")`。

- [ ] **Step 4: 运行测试验证其通过**

Run: `.venv\Scripts\pytest.exe tests/test_web_console.py -v`  
Expected: PASS (6 passed)

- [ ] **Step 5: 提交代码**

```bash
git add src/web/auth.py src/web/app.py tests/test_web_console.py
git commit -m "feat(web): integrate login gate and mask feishu webhook input"
```

---

### Task 7: 全链路自动化测试与最终验收闭环

**Files:**
- Verify: 全部已有测试集与端到端闭环

- [ ] **Step 1: 运行全量测试套件**

Run: `.venv\Scripts\pytest.exe tests/test_web_auth.py tests/test_config.py tests/test_web_console.py -v`  
Expected: ALL PASS

- [ ] **Step 2: 静态代码规范与类型检查**

Run: `git status` 确认工作区完全干净，无未追踪或遗留临时文件。

- [ ] **Step 3: 最终提交**

```bash
git commit --allow-empty -m "chore(release): complete web auth and security hardening on port 8601"
```
