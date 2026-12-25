import os
import hashlib
import hmac
import time
from typing import Tuple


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


def verify_password(
    password: str, stored_hash: str, salt: str, iterations: int = 100000
) -> bool:
    """常数时间比对密码哈希，防御时序侧信道攻击"""
    computed = hash_password(password, salt, iterations)
    return hmac.compare_digest(computed, stored_hash)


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
        if self.locked_until > 0 and now >= self.locked_until:
            self.reset()
            return False, 0
        if now < self.locked_until:
            remaining = max(1, int(self.locked_until - now))
            return True, remaining
        return False, 0

    def record_failure(self) -> int:
        """记录一次失败，返回剩余尝试次数；若耗尽则触发锁定"""
        now = time.time()
        if self.locked_until > 0 and now >= self.locked_until:
            self.reset()
        self.failed_count += 1
        if self.failed_count >= self.max_attempts:
            self.locked_until = now + self.lockout_seconds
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


import streamlit as st
from src.config import get_settings


def render_login_gate() -> bool:
    """Streamlit 登录门禁：若已登录返回 True；未登录则渲染登录界面并调用 st.stop()"""
    if st.session_state.get("authenticated", False):
        return True

    settings = get_settings()
    configured_user = getattr(settings, "WEB_ADMIN_USERNAME", None) or DEFAULT_USERNAME
    configured_hash = getattr(settings, "WEB_ADMIN_PASSWORD_HASH", None) or DEFAULT_PASSWORD_HASH
    configured_salt = getattr(settings, "WEB_ADMIN_SALT", None) or DEFAULT_SALT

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

