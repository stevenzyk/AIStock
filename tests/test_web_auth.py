import time
import pytest
from src.web.auth import (
    hash_password,
    verify_password,
    generate_salt,
    DEFAULT_USERNAME,
    DEFAULT_SALT,
    DEFAULT_PASSWORD_HASH,
    BruteForceTracker,
)


def test_password_hashing_consistency():
    # 验证示例默认凭证密码 ChangeMe@123456 的哈希因果一致性
    computed_hash = hash_password("ChangeMe@123456", DEFAULT_SALT)
    assert computed_hash == DEFAULT_PASSWORD_HASH
    assert verify_password("ChangeMe@123456", DEFAULT_PASSWORD_HASH, DEFAULT_SALT) is True
    assert verify_password("WrongPassword123", DEFAULT_PASSWORD_HASH, DEFAULT_SALT) is False


def test_generate_salt():
    salt1 = generate_salt()
    salt2 = generate_salt()
    assert len(salt1) == 32
    assert salt1 != salt2


def test_brute_force_lockout():
    from src.web.auth import BruteForceTracker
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


def test_brute_force_record_success():
    tracker = BruteForceTracker(max_attempts=5, lockout_seconds=900)
    tracker.reset()

    tracker.record_failure()
    tracker.record_failure()
    assert tracker.failed_count == 2
    tracker.record_success()
    assert tracker.failed_count == 0
    assert tracker.locked_until == 0.0


def test_brute_force_lockout_expiration_reset():
    tracker = BruteForceTracker(max_attempts=5, lockout_seconds=900)
    tracker.reset()

    # 触发锁定
    for _ in range(5):
        tracker.record_failure()
    is_locked, _ = tracker.is_locked()
    assert is_locked is True

    # 模拟锁定时间已过期 (locked_until = time.time() - 1)
    tracker.locked_until = time.time() - 1
    is_locked, rem_sec = tracker.is_locked()
    assert is_locked is False
    assert rem_sec == 0
    assert tracker.failed_count == 0

    # 过期后再次输错，应给出 4 次剩余机会（而非立即再次锁定）
    rem_attempts = tracker.record_failure()
    assert rem_attempts == 4
    assert tracker.failed_count == 1
    assert tracker.is_locked()[0] is False


def test_brute_force_record_failure_after_expiration_without_is_locked_check():
    tracker = BruteForceTracker(max_attempts=5, lockout_seconds=900)
    tracker.reset()

    for _ in range(5):
        tracker.record_failure()
    assert tracker.failed_count == 5

    # 模拟锁定时间已过期，直接调用 record_failure
    tracker.locked_until = time.time() - 1
    rem_attempts = tracker.record_failure()
    assert rem_attempts == 4
    assert tracker.failed_count == 1
    assert tracker.is_locked()[0] is False


def test_brute_force_remaining_clamped_to_one_when_subsecond():
    tracker = BruteForceTracker(max_attempts=5, lockout_seconds=900)
    tracker.reset()
    # 模拟剩余 0.5 秒
    tracker.locked_until = time.time() + 0.5
    is_locked, rem_sec = tracker.is_locked()
    assert is_locked is True
    assert rem_sec == 1


def test_update_env_credentials(tmp_path):
    from pathlib import Path
    from scripts.set_admin_password import update_env_credentials

    env_file = tmp_path / ".env"
    env_file.write_text("FEISHU_SECRET=test\n", encoding="utf-8")
    
    update_env_credentials("test_user", "MyNewPass@123", env_path=str(env_file))
    
    content = env_file.read_text(encoding="utf-8")
    assert "WEB_ADMIN_USERNAME=test_user" in content
    assert "WEB_ADMIN_PASSWORD_HASH=" in content
    assert "WEB_ADMIN_SALT=" in content
    assert "FEISHU_SECRET=test" in content


def test_update_env_credentials_overwrite_and_reset(tmp_path):
    from scripts.set_admin_password import update_env_credentials
    from src.web.auth import auth_tracker

    env_file = tmp_path / ".env"
    env_file.write_text(
        "WEB_ADMIN_USERNAME=old_user\n"
        "WEB_ADMIN_PASSWORD_HASH=old_hash\n"
        "WEB_ADMIN_SALT=old_salt\n"
        "FEISHU_SECRET=preserved\n",
        encoding="utf-8",
    )

    # 模拟 tracker 处于锁定状态
    auth_tracker.failed_count = 5
    auth_tracker.locked_until = time.time() + 900
    assert auth_tracker.is_locked()[0] is True

    update_env_credentials("new_user", "BrandNewPass@456", env_path=str(env_file))

    content = env_file.read_text(encoding="utf-8")
    assert "WEB_ADMIN_USERNAME=new_user" in content
    assert "old_user" not in content
    assert "old_hash" not in content
    assert "old_salt" not in content
    assert "FEISHU_SECRET=preserved" in content
    # 验证锁定已解除
    assert auth_tracker.is_locked()[0] is False
    assert auth_tracker.failed_count == 0


def test_update_env_credentials_empty_password(tmp_path):
    from scripts.set_admin_password import update_env_credentials

    env_file = tmp_path / ".env"
    with pytest.raises(ValueError, match="Password cannot be empty"):
        update_env_credentials("admin", "", env_path=str(env_file))

    with pytest.raises(ValueError, match="Password cannot be empty"):
        update_env_credentials("admin", "   ", env_path=str(env_file))

    with pytest.raises(ValueError, match="Password cannot be empty"):
        update_env_credentials("admin", None, env_path=str(env_file))


def test_update_env_credentials_whitespace_line_filtering(tmp_path):
    from scripts.set_admin_password import update_env_credentials

    env_file = tmp_path / ".env"
    env_file.write_text(
        "  WEB_ADMIN_USERNAME=old_whitespace\n"
        "\tWEB_ADMIN_PASSWORD_HASH=old_tab\n"
        "   WEB_ADMIN_SALT=old_space\n",
        encoding="utf-8",
    )

    update_env_credentials("clean_admin", "ValidPassword@123", env_path=str(env_file))
    content = env_file.read_text(encoding="utf-8")
    assert "old_whitespace" not in content
    assert "old_tab" not in content
    assert "old_space" not in content
    assert "WEB_ADMIN_USERNAME=clean_admin" in content

