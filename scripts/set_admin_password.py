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
    if not password or not password.strip():
        raise ValueError("Password cannot be empty")

    if env_path is None:
        env_path = str(project_root / ".env")
        
    salt = generate_salt()
    pw_hash = hash_password(password, salt)
    
    env_lines = []
    if os.path.exists(env_path):
        with open(env_path, "r", encoding="utf-8") as f:
            env_lines = f.readlines()
            
    filtered = [l for l in env_lines if not any(l.strip().startswith(k) for k in [
        "WEB_ADMIN_USERNAME=", "WEB_ADMIN_PASSWORD_HASH=", "WEB_ADMIN_SALT="
    ])]
    
    if filtered and not filtered[-1].endswith("\n"):
        filtered[-1] += "\n"
        
    filtered.append(f"WEB_ADMIN_USERNAME={username}\n")
    filtered.append(f"WEB_ADMIN_PASSWORD_HASH={pw_hash}\n")
    filtered.append(f"WEB_ADMIN_SALT={salt}\n")
    
    temp_file = f"{env_path}.tmp"
    with open(temp_file, "w", encoding="utf-8") as f:
        f.writelines(filtered)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp_file, env_path)
        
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
        try:
            password = getpass.getpass("请输入新的管理员登录密码: ")
            confirm = getpass.getpass("请再次确认密码: ")
        except (KeyboardInterrupt, EOFError):
            print("\n操作已取消。")
            sys.exit(1)
            
        if password != confirm:
            print("❌ 两次输入的密码不一致，操作已取消！")
            sys.exit(1)
            
    if not password or not password.strip():
        print("❌ 密码不能为空或纯空格！")
        sys.exit(1)
            
    update_env_credentials(username, password)
    print(f"✅ 管理员 [{username}] 密码已成功更新并写入 .env！防爆破锁定计数已清空。")
    print("💡 提示: 若 Web 控制台服务正在运行，请重启服务以使新凭据生效并即时解除锁定。")


if __name__ == "__main__":
    main()
