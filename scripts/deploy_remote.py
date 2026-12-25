import os
import paramiko


def fix_and_verify():
    host = os.getenv("DEPLOY_HOST", "").strip()
    port = int(os.getenv("DEPLOY_PORT", "22"))
    user = os.getenv("DEPLOY_USER", "root").strip() or "root"
    password = os.getenv("DEPLOY_PASSWORD", "")
    if not host or not password:
        raise RuntimeError("Missing DEPLOY_HOST or DEPLOY_PASSWORD environment variables")

    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(host, port=port, username=user, password=password, timeout=10)
    
    # 1. 上传修复后的 tests/test_scheduler.py
    sftp = ssh.open_sftp()
    sftp.put('tests/test_scheduler.py', '/root/AIStock/tests/test_scheduler.py')
    sftp.close()
    print("Uploaded updated tests/test_scheduler.py")

    # 2. 重置 pending_orders.json 为熔断状态
    reset_script = "import json; json.dump({'date': '2026-10-19', 'melt_status': 'FULL_MELT', 'orders': []}, open('/root/AIStock/storage/portfolio/pending_orders.json', 'w'))"
    stdin, stdout, stderr = ssh.exec_command(f"/root/AIStock/.venv/bin/python -c \"{reset_script}\"")
    print("Reset pending_orders:", stdout.read().decode(), stderr.read().decode())

    # 3. 运行 pytest 验证不会下发通知
    stdin, stdout, stderr = ssh.exec_command("cd /root/AIStock && .venv/bin/pytest tests/test_scheduler.py")
    print("Pytest output:\n", stdout.read().decode())
    print("Pytest err:\n", stderr.read().decode())

    # 4. 再次确认 pending_orders.json 内容
    stdin, stdout, stderr = ssh.exec_command("cat /root/AIStock/storage/portfolio/pending_orders.json")
    print("Pending orders on server:", stdout.read().decode())

    ssh.close()

if __name__ == '__main__':
    fix_and_verify()
