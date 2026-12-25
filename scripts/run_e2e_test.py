import subprocess
import sys
from pathlib import Path

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

def run_all_tests():
    print("=== 运行 AIStock 全链路自动化回归测试套件 ===")
    project_root = Path(__file__).resolve().parent.parent
    pytest_exe = sys.executable.replace("python.exe", "pytest.exe")
    
    cmd = [pytest_exe if Path(pytest_exe).exists() else "pytest", str(project_root / "tests"), "-v", "--tb=short"]
    res = subprocess.run(cmd, cwd=str(project_root))
    if res.returncode == 0:
        print("\n✅ 所有量化金融与工程断言全部通过！")
    else:
        print("\n❌ 存在失败测试，请查看诊断报告。")
    sys.exit(res.returncode)

if __name__ == "__main__":
    run_all_tests()
