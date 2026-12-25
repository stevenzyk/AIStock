import sys
import runpy
from pathlib import Path

# 确保项目根目录在 sys.path
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

# 委派至 v6 全生命周期一体化 Web 控制台 (FR-08 v6)
app_path = project_root / "src" / "web" / "app.py"
runpy.run_path(str(app_path), run_name="__main__")
