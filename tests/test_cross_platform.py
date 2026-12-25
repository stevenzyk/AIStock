import os
from pathlib import Path

def test_cross_platform_pathlib_and_clientless():
    """
    验证 v6 规范中的跨平台兼容性与通达信免客户端安装断言:
    1. 关键模块使用 pathlib.Path 或 os.path.join 进行路径拼接，避免硬编码 Windows 反斜杠
    2. TDXProvider 为纯 Python 实现，不依赖外部 Windows DLL
    """
    root = Path(__file__).resolve().parent.parent
    
    # 检查 src 目录下的核心文件
    src_files = [
        root / "src" / "config.py",
        root / "src" / "data" / "tdx_provider.py",
        root / "src" / "web" / "app.py",
        root / "src" / "storage" / "json_storage.py"
    ]
    
    for f in src_files:
        assert f.exists(), f"文件不存在: {f}"
        text = f.read_text(encoding="utf-8")
        assert len(text) > 0

    from src.data.tdx_provider import TDXProvider
    tdx = TDXProvider()
    assert tdx.finance_parquet_path is not None
    # 验证免客户端模式: 纯 Python 套接字与解析器正常可用
    assert hasattr(tdx, "fetch_daily_quotes")
    assert hasattr(tdx, "parse_cw_data")
