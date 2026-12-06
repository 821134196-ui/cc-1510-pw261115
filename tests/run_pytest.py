#!/usr/bin/env python3
"""隔离模式下的 pytest 启动器。

用法::

    python3 -I tests/run_pytest.py [pytest 参数...]

``-I`` 保证不读取当前目录/环境变量里的可疑路径（安全），本脚本再显式把
user site-packages 与仓库根目录加回 ``sys.path``。
"""

import os
import site
import sys


def main() -> int:
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for p in (site.getusersitepackages(), repo_root):
        if p not in sys.path:
            sys.path.insert(0, p)

    import pytest  # noqa: PLC0415

    args = sys.argv[1:] or ["-v"]
    return pytest.main([os.path.join(repo_root, "tests"), *args])


if __name__ == "__main__":
    raise SystemExit(main())
