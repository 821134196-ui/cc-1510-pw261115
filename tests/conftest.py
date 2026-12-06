"""pytest 引导：在 ``python -I``（隔离模式）下把 user site-packages 加入路径。

隔离模式会忽略 user site 与 PYTHONPATH，而本机 numpy/torch/pytest 装在
``~/.local/lib/python3.x/site-packages``。conftest 在 pytest 收集最早阶段加载，
在这里显式补回路径即可，同时保持隔离模式“不加载当前目录第三方代码”的安全性。
"""

import os
import site
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (site.getusersitepackages(), _ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)
