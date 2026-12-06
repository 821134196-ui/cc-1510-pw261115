"""可重启数据读取进程 —— 演示“缩批不重样、预取不冒领”的数据流。

模块划分
--------
- seeds:    确定性 keyed-seed 工具（不依赖任何进程级全局 RNG）
- dataset:  合成数据集、逐样本增强、按批次融合（mixup）
- sampler:  带 shuffle 的顺序采样器（epoch 级 RNG 状态可重建）
- checkpoint: 原子检查点读写（只记录“已提交”进度）
- reader:   独立读取进程（multiprocessing + 预取队列 + 命令通道）
- driver:   训练驱动（OOM 缩批、flush / reslice 两种回退、连续运行基准）
"""

import site as _site
import sys as _sys


def bootstrap_paths() -> list[str]:
    """返回需要注入子进程的路径（仓库根 + user site-packages），幂等注入。

    ``python -I`` 隔离模式下 spawn 子进程既没有仓库目录也没有 user site，
    读取进程入口在 import numpy 之前调用本函数。
    """
    import os

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    extra = [repo_root, _site.getusersitepackages()]
    for p in extra:
        if p and p not in _sys.path:
            _sys.path.append(p)
    return extra


# 父进程 import 本包时也自举一次（普通模式下这些路径本就存在，调用无副作用）。
bootstrap_paths()

from .seeds import augment_seed, batch_seed, epoch_seed, splitmix64

__all__ = ["augment_seed", "batch_seed", "epoch_seed", "splitmix64", "bootstrap_paths"]
