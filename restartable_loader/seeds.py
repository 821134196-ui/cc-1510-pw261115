"""Keyed-seed：所有随机性都由“逻辑位置”确定性派生，而不是进程全局 RNG。

这样做的原因
============
读取进程被杀死重启后，进程内 ``numpy.random`` / ``random`` 的全局流状态已经
丢失。如果增强随机数来自全局流，重启后同一样本会得到不同的增强结果，违反
“回退不能改变样本增强结果”的要求。

因此我们不保存/恢复易失的全局 RNG，而是为每一次随机使用赋予一个由稳定身份
（epoch、样本全局位置、用途标签）派生的 key，再经 splitmix64 混洗成种子。
任意进程、任意时刻、任意重启次数，只要 key 相同，种子就相同。

三类随机状态的归属（与任务要求对应）
====================================
1. 按样本保存：``augment_seed(epoch, global_pos)`` —— 逐样本增强，key 绑定
   样本身份，结果随样本记录一起携带，重启/重切都不变。
2. 按批次保存：``batch_seed(epoch, batch_start_pos)`` —— mixup 这类跨样本
   融合只在组批瞬间有意义；重切批后组合改变，用新批次的起点 key 重新派生，
   绝不复用旧批次的 RNG 状态。
3. 流级别（检查点）：``epoch_seed(base_seed, epoch)`` —— shuffle 顺序，
   属于整个 epoch，和 committed 游标一起落在检查点里。
"""

from __future__ import annotations

MASK64 = (1 << 64) - 1


def splitmix64(x: int) -> int:
    """splitmix64 整数混洗：把任意 64bit 输入映射成雪崩效应良好的 64bit 输出。

    纯函数、无状态、跨语言可复现，适合做 keyed-seed 的底层哈希。
    """
    x = (x + 0x9E3779B97F4A7C15) & MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK64
    return x ^ (x >> 31)


def _keyed_seed(*parts: int, purpose: int) -> int:
    """把若干身份字段与用途标签混合成一个 64bit 种子。"""
    h = splitmix64(purpose)
    for p in parts:
        h = splitmix64(h ^ (int(p) & MASK64))
    return h


def augment_seed(epoch: int, global_pos: int) -> int:
    """逐样本增强种子（purpose=1）。身份 = (epoch, 样本在 epoch 内的全局位置)。"""
    return _keyed_seed(epoch, global_pos, purpose=1)


def batch_seed(epoch: int, batch_start_pos: int) -> int:
    """按批次融合种子（purpose=2）。身份 = (epoch, 批次起点的全局位置)。"""
    return _keyed_seed(epoch, batch_start_pos, purpose=2)


def epoch_seed(base_seed: int, epoch: int) -> int:
    """epoch 级 shuffle 种子（purpose=3）。身份 = (任务 base_seed, epoch 序号)。"""
    return _keyed_seed(base_seed, epoch, purpose=3)
