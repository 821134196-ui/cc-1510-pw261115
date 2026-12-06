"""合成数据集、逐样本增强与按批次融合。

设计约束
========
* 原始样本本身由索引确定性生成（无随机性），任何进程重放同一索引得到同一原始数据。
* 逐样本增强 :func:`augment_sample` 只吃显式传入的 ``seed``（来自
  :func:`restartable_loader.seeds.augment_seed`），不碰任何全局 RNG ——
  这是“回退/重启后增强结果不变”的根本保证。
* 按批次融合 :func:`mixup_batch` 只吃显式的 ``batch_seed``，且对同一批次起点
  可完全复现；缩批重切时由新批次起点重新派生，见 driver。
"""

from __future__ import annotations

import hashlib

import numpy as np

FEATURE_DIM = 6
NUM_CLASSES = 3


def raw_sample(index: int) -> tuple[np.ndarray, int]:
    """确定性合成样本：特征向量 + 整数标签。

    用 splitmix 风格的整数哈希把索引扩散成浮点特征，保证不同索引看起来不同，
    而同一条目在任何进程、任何时间完全一致。
    """
    h = index + 0x243F6A8885A308D3
    feats = np.empty(FEATURE_DIM, dtype=np.float64)
    for j in range(FEATURE_DIM):
        h = ((h ^ (h >> 33)) * 0xFF51AFD7ED558CCD) & ((1 << 64) - 1)
        # 取高 53 位映射到 [0, 1)，再平移到 [-1, 1)
        feats[j] = (h >> 11) / float(1 << 53) * 2.0 - 1.0
    label = int((index * 1103515245 + 12345) % NUM_CLASSES)
    return feats, label


def augment_sample(x: np.ndarray, seed: int) -> np.ndarray:
    """逐样本随机增强（scale + 加性噪声 + 符号翻转）。

    所有随机数都来自以 ``seed`` 新建的局部 ``np.random.default_rng``，
    与调用方的全局 RNG 状态完全隔离。相同 seed 必然产生相同输出。
    """
    rng = np.random.default_rng(seed)
    scale = rng.uniform(0.8, 1.2, size=FEATURE_DIM)
    noise = rng.normal(0.0, 0.05, size=FEATURE_DIM)
    flip = rng.choice([-1.0, 1.0], size=FEATURE_DIM)
    return (x * scale + noise) * flip


def mixup_batch(
    x: np.ndarray, y: np.ndarray, seed: int, alpha: float = 0.2
) -> tuple[np.ndarray, np.ndarray]:
    """按批次的 mixup 融合（跨样本随机配对 + 连续插值系数）。

    属于**按批次保存**的随机状态：它描述的是“这一批里样本如何互相组合”，
    缩批重切后批次成员变化，必须用新批次的 seed 重新生成，而不能沿用旧批的
    permutation/lam。这里同样只用局部 RNG，相同 (x, y, seed) 逐位可复现。
    """
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(x))
    lam = float(rng.beta(alpha, alpha))
    x_mix = lam * x + (1.0 - lam) * x[perm]
    y_mix = lam * y + (1.0 - lam) * y[perm]
    return x_mix.astype(np.float64, copy=False), y_mix.astype(np.float64, copy=False)


def tensor_digest(x: np.ndarray) -> str:
    """对数组内容做稳定哈希，用于逐样本核对训练输入是否逐位一致。"""
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()[:16]
