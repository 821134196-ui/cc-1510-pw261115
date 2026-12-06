"""顺序采样器：shuffle 顺序是 epoch 级随机状态，可由 (base_seed, epoch) 重建。

采样器自身不持有任何易变 RNG 流 —— 每个 epoch 的排列都由
:func:`seeds.epoch_seed` 派生的局部 RNG 一次性生成，因此：

* 读取进程重启后，凭检查点里的 ``base_seed / epoch`` 就能重建完全相同的顺序；
* 检查点只需存“当前 epoch 的排列 + 已提交游标”，不必序列化 RNG 对象内部状态。
"""

from __future__ import annotations

import numpy as np

from .seeds import epoch_seed


class OrderedSampler:
    def __init__(self, dataset_size: int, base_seed: int):
        self.dataset_size = dataset_size
        self.base_seed = base_seed

    def epoch_order(self, epoch: int) -> np.ndarray:
        """返回该 epoch 内样本全局位置 0..N-1 的一个确定性 shuffle 排列。

        排列元素是“epoch 内位置”，:class:`reader.ReaderCore` 再用位置映射到
        数据集索引（即排列本身），全局位置同时也是增强 seed 的身份字段。
        """
        rng = np.random.default_rng(epoch_seed(self.base_seed, epoch))
        return rng.permutation(self.dataset_size)
