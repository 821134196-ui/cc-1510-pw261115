"""检查点：只持久化“驱动已确认训练完成”的进度。

关键不变量
==========
``committed_pos`` 永远不超过已完成 optimizer step 的样本数。读取进程预取了多少
数据与检查点无关 —— 未被驱动 commit 的预取内容在重启后一律重放，绝不会被当成
“已训练”。

写入采用临时文件 + ``os.replace`` 原子替换，读取进程崩溃不会留下半截检查点。
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass

import numpy as np

CHECKPOINT_FORMAT_VERSION = 1


@dataclass
class Checkpoint:
    version: int
    base_seed: int
    epoch: int
    """当前 epoch 序号。"""
    committed_pos: int
    """当前 epoch 内已确认训练完成的样本数（0..dataset_size）。"""
    order: list[int]
    """当前 epoch 的 shuffle 排列（epoch 级随机状态的具体化）。"""
    batch_size: int
    """驱动当前使用的批大小（OOM 缩批后也持久化，重启后沿用）。"""

    @property
    def dataset_size(self) -> int:
        return len(self.order)


def save_checkpoint(path: str, ckpt: Checkpoint) -> None:
    payload = asdict(ckpt)
    directory = os.path.dirname(os.path.abspath(path)) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".ckpt-", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, separators=(",", ":"))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def load_checkpoint(path: str) -> Checkpoint:
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    if payload.get("version") != CHECKPOINT_FORMAT_VERSION:
        raise ValueError(f"不支持的检查点版本: {payload.get('version')!r}")
    order = np.asarray(payload["order"], dtype=np.int64)
    return Checkpoint(
        version=int(payload["version"]),
        base_seed=int(payload["base_seed"]),
        epoch=int(payload["epoch"]),
        committed_pos=int(payload["committed_pos"]),
        order=order.tolist(),
        batch_size=int(payload["batch_size"]),
    )


def initial_checkpoint(
    path: str, dataset_size: int, base_seed: int, batch_size: int, epoch: int = 0
) -> Checkpoint:
    """首次运行：从采样器生成 epoch 0 的排列并落盘。"""
    from .sampler import OrderedSampler

    order = OrderedSampler(dataset_size, base_seed).epoch_order(epoch).tolist()
    ckpt = Checkpoint(
        version=CHECKPOINT_FORMAT_VERSION,
        base_seed=base_seed,
        epoch=epoch,
        committed_pos=0,
        order=order,
        batch_size=batch_size,
    )
    save_checkpoint(path, ckpt)
    return ckpt
