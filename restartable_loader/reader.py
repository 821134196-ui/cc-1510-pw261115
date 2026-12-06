"""独立的可重启数据读取进程。

架构
====
``ReaderProcess`` 跑在单独的 multiprocessing 进程里，内部是一个纯逻辑对象
:class:`ReaderCore`（不依赖 torch，只用 numpy），通过两个队列与驱动通信：

* ``cmd_q``（驱动 -> 读取进程）：commit / flush_to / set_batch_size / stop
* ``data_q``（读取进程 -> 驱动）：BatchEnvelope 或 "epoch_end" / "eos" 信号

重启语义
========
读取进程启动时只从检查点恢复，而检查点只记录**已 commit** 的进度。因此进程被
杀死后，所有“已预取但未 commit”的批次都会从 ``committed_pos`` 原封不动重放：
同样的全局位置 -> 同样的增强 seed -> 同样的增强结果，预取不会被冒领为已训练。

预取是有界的（``prefetch_batches``），读取进程在队列写满时阻塞，避免无界占内存。
"""

from __future__ import annotations

import multiprocessing as mp
import queue as queue_mod
import sys
from dataclasses import dataclass, field

# 隔离模式（python -I）下，spawn 子进程需要先补回仓库根与 user site 路径，
# 否则下面的 numpy / 包内相对导入都会失败。必须置于 numpy 导入之前。
from . import bootstrap_paths

bootstrap_paths()

import numpy as np

from .checkpoint import Checkpoint, load_checkpoint, save_checkpoint
from .dataset import NUM_CLASSES, augment_sample, mixup_batch, raw_sample
from .sampler import OrderedSampler
from .seeds import augment_seed, batch_seed


@dataclass
class SampleRecord:
    """一条已增强样本的完整记录 —— 逐样本随机状态以 aug_seed 形式保存在这里。"""

    epoch: int
    global_pos: int
    dataset_index: int
    aug_seed: int
    augmented: np.ndarray  # 增强后、尚未做批次融合的 x
    label: int

    def to_payload(self) -> dict:
        return {
            "epoch": self.epoch,
            "global_pos": self.global_pos,
            "dataset_index": self.dataset_index,
            "aug_seed": self.aug_seed,
            "augmented": self.augmented,
            "label": self.label,
        }

    @staticmethod
    def from_payload(p: dict) -> "SampleRecord":
        return SampleRecord(
            epoch=int(p["epoch"]),
            global_pos=int(p["global_pos"]),
            dataset_index=int(p["dataset_index"]),
            aug_seed=int(p["aug_seed"]),
            augmented=np.asarray(p["augmented"], dtype=np.float64),
            label=int(p["label"]),
        )


@dataclass
class BatchEnvelope:
    """一个预取批次。批次级随机状态（mixup 的 seed）按批次保存在信封上。"""

    epoch: int
    start_pos: int
    end_pos: int  # 不含
    batch_seed: int
    samples: list[SampleRecord] = field(default_factory=list)
    # 批次融合后的训练输入（reader 在组批时已应用 mixup）
    x: np.ndarray | None = None
    y: np.ndarray | None = None

    @property
    def size(self) -> int:
        return len(self.samples)

    def to_payload(self) -> dict:
        return {
            "kind": "batch",
            "epoch": self.epoch,
            "start_pos": self.start_pos,
            "end_pos": self.end_pos,
            "batch_seed": self.batch_seed,
            "samples": [s.to_payload() for s in self.samples],
            "x": self.x,
            "y": self.y,
        }

    @staticmethod
    def from_payload(p: dict) -> "BatchEnvelope":
        return BatchEnvelope(
            epoch=int(p["epoch"]),
            start_pos=int(p["start_pos"]),
            end_pos=int(p["end_pos"]),
            batch_seed=int(p["batch_seed"]),
            samples=[SampleRecord.from_payload(s) for s in p["samples"]],
            x=np.asarray(p["x"], dtype=np.float64),
            y=np.asarray(p["y"], dtype=np.float64),
        )


class ReaderCore:
    """读取进程内的纯逻辑：可在单进程测试中直接驱动，不依赖 multiprocessing。"""

    def __init__(self, ckpt: Checkpoint):
        self.ckpt = ckpt
        self.sampler = OrderedSampler(ckpt.dataset_size, ckpt.base_seed)
        # 两个独立游标，绝不能混用：
        #   cursor       —— 生产游标，“下一条要产出的样本位置”，只随生产单调
        #                   前进；预取让它领先 committed。仅 flush/重启可回退。
        #   committed_pos—— 确认游标，存在 ckpt 里，“已确认训练完成到哪”，
        #                   只随 commit 前进。
        # 重启后 cursor 从 committed_pos 开始，未 commit 的预取在此被完整重放。
        self.cursor = ckpt.committed_pos
        self.batch_size = ckpt.batch_size

    # ---- 命令处理 -------------------------------------------------------
    def commit(self, end_pos: int) -> None:
        """确认 [committed_pos, end_pos) 已被驱动训练完成，只推进确认游标。

        提交必须单调前进且不越过 epoch 末尾。**不能触碰生产游标 cursor** ——
        预取时 cursor 本就领先 committed，若把 cursor 回退到 end_pos，已在途的
        样本会被从头重复生产，破坏样本顺序（这正是缩批/预取最易出错之处）。
        提交到末尾后停在末尾（committed == dataset_size），由
        :meth:`advance_epoch` 在驱动确认后滚动到下一 epoch。
        """
        if end_pos <= self.ckpt.committed_pos:
            raise ValueError(
                f"commit 必须前进: 当前已提交 {self.ckpt.committed_pos}, 收到 {end_pos}"
            )
        if end_pos > self.ckpt.dataset_size:
            raise ValueError("commit 越过 epoch 边界")
        self.ckpt.committed_pos = end_pos

    def advance_epoch(self) -> None:
        """驱动确认 epoch 完成后滚动到下一 epoch：确定性重建 shuffle 顺序。"""
        if self.ckpt.committed_pos != self.ckpt.dataset_size:
            raise ValueError("只有完整提交一个 epoch 后才能 advance_epoch")
        next_epoch = self.ckpt.epoch + 1
        self.ckpt.epoch = next_epoch
        self.ckpt.order = self.sampler.epoch_order(next_epoch).tolist()
        self.ckpt.committed_pos = 0
        self.cursor = 0

    def flush_to(self, pos: int) -> None:
        """丢弃所有未 commit 的预取，把内存游标回退/对齐到 pos。

        pos 必须等于当前已提交位置（flush 策略的本质：只保留检查点之前的进度）。
        """
        if pos != self.ckpt.committed_pos:
            raise ValueError(
                f"flush_to 只能回到已提交位置 {self.ckpt.committed_pos}，收到 {pos}"
            )
        self.cursor = pos

    def set_batch_size(self, batch_size: int) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size 必须为正")
        self.batch_size = int(batch_size)
        self.ckpt.batch_size = self.batch_size

    # ---- 数据产出 -------------------------------------------------------
    def _make_sample(self, global_pos: int) -> SampleRecord:
        epoch = self.ckpt.epoch
        dataset_index = int(self.ckpt.order[global_pos])
        seed = augment_seed(epoch, global_pos)
        x0, label = raw_sample(dataset_index)
        return SampleRecord(
            epoch=epoch,
            global_pos=global_pos,
            dataset_index=dataset_index,
            aug_seed=seed,
            augmented=augment_sample(x0, seed),
            label=label,
        )

    def next_batch(self) -> BatchEnvelope | str:
        """产出下一个批次；epoch 耗尽时返回 ``"epoch_end"``。"""
        n = self.ckpt.dataset_size
        if self.cursor >= n:
            return "epoch_end"
        start = self.cursor
        end = min(start + self.batch_size, n)
        samples = [self._make_sample(p) for p in range(start, end)]
        bseed = batch_seed(self.ckpt.epoch, start)
        x_aug = np.stack([s.augmented for s in samples], axis=0)
        # 标签先 one-hot，再由 mixup 融合成软标签 (B, NUM_CLASSES)
        y_onehot = np.zeros((len(samples), NUM_CLASSES), dtype=np.float64)
        y_onehot[np.arange(len(samples)), [s.label for s in samples]] = 1.0
        x_mix, y_mix = mixup_batch(x_aug, y_onehot, bseed)
        self.cursor = end
        return BatchEnvelope(
            epoch=self.ckpt.epoch,
            start_pos=start,
            end_pos=end,
            batch_seed=bseed,
            samples=samples,
            x=x_mix,
            y=y_mix,
        )


def _reader_main(
    ckpt_path: str,
    cmd_q: mp.Queue,
    data_q: mp.Queue,
    ack_q: mp.Queue,
    extra_paths: list[str] | None = None,
) -> None:
    """读取进程入口（spawn 安全：只依赖顶层可导入对象与队列参数）。"""
    # spawn 子进程在 python -I 下不继承父进程 sys.path，先显式注入再导入 numpy。
    for p in extra_paths or ():
        if p not in sys.path:
            sys.path.insert(0, p)
    bootstrap_paths()
    core = ReaderCore(load_checkpoint(ckpt_path))

    def handle(cmd: dict) -> bool:
        """就地处理一条命令，返回 False 表示收到 stop、应退出。

        绝不把命令取出后再放回队列 —— 那会破坏多生产者队列的 FIFO 顺序。
        epoch 是否完成通过 ack 标志回传，不放进数据队列，避免被有界背压延迟。
        """
        kind = cmd["kind"]
        if kind == "stop":
            data_q.put({"kind": "eos"})
            return False
        ack_payload: dict | None = None
        if kind == "commit":
            core.commit(int(cmd["end_pos"]))
            save_checkpoint(ckpt_path, core.ckpt)
            ack_payload = {
                "for": "commit",
                "committed_pos": core.ckpt.committed_pos,
                "epoch_done": core.ckpt.committed_pos == core.ckpt.dataset_size,
            }
        elif kind == "advance_epoch":
            core.advance_epoch()
            save_checkpoint(ckpt_path, core.ckpt)
            ack_payload = {"for": "advance_epoch", "epoch": core.ckpt.epoch}
        elif kind == "flush_to":
            core.flush_to(int(cmd["pos"]))
        elif kind == "set_batch_size":
            core.set_batch_size(int(cmd["batch_size"]))
            save_checkpoint(ckpt_path, core.ckpt)
        else:
            raise ValueError(f"读取进程收到未知命令: {kind!r}")
        if cmd.get("need_ack"):
            ack_q.put(ack_payload or {"for": kind})
        return True

    def drain_commands() -> bool:
        """非阻塞排空当前所有已到达命令，保持 FIFO；返回是否应退出。"""
        while True:
            try:
                cmd = cmd_q.get_nowait()
            except queue_mod.Empty:
                return True
            if not handle(cmd):
                return False

    def offer(payload: dict) -> bool:
        """向有界 data_q 投递；队列满时边重试边处理命令，避免环死锁。

        关键：data_q 写满只意味着预取缓冲占满，此时驱动迟早会取走数据并下发
        commit。我们用短超时重试 put，每个间隙都排空 cmd_q，于是 commit/缩批
        等控制命令永远能被及时处理，不会出现“reader 卡在写数据、驱动卡在等
        ack”的互相等待。
        """
        while True:
            try:
                data_q.put(payload, timeout=0.05)
                return True
            except queue_mod.Full:
                if not drain_commands():
                    return False

    while True:
        if not drain_commands():
            return
        item = core.next_batch()
        if item == "epoch_end":
            # 所有数据批都已产出并入队。此处不往数据队列塞控制信号（有界背压
            # 会让它延迟到数据批之后），而是阻塞等待驱动命令：驱动收齐最后
            # 一批并 commit 后会通过 ack 的 epoch_done 得知 epoch 完成，再发
            # advance_epoch。
            if not handle(cmd_q.get()):
                return
            continue
        if not offer(item.to_payload()):
            return


class ReaderProcess:
    """读取进程的驱动侧句柄：负责启停、发命令、取批次。"""

    def __init__(
        self,
        ckpt_path: str,
        prefetch_batches: int = 4,
        start_method: str = "spawn",
    ):
        self.ckpt_path = ckpt_path
        self.prefetch_batches = prefetch_batches
        self._ctx = mp.get_context(start_method)
        self.cmd_q: mp.Queue = self._ctx.Queue()
        # 有界数据队列容量恰好等于预取批数。epoch_end/eos 等控制信号只在数据
        # 批全部被取走后才会产生，因此不会与数据批争抢槽位、也不会提前冒头。
        self.data_q: mp.Queue = self._ctx.Queue(maxsize=prefetch_batches)
        # 控制回执独立成队，避免与数据批次共用 FIFO 造成串包。
        self.ack_q: mp.Queue = self._ctx.Queue()
        self.proc: mp.Process | None = None

    def start(self) -> "ReaderProcess":
        if self.proc is not None and self.proc.is_alive():
            return self
        self.proc = self._ctx.Process(
            target=_reader_main,
            args=(
                self.ckpt_path,
                self.cmd_q,
                self.data_q,
                self.ack_q,
                bootstrap_paths(),
            ),
            name="restartable-reader",
            daemon=True,
        )
        self.proc.start()
        return self

    def get_batch(self, timeout: float | None = 30.0) -> BatchEnvelope | str:
        payload = self.data_q.get(timeout=timeout)
        if payload["kind"] in ("epoch_end", "eos"):
            return payload["kind"]
        return BatchEnvelope.from_payload(payload)

    def commit(self, end_pos: int) -> dict:
        """同步提交一个已训练完成的批次，返回读取进程的 ack。

        ack 含 ``committed_pos`` 与 ``epoch_done``：驱动据此判断是否已到
        epoch 末尾，而不必从有界数据队列里读取可能被延迟的控制信号。
        """
        self.cmd_q.put(
            {"kind": "commit", "end_pos": int(end_pos), "need_ack": True}
        )
        return self._wait_ack("commit")

    def advance_epoch(self) -> None:
        self.cmd_q.put({"kind": "advance_epoch", "need_ack": True})
        self._wait_ack("advance_epoch")

    def flush_to(self, pos: int) -> None:
        self.cmd_q.put({"kind": "flush_to", "pos": int(pos), "need_ack": True})
        self._wait_ack("flush_to")

    def set_batch_size(self, batch_size: int) -> None:
        self.cmd_q.put(
            {"kind": "set_batch_size", "batch_size": int(batch_size), "need_ack": True}
        )
        self._wait_ack("set_batch_size")

    def _wait_ack(self, kind: str) -> dict:
        """阻塞到读取进程确认对应命令已处理并落盘，返回 ack 载荷。"""
        payload = self.ack_q.get(timeout=30)
        if payload.get("for") != kind:
            raise RuntimeError(f"等待 {kind} 的 ack，却收到 {payload!r}")
        return payload

    def stop(self) -> None:
        if self.proc is None:
            return
        self.cmd_q.put({"kind": "stop"})
        try:
            self.proc.join(timeout=10)
        finally:
            if self.proc.is_alive():
                self.proc.terminate()
                self.proc.join(timeout=5)
            self.proc = None

    def restart(self) -> None:
        """杀死进程并从检查点重启 —— 模拟读取进程崩溃/机器重启后的恢复。"""
        if self.proc is not None and self.proc.is_alive():
            self.proc.terminate()
            self.proc.join(timeout=5)
            self.proc = None
        # 旧队列里可能还挂着未消费的预取批次或命令，全部丢弃后重建 ——
        # 这正是“清空预取”：重启后的进程只认磁盘检查点。
        self.cmd_q = self._ctx.Queue()
        self.data_q = self._ctx.Queue(maxsize=self.prefetch_batches)
        self.ack_q = self._ctx.Queue()
        self.start()

    def __enter__(self) -> "ReaderProcess":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()
