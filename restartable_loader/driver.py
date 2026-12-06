"""训练驱动：在 OOM 时临时缩小批大小，并提供两种回退策略。

三种运行方式（由测试与 demo 统一对照）
======================================
1. :func:`run_ground_truth` —— 连续运行基准。单进程内直接驱动
   :class:`reader.ReaderCore`，无预取、无崩溃，在预定位置“干净地”切换批大小。
   它定义了正确的样本顺序与逐样本训练输入，作为对照真值。
2. :func:`run_with_reader` + ``strategy="flush"`` —— 清空预取：OOM 后杀死并
   重启读取进程，所有未 commit 的预取从检查点重放。
3. :func:`run_with_reader`` + ``strategy="reslice"`` —— 重切已预取结果：
   不重启进程，把手里已增强的样本拆开按新批大小重新组批（**不重新增强**，
   逐样本增强结果原样复用；只重新做批次级 mixup）。

记账铁律
========
只有 optimizer step 成功之后才向读取进程发 ``commit``。OOM 发生在 step 之前，
所以触发 OOM 的那一整批及其预取都不算训练过。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from .checkpoint import Checkpoint, load_checkpoint
from .dataset import NUM_CLASSES, mixup_batch, tensor_digest
from .reader import BatchEnvelope, ReaderCore, ReaderProcess, SampleRecord
from .seeds import batch_seed

# ---------------------------------------------------------------------------
# 很小的本地模型：单隐藏层 MLP，CPU 即可跑，权重可确定性初始化以便逐 run 对齐
# ---------------------------------------------------------------------------


class TinyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = torch.nn.Linear(6, 8)
        self.fc2 = torch.nn.Linear(8, NUM_CLASSES)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.relu(self.fc1(x)))


def fresh_model(seed: int = 0) -> TinyModel:
    """所有 run 用同一种子初始化，保证恢复后的权重轨迹可与基准逐张量比较。"""
    g = torch.Generator().manual_seed(seed)
    model = TinyModel()
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=g))
    return model


@dataclass
class OOMTrigger:
    """在消费到 (epoch, start_pos) 这一批之前、optimizer step 之前制造一次 OOM。"""

    epoch: int
    start_pos: int
    new_batch_size: int
    fired: bool = False

    def matches(self, env: BatchEnvelope) -> bool:
        return (
            not self.fired
            and env.epoch == self.epoch
            and env.start_pos == self.start_pos
        )


class SimulatedOOM(RuntimeError):
    """模拟 CUDA OOM：在任何权重更新之前抛出。"""


@dataclass
class SampleTrace:
    """逐样本训练轨迹的一行，用于跨 run 逐样本核对。"""

    epoch: int
    global_pos: int
    dataset_index: int
    aug_seed: int
    # 进入模型前的训练输入（mixup 之后）与软标签的哈希
    input_digest: str
    label_digest: str
    # 该样本所属批次的起点与批次级种子（按批次保存的随机状态）
    batch_start: int
    bseed: int
    # 该步 optimizer 之后的损失，用于核对训练数值
    loss: float


@dataclass
class RunResult:
    traces: list[SampleTrace] = field(default_factory=list)
    batch_sizes_seen: list[int] = field(default_factory=list)
    oom_events: list[int] = field(default_factory=list)  # 触发 OOM 的批次起点
    final_state_dict: dict | None = None
    final_committed_pos: int = 0

    def index_stream(self) -> list[tuple[int, int]]:
        return [(t.epoch, t.global_pos) for t in self.traces]

    def digest_stream(self) -> list[tuple[str, str]]:
        return [(t.input_digest, t.label_digest) for t in self.traces]


# ---------------------------------------------------------------------------
# 公共训练步骤
# ---------------------------------------------------------------------------


def _train_step(model: TinyModel, opt: torch.optim.Optimizer, env: BatchEnvelope) -> float:
    x = torch.from_numpy(np.asarray(env.x, dtype=np.float64)).double()
    # mixup 后的软标签是类别权重向量 (B, NUM_CLASSES)，与 logits 同形做 MSE
    y = torch.from_numpy(np.asarray(env.y, dtype=np.float64)).double()
    model.double()
    opt.zero_grad()
    logits = model(x)
    loss = ((logits - y) ** 2).mean()
    loss.backward()
    opt.step()
    return float(loss.detach())


def _trace_envelope(env: BatchEnvelope, loss: float) -> list[SampleTrace]:
    rows = []
    for i, s in enumerate(env.samples):
        rows.append(
            SampleTrace(
                epoch=env.epoch,
                global_pos=s.global_pos,
                dataset_index=s.dataset_index,
                aug_seed=s.aug_seed,
                input_digest=tensor_digest(env.x[i]),
                label_digest=tensor_digest(np.asarray(env.y[i])),
                batch_start=env.start_pos,
                bseed=env.batch_seed,
                loss=loss,
            )
        )
    return rows


# ---------------------------------------------------------------------------
# reslice：重切“已预取”的批次（不重新增强）
# ---------------------------------------------------------------------------


def _reslice(envelopes: list[BatchEnvelope], new_size: int) -> list[BatchEnvelope]:
    """把若干未 commit 批次里的已增强样本拆开，按 ``new_size`` 重新组批。

    * 逐样本增强结果（``SampleRecord.augmented`` 与 ``aug_seed``）原样保留 ——
      回退不改变任何样本的增强结果；
    * 批次级 mixup 作废重来：新批次有新的成员构成，用新批次起点派生的
      batch_seed 重新生成，与连续基准在同一位置上的选择完全一致。
    """
    pool: list[SampleRecord] = []
    epoch = envelopes[0].epoch
    for env in envelopes:
        if env.epoch != epoch:
            raise ValueError("reslice 不能跨 epoch 拼接")
        pool.extend(env.samples)
    pool.sort(key=lambda s: s.global_pos)  # 严格维持全局顺序

    out: list[BatchEnvelope] = []
    for i in range(0, len(pool), new_size):
        chunk = pool[i : i + new_size]
        start = chunk[0].global_pos
        end = chunk[-1].global_pos + 1
        bseed = batch_seed(epoch, start)
        x_aug = np.stack([s.augmented for s in chunk], axis=0)
        y_onehot = np.zeros((len(chunk), NUM_CLASSES), dtype=np.float64)
        y_onehot[np.arange(len(chunk)), [s.label for s in chunk]] = 1.0
        x_mix, y_mix = mixup_batch(x_aug, y_onehot, bseed)
        out.append(
            BatchEnvelope(
                epoch=epoch,
                start_pos=start,
                end_pos=end,
                batch_seed=bseed,
                samples=chunk,
                x=x_mix,
                y=y_mix,
            )
        )
    return out


# ---------------------------------------------------------------------------
# 1) 连续运行基准（无预取、无重启）
# ---------------------------------------------------------------------------


def run_ground_truth(
    ckpt: Checkpoint,
    oom: OOMTrigger | None = None,
    model_seed: int = 0,
    max_epochs: int = 1,
) -> RunResult:
    core = ReaderCore(ckpt)
    model = fresh_model(model_seed)
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    result = RunResult()

    epochs_done = 0
    while epochs_done < max_epochs:
        while True:
            env = core.next_batch()
            if env == "epoch_end":
                # 最后一批已 commit，显式滚动 epoch（确定性重建下一 epoch 顺序）
                core.advance_epoch()
                epochs_done += 1
                break
            if oom is not None and oom.matches(env):
                # 基准里的“干净缩批”：同一位置切换批大小，尚未做任何 step，
                # 游标回到已提交位置后按新批大小重新产出这一段样本。
                oom.fired = True
                core.set_batch_size(oom.new_batch_size)
                core.flush_to(core.ckpt.committed_pos)
                result.oom_events.append(env.start_pos)
                continue
            loss = _train_step(model, opt, env)
            result.traces.extend(_trace_envelope(env, loss))
            result.batch_sizes_seen.append(env.size)
            core.commit(env.end_pos)

    result.final_state_dict = {k: v.clone() for k, v in model.state_dict().items()}
    result.final_committed_pos = core.ckpt.committed_pos
    return result


# ---------------------------------------------------------------------------
# 2/3) 真实读取进程 + 预取，OOM 后按 flush / reslice 回退
# ---------------------------------------------------------------------------


def run_with_reader(
    ckpt_path: str,
    strategy: str,
    oom: OOMTrigger | None = None,
    model_seed: int = 0,
    prefetch_batches: int = 4,
    max_epochs: int = 1,
) -> RunResult:
    if strategy not in ("flush", "reslice"):
        raise ValueError("strategy 必须是 'flush' 或 'reslice'")
    ckpt = load_checkpoint(ckpt_path)
    model = fresh_model(model_seed)
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    result = RunResult()

    with ReaderProcess(ckpt_path, prefetch_batches=prefetch_batches) as reader:
        pending: list[BatchEnvelope] = []  # 已取出但尚未 commit 的批次
        epochs_seen = 0
        # 尚未进入本地 pending 的样本数（含 reader 在途 + reader 尚未生产的）。
        # 用它作为 fill 的硬门槛，杜绝 epoch 尾部对空队列的阻塞式 get。
        not_yet_fetched = ckpt.dataset_size

        def fill_pending() -> None:
            """把在途数据补拉到本地，直到凑满预取上限或本 epoch 再无数据。"""
            nonlocal not_yet_fetched
            while not_yet_fetched > 0 and len(pending) < prefetch_batches:
                item = reader.get_batch()
                if not isinstance(item, BatchEnvelope):
                    raise RuntimeError(f"数据队列出现非数据消息: {item!r}")
                pending.append(item)
                not_yet_fetched -= item.size

        while epochs_seen < max_epochs:
            fill_pending()
            if not pending:
                break  # 本 epoch 数据已全部进入训练（epoch_done 时计数归零）

            env = pending[0]

            if oom is not None and oom.matches(env):
                oom.fired = True
                result.oom_events.append(env.start_pos)
                new_size = oom.new_batch_size

                if strategy == "flush":
                    # —— 策略 A：清空预取。未消费批次一律不算训练过 ——
                    # 先杀进程并丢弃所有队列（旧 cmd_q 里可能有尚未处理的命令，
                    # 绝不能让它们在新进程上重放），新进程只从磁盘检查点恢复。
                    reader.restart()
                    pending.clear()
                    # 重启后再发缩批命令；新进程的内存游标已等于检查点的
                    # committed_pos，天然满足 flush 语义，无需再发 flush_to。
                    reader.set_batch_size(new_size)
                    # 读取进程会把新批大小持久化进检查点。
                    ckpt = load_checkpoint(ckpt_path)
                    # 未消费样本全部要重放，按检查点重算待拉取计数。
                    not_yet_fetched = ckpt.dataset_size - ckpt.committed_pos
                else:
                    # —— 策略 B：重切已预取结果，增强结果原样复用 ——
                    reader.set_batch_size(new_size)
                    pending = _reslice(pending, new_size)
                continue

            loss = _train_step(model, opt, env)
            result.traces.extend(_trace_envelope(env, loss))
            result.batch_sizes_seen.append(env.size)

            # 只有 step 成功才记账。先把这一批从本地预取移除，再按严格的
            # 全局顺序同步提交；reader 的 ack 保证检查点落盘后才继续。
            done = pending.pop(0)
            if done.start_pos != env.start_pos:
                raise RuntimeError("内部错误：提交批次与队首不一致")
            ack = reader.commit(done.end_pos)

            if ack.get("epoch_done"):
                # 整个 epoch 的样本都已确认训练完成，显式滚动到下一 epoch。
                reader.advance_epoch()
                ckpt = load_checkpoint(ckpt_path)
                epochs_seen += 1
                not_yet_fetched = ckpt.dataset_size
            else:
                ckpt.committed_pos = done.end_pos

    result.final_state_dict = {k: v.clone() for k, v in model.state_dict().items()}
    result.final_committed_pos = load_checkpoint(ckpt_path).committed_pos
    return result


def compare_streams(name_a: str, a: RunResult, name_b: str, b: RunResult) -> list[str]:
    """逐样本对照两条运行轨迹，返回人类可读的差异列表（空列表 = 完全一致）。"""
    problems: list[str] = []
    if a.index_stream() != b.index_stream():
        problems.append(
            f"样本顺序不一致: {name_a} {len(a.traces)} 条 vs {name_b} {len(b.traces)} 条"
        )
        for i, (ta, tb) in enumerate(zip(a.traces, b.traces)):
            if (ta.epoch, ta.global_pos) != (tb.epoch, tb.global_pos):
                problems.append(
                    f"  首个分歧 @第{i}条: {name_a}={(ta.epoch, ta.global_pos)} "
                    f"{name_b}={(tb.epoch, tb.global_pos)}"
                )
                break
    if a.digest_stream() != b.digest_stream():
        problems.append("逐样本训练输入（mixup 后的 x/y）存在差异")
        for i, (ta, tb) in enumerate(zip(a.traces, b.traces)):
            if (ta.input_digest, ta.label_digest) != (tb.input_digest, tb.label_digest):
                problems.append(
                    f"  首个输入分歧 @第{i}条 pos={ta.global_pos}: "
                    f"{name_a}={ta.input_digest}/{ta.label_digest} "
                    f"{name_b}={tb.input_digest}/{tb.label_digest}"
                )
                break
    if a.batch_sizes_seen != b.batch_sizes_seen:
        problems.append(
            f"批大小轨迹不一致: {name_a}={a.batch_sizes_seen} "
            f"{name_b}={b.batch_sizes_seen}"
        )
    return problems
