"""端到端与单元测试：对照连续运行，逐样本核对顺序与训练输入。

运行：``python -m pytest tests/ -v``（也可直接 ``python tests/test_restartable.py``）
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from restartable_loader.checkpoint import (  # noqa: E402
    Checkpoint,
    initial_checkpoint,
    load_checkpoint,
)
from restartable_loader.dataset import (  # noqa: E402
    augment_sample,
    mixup_batch,
    raw_sample,
    tensor_digest,
)
from restartable_loader.driver import (  # noqa: E402
    OOMTrigger,
    RunResult,
    compare_streams,
    run_ground_truth,
    run_with_reader,
)
from restartable_loader.reader import ReaderCore, ReaderProcess  # noqa: E402
from restartable_loader.seeds import augment_seed, batch_seed  # noqa: E402

DATASET_SIZE = 40
BASE_SEED = 20261207
INIT_BATCH = 8
OOM_POS = 16
SMALL_BATCH = 3
MODEL_SEED = 42


def _fresh_ckpt(tmp_path, name, batch_size=INIT_BATCH):
    path = os.path.join(str(tmp_path), name, "ckpt.json")
    return path, initial_checkpoint(path, DATASET_SIZE, BASE_SEED, batch_size)


# ---------------------------------------------------------------------------
# 1. 随机状态归属的基础性质
# ---------------------------------------------------------------------------


def test_augment_seed_is_per_sample_and_stable():
    """同样本 key -> 同种子；不同样本 key -> 不同种子；与调用方全局 RNG 无关。"""
    s1 = augment_seed(0, 5)
    s2 = augment_seed(0, 5)
    assert s1 == s2
    assert augment_seed(0, 6) != s1
    assert augment_seed(1, 5) != s1  # 不同 epoch 的同位置也是不同增强

    # 调用方全局 numpy RNG 被搅动后，keyed 增强结果必须不变。
    x0, _ = raw_sample(7)
    before = augment_sample(x0, s1).copy()
    np.random.seed(0)
    _ = np.random.random(1000)
    after = augment_sample(x0, s1)
    np.testing.assert_array_equal(before, after)


def test_batch_seed_depends_on_batch_start_only():
    """批次级随机状态绑定批次起点；重切后新起点拿到的是基准同款种子。"""
    assert batch_seed(0, 16) == batch_seed(0, 16)
    assert batch_seed(0, 16) != batch_seed(0, 19)
    rng = np.random.default_rng(batch_seed(0, 16))
    lam_a = rng.beta(0.2, 0.2)
    lam_b = np.random.default_rng(batch_seed(0, 16)).beta(0.2, 0.2)
    assert lam_a == lam_b


def test_mixup_is_reproducible_from_seed():
    x = np.random.default_rng(0).normal(size=(5, 6))
    y = np.arange(5).astype(float)
    x1, y1 = mixup_batch(x, y, batch_seed(0, 0))
    x2, y2 = mixup_batch(x, y, batch_seed(0, 0))
    np.testing.assert_array_equal(x1, x2)
    np.testing.assert_array_equal(y1, y2)


# ---------------------------------------------------------------------------
# 2. 纯逻辑 ReaderCore：flush 语义与提交不变量
# ---------------------------------------------------------------------------


def test_reader_core_flush_replays_prefetch_with_identical_augmentation(tmp_path):
    _, ckpt = _fresh_ckpt(tmp_path, "core-flush")
    core = ReaderCore(ckpt)

    first = core.next_batch()
    second = core.next_batch()  # 预取但不 commit
    pre_flush_digests = [tensor_digest(s.augmented) for s in first.samples]
    pre_flush_digests += [tensor_digest(s.augmented) for s in second.samples]

    core.flush_to(0)  # 未 commit 的预取全部作废
    replayed = [core.next_batch() for _ in range(2)]
    post_digests = [
        tensor_digest(s.augmented) for env in replayed for s in env.samples
    ]
    assert pre_flush_digests == post_digests  # 重放的增强结果逐位相同
    assert core.ckpt.committed_pos == 0  # 预取从未被当成已训练


def test_commit_advances_only_after_step_and_flush_cannot_jump(tmp_path):
    _, ckpt = _fresh_ckpt(tmp_path, "core-commit")
    core = ReaderCore(ckpt)
    env = core.next_batch()
    with pytest.raises(ValueError):
        core.commit(0)  # 不允许原地/回退提交
    with pytest.raises(ValueError):
        core.commit(DATASET_SIZE + 1)  # 不允许越过 epoch 末尾
    core.commit(env.end_pos)
    assert core.ckpt.committed_pos == env.end_pos
    with pytest.raises(ValueError):
        core.flush_to(0)  # 已提交位置不能回退
    core.flush_to(env.end_pos)  # 对齐到已提交位置是允许的（无操作语义）


def test_epoch_rollover_generates_deterministic_next_order(tmp_path):
    _, ckpt = _fresh_ckpt(tmp_path, "core-epoch")
    core = ReaderCore(ckpt)
    order_epoch0 = list(ckpt.order)
    while True:
        env = core.next_batch()
        if env == "epoch_end":
            break
        core.commit(env.end_pos)
    # 提交完最后一批后停在 epoch 末尾，尚未滚动
    assert core.ckpt.committed_pos == DATASET_SIZE
    assert core.ckpt.epoch == 0
    core.advance_epoch()  # 显式滚动
    assert core.ckpt.epoch == 1 and core.ckpt.committed_pos == 0
    # 下一 epoch 顺序与 epoch 0 不同，但可由采样器确定性重建
    assert list(core.ckpt.order) != order_epoch0
    from restartable_loader.sampler import OrderedSampler

    rebuilt = OrderedSampler(DATASET_SIZE, BASE_SEED).epoch_order(1).tolist()
    assert list(core.ckpt.order) == rebuilt
    # 滚动后立刻能产出下一 epoch 的第一批
    nxt = core.next_batch()
    assert nxt != "epoch_end" and nxt.start_pos == 0 and nxt.epoch == 1


# ---------------------------------------------------------------------------
# 3. 真实读取进程：崩溃重启后增强不变 + 检查点不冒领
# ---------------------------------------------------------------------------


def test_reader_process_restart_replays_uncommitted_prefetch(tmp_path):
    path, _ = _fresh_ckpt(tmp_path, "restart", batch_size=4)
    reader = ReaderProcess(path, prefetch_batches=3).start()
    try:
        e1 = reader.get_batch()
        e2 = reader.get_batch()
        e3 = reader.get_batch()  # 三批都只预取，不 commit
        digests_before = [
            tensor_digest(s.augmented) for e in (e1, e2, e3) for s in e.samples
        ]

        reader.restart()  # 硬重启：进程被杀、队列丢弃，只靠检查点恢复
        r1 = reader.get_batch()
        r2 = reader.get_batch()
        r3 = reader.get_batch()
        digests_after = [
            tensor_digest(s.augmented) for e in (r1, r2, r3) for s in e.samples
        ]
        assert digests_before == digests_after
        assert load_checkpoint(path).committed_pos == 0
    finally:
        reader.stop()


def test_checkpoint_only_advances_on_commit_signal(tmp_path):
    path, _ = _fresh_ckpt(tmp_path, "commit", batch_size=4)
    reader = ReaderProcess(path, prefetch_batches=2).start()
    try:
        e1 = reader.get_batch()
        e2 = reader.get_batch()  # 队列里还有预取
        assert load_checkpoint(path).committed_pos == 0
        reader.commit(e1.end_pos)
        # 轮询等待读取进程落盘
        for _ in range(100):
            if load_checkpoint(path).committed_pos == e1.end_pos:
                break
            import time

            time.sleep(0.02)
        assert load_checkpoint(path).committed_pos == e1.end_pos
        # e2 已预取但未 commit，绝不能出现在检查点里
        assert load_checkpoint(path).committed_pos < e2.end_pos
    finally:
        reader.stop()


# ---------------------------------------------------------------------------
# 4. 三方对照：连续基准 vs flush（清空预取）vs reslice（重切已预取）
# ---------------------------------------------------------------------------


def _assert_matches_ground_truth(gt: RunResult, other: RunResult, label: str):
    problems = compare_streams("ground_truth", gt, label, other)
    assert not problems, "\n".join(problems)
    # 训练数值与最终权重也必须一致（同样的输入流 + 同样的初始化/优化器）
    assert other.oom_events == gt.oom_events
    assert len(other.traces) == len(gt.traces)
    for ta, tb in zip(gt.traces, other.traces):
        assert ta.loss == pytest.approx(tb.loss, rel=1e-12, abs=1e-12), (
            f"{label} loss 分歧 @pos={ta.global_pos}"
        )
    for k in gt.final_state_dict:
        torch.testing.assert_close(
            other.final_state_dict[k],
            gt.final_state_dict[k],
            rtol=0,
            atol=0,
            msg=lambda m: f"{label} 权重分歧 {k}: {m}",
        )


def test_flush_and_reslice_match_continuous_run(tmp_path):
    # 基准：无预取、无崩溃，在 OOM_POS 干净缩批
    gt_path, gt_ckpt = _fresh_ckpt(tmp_path, "gt")
    gt = run_ground_truth(
        gt_ckpt, OOMTrigger(0, OOM_POS, SMALL_BATCH), model_seed=MODEL_SEED
    )

    # 策略 A：真实读取进程 + 预取 + 进程重启，清空预取重放
    flush_path, _ = _fresh_ckpt(tmp_path, "flush")
    flush = run_with_reader(
        flush_path,
        strategy="flush",
        oom=OOMTrigger(0, OOM_POS, SMALL_BATCH),
        model_seed=MODEL_SEED,
        prefetch_batches=4,
    )

    # 策略 B：真实读取进程 + 预取，重切已预取批次（不重新增强）
    reslice_path, _ = _fresh_ckpt(tmp_path, "reslice")
    reslice = run_with_reader(
        reslice_path,
        strategy="reslice",
        oom=OOMTrigger(0, OOM_POS, SMALL_BATCH),
        model_seed=MODEL_SEED,
        prefetch_batches=4,
    )

    _assert_matches_ground_truth(gt, flush, "flush")
    _assert_matches_ground_truth(gt, reslice, "reslice")

    # 额外的结构性断言：OOM 后批大小确实缩小，且覆盖了全部样本一次
    assert flush.batch_sizes_seen[0] == INIT_BATCH
    assert reslice.batch_sizes_seen[-1] == SMALL_BATCH
    positions = sorted(t.global_pos for t in gt.traces)
    assert positions == list(range(DATASET_SIZE))
    assert len({(t.epoch, t.global_pos) for t in gt.traces}) == DATASET_SIZE


def test_reslice_does_not_reaugment_samples(tmp_path):
    """重切路径必须复用旧批里的增强结果，而不是重新跑增强。"""
    path, ckpt = _fresh_ckpt(tmp_path, "no-reaug", batch_size=INIT_BATCH)
    core = ReaderCore(ckpt)
    old_batches = [core.next_batch(), core.next_batch(), core.next_batch()]
    old_records = {
        s.global_pos: (s.aug_seed, tensor_digest(s.augmented))
        for env in old_batches
        for s in env.samples
    }

    from restartable_loader.driver import _reslice

    new_batches = _reslice(old_batches, SMALL_BATCH)
    new_records = {
        s.global_pos: (s.aug_seed, tensor_digest(s.augmented))
        for env in new_batches
        for s in env.samples
    }
    assert old_records == new_records  # 逐样本 aug_seed 与增强张量完全相同
    # 但批次级 mixup 重新生成：覆盖 OOM_POS 的新批次种子与旧批不同
    old_starts = {env.start_pos for env in old_batches}
    new_starts = {env.start_pos for env in new_batches}
    assert old_starts != new_starts


def test_no_oom_runs_are_identical_across_process_boundary(tmp_path):
    """没有 OOM 时，多进程预取 run 与单进程基准也必须逐样本一致。"""
    gt_path, gt_ckpt = _fresh_ckpt(tmp_path, "plain-gt", batch_size=5)
    gt = run_ground_truth(gt_ckpt, oom=None, model_seed=MODEL_SEED)
    mp_path, _ = _fresh_ckpt(tmp_path, "plain-mp", batch_size=5)
    mp_run = run_with_reader(
        mp_path, strategy="flush", oom=None, model_seed=MODEL_SEED, prefetch_batches=3
    )
    _assert_matches_ground_truth(gt, mp_run, "multiprocess")


def test_multi_epoch_streams_match_with_oom(tmp_path):
    """跨两个 epoch、且第二个 epoch 中途 OOM 缩批，三条 run 仍逐样本一致。"""
    gt_path, gt_ckpt = _fresh_ckpt(tmp_path, "multi-gt", batch_size=8)
    gt = run_ground_truth(
        gt_ckpt,
        OOMTrigger(1, OOM_POS, SMALL_BATCH),  # 在 epoch 1 触发
        model_seed=MODEL_SEED,
        max_epochs=2,
    )
    for strat in ("flush", "reslice"):
        path, _ = _fresh_ckpt(tmp_path, f"multi-{strat}", batch_size=8)
        run = run_with_reader(
            path,
            strategy=strat,
            oom=OOMTrigger(1, OOM_POS, SMALL_BATCH),
            model_seed=MODEL_SEED,
            prefetch_batches=4,
            max_epochs=2,
        )
        _assert_matches_ground_truth(gt, run, strat)

    # 结构断言：每个 epoch 的每个全局位置恰好出现一次；shuffle 差异体现在
    # 全局位置 -> 数据集索引的映射随 epoch 不同（位置序列本身都是 0..N-1）。
    per_epoch_pos = {0: [], 1: []}
    per_epoch_idx = {0: [], 1: []}
    for t in gt.traces:
        per_epoch_pos[t.epoch].append(t.global_pos)
        per_epoch_idx[t.epoch].append(t.dataset_index)
    for ep in (0, 1):
        assert sorted(per_epoch_pos[ep]) == list(range(DATASET_SIZE))
    assert per_epoch_idx[0] != per_epoch_idx[1]  # 不同 epoch 的 shuffle 顺序不同
    # 但两个 epoch 访问的数据集索引集合相同（同样的数据，不同顺序）
    assert sorted(per_epoch_idx[0]) == sorted(per_epoch_idx[1])


def test_flush_restart_after_some_commits_replays_exact_suffix(tmp_path):
    """提交若干批后硬重启：已提交的不重复，未提交的从检查点原位重放且增强不变。"""
    path, _ = _fresh_ckpt(tmp_path, "suffix", batch_size=4)
    reader = ReaderProcess(path, prefetch_batches=3).start()
    try:
        first = reader.get_batch()
        second = reader.get_batch()
        third = reader.get_batch()
        # 只提交第一批，后两批处于“已预取未训练”状态
        ack = reader.commit(first.end_pos)
        assert ack["committed_pos"] == first.end_pos
        suffix_before = [
            (s.global_pos, tensor_digest(s.augmented))
            for env in (second, third)
            for s in env.samples
        ]

        reader.restart()  # 模拟崩溃，仅靠检查点恢复
        replayed = []
        for _ in range(2):
            env = reader.get_batch()
            replayed += [
                (s.global_pos, tensor_digest(s.augmented)) for s in env.samples
            ]
        # 重放的恰好是未提交后缀，且逐样本增强逐位相同
        assert replayed == suffix_before
        # 已提交的第一批不在重放内容里
        assert first.samples[0].global_pos not in [g for g, _ in replayed]
        assert load_checkpoint(path).committed_pos == first.end_pos
    finally:
        reader.stop()


def test_reslice_preserves_global_order_across_boundary(tmp_path):
    """重切后批次边界改变，但样本全局顺序与连续基准完全一致。"""
    path, ckpt = _fresh_ckpt(tmp_path, "reslice-order", batch_size=INIT_BATCH)
    core = ReaderCore(ckpt)
    old = [core.next_batch() for _ in range(3)]
    new = __import__(
        "restartable_loader.driver", fromlist=["_reslice"]
    )._reslice(old, SMALL_BATCH)
    got = [s.global_pos for env in new for s in env.samples]
    # 重切只改变分组，不改变顺序、不丢不重
    assert got == sorted(got)
    assert got == [s.global_pos for env in old for s in env.samples]
