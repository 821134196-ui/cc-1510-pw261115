#!/usr/bin/env python3
"""端到端对照 demo（任务主体验证脚本）。

三种运行，使用同一个很小的本地 MLP、同一份合成数据与同一初始化：

  1. ground-truth —— 连续运行，无预取/无崩溃，在 OOM 点“干净地”缩小批大小。
     它定义正确的样本顺序与逐样本训练输入，作为对照真值。
  2. flush        —— 真实读取进程 + 有界预取；OOM 后**清空预取并重启进程**，
     未 commit 的批次从检查点重放。
  3. reslice      —— 同样的读取进程 + 预取；OOM 后**重切已预取的批次**，
     逐样本增强结果原样复用，只重做批次级 mixup。

随后逐样本核对：样本顺序（epoch, 全局位置）、数据集索引、逐样本增强 seed、
进入模型前的训练输入哈希（mixup 后的 x/y）、每步损失与最终模型权重。

运行（隔离模式，自动补 user site）::

    python3 -I scripts/demo_compare.py
"""

import os
import shutil
import sys
import tempfile

# 隔离模式下补回 user site-packages 与仓库根。
import site

sys.path.insert(0, site.getusersitepackages())
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from restartable_loader.checkpoint import initial_checkpoint  # noqa: E402
from restartable_loader.driver import (  # noqa: E402
    OOMTrigger,
    compare_streams,
    run_ground_truth,
    run_with_reader,
)

DATASET_SIZE = 40
BASE_SEED = 20261207
INIT_BATCH = 8
OOM_POS = 16
SMALL_BATCH = 3
MODEL_SEED = 42
PREFETCH = 4


def _print_header(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def _summarize(tag: str, result) -> None:
    positions = [t.global_pos for t in result.traces]
    print(f"[{tag}]")
    print(f"  样本条数           : {len(result.traces)}")
    print(f"  OOM 触发批次起点   : {result.oom_events or '无'}")
    print(f"  批大小轨迹         : {result.batch_sizes_seen}")
    print(f"  前 12 个全局位置   : {positions[:12]}")
    print(f"  位置是否 0..N-1 有序: {positions == list(range(DATASET_SIZE))}")
    print(f"  数据索引去重数     : {len({t.dataset_index for t in result.traces})}")


def main() -> int:
    workdir = tempfile.mkdtemp(prefix="restartable-demo-")
    try:
        gt_path = os.path.join(workdir, "gt")
        flush_path = os.path.join(workdir, "flush")
        reslice_path = os.path.join(workdir, "reslice")
        os.makedirs(gt_path)
        os.makedirs(flush_path)
        os.makedirs(reslice_path)

        gt_ckpt = initial_checkpoint(
            os.path.join(gt_path, "ckpt.json"),
            DATASET_SIZE,
            BASE_SEED,
            INIT_BATCH,
        )
        initial_checkpoint(
            os.path.join(flush_path, "ckpt.json"),
            DATASET_SIZE,
            BASE_SEED,
            INIT_BATCH,
        )
        initial_checkpoint(
            os.path.join(reslice_path, "ckpt.json"),
            DATASET_SIZE,
            BASE_SEED,
            INIT_BATCH,
        )

        _print_header("1) 连续运行基准（无预取、无崩溃，OOM 点干净缩批）")
        gt = run_ground_truth(
            gt_ckpt,
            OOMTrigger(0, OOM_POS, SMALL_BATCH),
            model_seed=MODEL_SEED,
        )
        _summarize("ground-truth", gt)

        _print_header("2) 策略 A：清空预取 + 读取进程重启")
        flush = run_with_reader(
            os.path.join(flush_path, "ckpt.json"),
            strategy="flush",
            oom=OOMTrigger(0, OOM_POS, SMALL_BATCH),
            model_seed=MODEL_SEED,
            prefetch_batches=PREFETCH,
        )
        _summarize("flush", flush)

        _print_header("3) 策略 B：重切已预取批次（不重新增强）")
        reslice = run_with_reader(
            os.path.join(reslice_path, "ckpt.json"),
            strategy="reslice",
            oom=OOMTrigger(0, OOM_POS, SMALL_BATCH),
            model_seed=MODEL_SEED,
            prefetch_batches=PREFETCH,
        )
        _summarize("reslice", reslice)

        _print_header("4) 逐样本对照（顺序 + 训练输入 + 损失 + 权重）")
        all_ok = True
        for label, other in (("flush", flush), ("reslice", reslice)):
            problems = compare_streams("ground-truth", gt, label, other)
            # 训练数值一致性
            loss_mismatch = [
                i
                for i, (a, b) in enumerate(zip(gt.traces, other.traces))
                if a.loss != b.loss
            ]
            weight_mismatch = [
                k
                for k in gt.final_state_dict
                if not gt.final_state_dict[k].equal(other.final_state_dict[k])
            ]
            if problems or loss_mismatch or weight_mismatch:
                all_ok = False
                print(f"[ {label} ] 不一致")
                for p in problems:
                    print("   -", p)
                if loss_mismatch:
                    print(f"   - 损失分歧样本下标: {loss_mismatch[:5]}")
                if weight_mismatch:
                    print(f"   - 权重分歧张量: {weight_mismatch}")
            else:
                print(f"[ {label} ] 完全一致 ✅")
                print("   - 样本顺序 (epoch, 全局位置) 逐条相等")
                print("   - 逐样本 aug_seed 与数据集索引相等")
                print("   - mixup 后训练输入 x/y 的 SHA256 摘要逐条相等")
                print("   - 每步损失逐位相等，最终模型权重逐张量相等")

        # 额外直接展示：两种回退在 OOM 点之后产出的批次边界一致
        _print_header("5) OOM 后的批次边界与批大小")
        for label, res in (("ground-truth", gt), ("flush", flush), ("reslice", reslice)):
            starts = sorted({t.batch_start for t in res.traces if t.batch_start >= OOM_POS})
            print(f"  {label:12s} OOM 后批次起点: {starts}")

        print("\n" + ("全部对照通过 ✅" if all_ok else "存在不一致 ❌"))
        return 0 if all_ok else 1
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
