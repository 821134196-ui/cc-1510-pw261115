# 可重启数据读取进程 + OOM 临时缩批

一个自包含的参考实现：训练驱动在内存不足（OOM）时临时缩小批大小，读取进程
可独立崩溃/重启；**未消费的预取不会被记成已训练，回退也不会改变任何样本的
随机增强结果**。

## 1. 随机状态按什么粒度保存

核心原则：**不依赖易失的进程级全局 RNG 流**，所有随机性都由稳定身份
（epoch、样本/批次的全局位置、用途标签）经 splitmix64 确定性派生
（见 `restartable_loader/seeds.py`）。任意进程、任意重启次数，同一身份
得到同一种子。

| 随机状态 | 粒度 | 身份 key | 存在哪里 | 为什么 |
|---|---|---|---|---|
| 几何/光度等逐样本增强 | **按样本** | `(epoch, 样本全局位置)` | 随 `SampleRecord` 携带的 `aug_seed` | 增强是样本固有属性，回退/重切/重启后同一样本必须得到同一结果 |
| mixup 等跨样本融合 | **按批次** | `(epoch, 批次起点全局位置)` | `BatchEnvelope.batch_seed` | 只在组批瞬间有意义；缩批后成员变化，必须用新批次起点重新派生，不能复用旧批 RNG |
| shuffle 排列 | **流/检查点级** | `(base_seed, epoch)` | 检查点里的 `order` + `committed_pos` | 描述整个 epoch 的访问顺序，是恢复一致性的根 |

关键区分：**逐样本状态跟着样本走，按批次状态只在组批时存活、随批次边界重算**。
`reslice`（重切已预取）因此能原样复用每条样本的增强张量，只重做 mixup。

## 2. 两套游标签账（防止“预取被冒领为已训练”）

`ReaderCore` 严格区分两个游标（`reader.py`）：

- `cursor`（生产游标）：下一条要**产出**的样本位置，只随生产单调前进，
  预取让它领先 `committed_pos`；只有 flush/重启能回退。
- `committed_pos`（确认游标）：已确认**训练完成**的位置，只在驱动
  optimizer step 成功后，通过同步 `commit` 命令推进并原子落盘。

铁律：**只有 step 成功才 commit**。OOM 发生在 step 之前，所以触发 OOM 的
整批及其预取都不算训练过。检查点（`checkpoint.py`，临时文件 + `os.replace`
原子写）永远不反映未确认的预取。

## 3. 两种 OOM 回退策略

- **flush（清空预取）**：杀死读取进程、丢弃全部队列，重启后只从磁盘检查点
  恢复。`cursor` 自然回到 `committed_pos`，未确认样本从该位置用相同
  `aug_seed` 逐位重放。
- **reslice（重切已预取）**：不重启、不重新增强，把手里已增强的
  `SampleRecord` 拆开按新批大小重组（`driver._reslice`），逐样本
  `aug_seed` 与增强张量原样保留，仅用新批次起点的 `batch_seed` 重做 mixup。

两者产出的样本顺序与逐样本训练输入，都与“连续运行基准”逐位一致。

## 4. 进程协议与防死锁

读取进程（`multiprocessing`，默认 spawn）通过三条队列通信：

- `cmd_q`：驱动→读取进程的命令（commit / advance_epoch / flush_to /
  set_batch_size / stop），FIFO；
- `data_q`：**有界**数据队列，容量即预取批数，提供背压；
- `ack_q`：控制回执独立成队。同步命令“发命令—等 ack”，保证检查点落盘后
  驱动才继续；epoch 完成通过 commit ack 的 `epoch_done` 标志回传，
  **不放进数据队列**（否则会被有界背压延迟，造成控制信号错位）。

读取进程在 `data_q` 写满时用短超时重试、间隙排空 `cmd_q`（`offer()`），
因此有界背压不会演变成“reader 卡在写数据、驱动卡在等 ack”的环死锁；
命令一律就地处理，绝不取出再放回（那会破坏 FIFO）。

## 5. 目录结构

```
restartable_loader/
  seeds.py       keyed-seed（splitmix64），三类随机身份的种子派生
  dataset.py     确定性合成数据、逐样本增强、按批次 mixup
  sampler.py     epoch 级 shuffle（可由 base_seed+epoch 重建）
  checkpoint.py  原子检查点（只存已确认进度）
  reader.py      ReaderCore（纯逻辑）+ ReaderProcess（独立进程/预取/重启）
  driver.py      TinyModel、OOMTrigger、flush/reslice、连续基准、逐样本对照
tests/           14 个 pytest 用例（单元 + 进程重启 + 三方逐样本对照 + 多 epoch）
scripts/demo_compare.py  端到端对照 demo
```

## 6. 运行

本机 numpy/torch/pytest 装在 user site，且推荐用 `python -I` 隔离模式运行
（避免当前目录的同名模块被误导入）。仓库已自带引导：

```bash
# 端到端对照（连续基准 vs flush vs reslice，逐样本核对顺序与训练输入）
python3 -I scripts/demo_compare.py

# 完整测试
python3 -I tests/run_pytest.py -v
```

依赖：Python 3.11、numpy、torch(CPU)、pytest。
