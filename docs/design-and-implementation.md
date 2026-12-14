# 第 7 题 · RK3576 NPU 按核心并发调度设计与实现说明

本文档说明基于 `MF-B/tgoskits` (`rk3576/integration@62ecd8516`) 完成的 RK3576 / RK3588 NPU 多模型多进程并发驱动改造，对应补丁 `patches/tgoskits-task7-rknpu-concurrency.patch`（共修改 6 个文件，不修改 `Cargo.toml` / `Cargo.lock`）。

## 1. 改造范围

| 文件 | 职责与核心改动 |
|---|---|
| `drivers/ax-driver/src/rknpu.rs` | 四域拆分（`rdrive` 句柄壳、`GemPool`、`CoreScheduler`、原子遥测）、按核心掩码调度与排队超时、终端故障隔离（`DeviceState::Quarantined`）与 4 路复位线遏制保护、确定性故障注入单测 |
| `drivers/npu/rockchip-npu/src/lib.rs` | 导出一级/二级核心掩码、调度/复位与统计常量 |
| `drivers/npu/rockchip-npu/src/ioctrl.rs` | 拆分作业布局校验与硬件发射路径，支持多核独立发射、局部发射失败回滚以及跨核互不阻塞轮询 |
| `drivers/npu/rockchip-npu/src/data/mod.rs` | 并发提交与异常状态结构支持 |
| `drivers/npu/rockchip-npu/src/registers/mod.rs` | 精确标记硬件任务分块启动点边界 |
| `os/StarryOS/kernel/src/pseudofs/dev/card1.rs` | 修复 `Error::Busy -> VfsError::ResourceBusy` 映射与错误码透传；保留 128 MiB 单次分配上限、`mmap`/PRIME/`dup` 与跨进程独立记账回收；新增只读进程级统计 ioctl（`READ_NPU_STATS = 0x80e8_4e71`） |

## 2. 核心设计

### 2.1 四域锁拆分与按核心并发调度
- **基线瓶颈**：原实现使用 `rdrive` 全局 `DeviceGuard` 锁保护整个 RKNPU 设备，任意时刻仅允许一个任务持锁完成 `Layout` / `Lookup` / `Submit` / 轮询与 `GemPool` 操作，双进程绑不同核（`CORE 0` 与 `CORE 1`）并发时抢锁失败直接返回 `Busy`。
- **按核调度（`CoreScheduler`）**：
  - 将原全局互斥拆分为轻量 `rdrive` 句柄壳、独立 `GemPool` 锁、动态 2/3 核 `CoreScheduler` 与原子遥测计数。
  - 各进程通过 `Arc<RknpuRuntime>` 与独立打开的 `/dev/dri/card1` 文件句柄操作，申请核心掩码时仅对目标核位图（`CORE 0 = 0x1`、`CORE 1 = 0x2`、`CORE 2 = 0x4`）独占；异核请求互不阻塞，同核争用进入排队等待并受请求自身的超时预算约束（`NONBLOCK` 在无法立即获核时直接返回 `Busy`）。

### 2.2 故障屏障与终端隔离（`recover_fault`）
- 在多进程并发场景下，若任一作业在启动后发生异常、部分分块启动失败或硬件超时且无法确认硬件 DMA 已完全停机，继续复用设备或放行新作业存在内存越界风险。
- `recover_fault` 在持有 `CoreScheduler` 调度锁的临界区内原子将设备状态切换至 **`DeviceState::Quarantined`**（对当前运行时实例为终态隔离，后续提交、GEM 销毁与重复恢复均返回 `Error::Quarantined` / `EIO`，防止不安全提前复用 DMA 缓冲区）。
- 仅当当前租约独占设备（`sched.busy_mask == lease.acquired_mask`）且 RK3576 的 4 路复位线名称与 ID 校验完整时，才在锁外执行一次尽力遏制性脉冲复位；若仍有其他核租约活跃，则跳过共享复位并记录 `shared_reset_skips`，避免打断peer 核在途任务。

### 2.3 错误透传与只读观测
- `card1.rs` 将 `rknpu::Error::Busy` 准确映射为 `VfsError::ResourceBusy`（`EBUSY`），不再吞掉布局/提交阶段的驱动拒绝。
- 新增只读私有诊断 ioctl `READ_NPU_STATS`（`0x80e8_4e71`，29 项 `u64` 计数），按进程 PID 记录 `layout`/`lookup`/`submit`/`gem`/`cleanup` 的调用与 Busy 次数、排队次数与等待纳秒数、超时/隔离计数及 `ioctl` 返回分布。
