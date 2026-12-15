# os03-task7-npu-concurrency

**项目三（第二阶段 · 第 7 题）：验证并改进 StarryOS RK3576 NPU 多模型并发** 对外公开交付仓。

- 关联上游：`MF-B/tgoskits#42`（并发调度 Issue） · `MF-B/tgoskits#43`（并发改造 PR，已基于最新 `rk3576/integration@4cfe86690` 回归） · `MF-B/tgoskits#12` / `#13`（RK3576 TSADC 温度监控前置安全条件，已合入）
- 上游源码基准：`MF-B/tgoskits` (`rk3576/integration@4cfe86690c8cbe62bbd56c91a71d40c9e35adf18`；实板对照采样基准为 `62ecd851684228c990bfbb2d05ba9d8dbf5b7cb7`)
- 原始测试数据归档：[Release `v1.0-rock4d-r1` (`rock4d-runs-r1.tar.gz`)](https://github.com/aurasuisui/os03-task7-npu-concurrency/releases/tag/v1.0-rock4d-r1)（含 84 轮原始日志、28 组摘要与 440 文件 `SHA256SUMS`）

## 核心成果（Radxa ROCK 4D / RK3576 实板对照）

在 RK3576 双核 NPU 上，两独立进程分别运行 `yolov5s_relu`（`CORE 0`）与 `resnet18`（`CORE 1`），外置风道下全程 `25.0–38.8 °C`，每组 3 轮 × 5 秒公共窗口（`--warmup 5`）：

| 场景 | 基线 V0 状态 / A / B / 合计 FPS | 改造 V2 状态 / A / B / 合计 FPS | 收益与驱动变化 |
|---|---|---|---|
| 不绑核并发 (`perf`) | `MEASURED_WITH_ERRORS` · `3.60 / 110.40 / 113.40` | `PASS` · `44.00 / 252.00 /` **`301.00`** (`292.8–302.4`) | **2.65×**（A **12.22×**），归一化 **1.908×**；Busy `75.9k–78.0k -> 0` |
| 绑大核并发 (`CPU 4/5`, `perf`) | `MEASURED_WITH_ERRORS` · `3.80 / 103.80 / 107.60` | `PASS` · `48.60 / 259.00 /` **`307.60`** (`307.2–308.0`) | **2.86×**（A **12.79×**），归一化 **1.896×**；Busy `92.3k–109.8k -> 0` |
| 同核 vs 异核 (`verify`, 不绑核) | — | `197.40 -> 278.80 FPS` | **+41.2%**，排队 `qA=450–457 / qB=410–418 -> 0`，B P95 `17.04 -> 4.14 ms` |

- V2 全矩阵 **14 组（42 轮：单跑 9 组 27 轮 + 并发 5 组 15 轮）100% `PASS`**，`0` 错误、`0` 逐帧失配、`0` 驱动 Busy。
- 双版 `rock4d-resources` 回归均输出 `STARRY_RKNPU_RESOURCES_OK`（退出码 `0`）。

## 仓库结构

- `patches/tgoskits-task7-rknpu-concurrency.patch`：面向 `MF-B/tgoskits@62ecd8516` 的纯 NPU 并发补丁（6 个核心文件，不含温控与构建文件修改）
- `tools/npu-concurrency-bench/`：双进程板端协调器 `pair.cpp`、逐帧校验/性能工作进程 `rknn_multi_bench.cpp`、宿主聚合脚本 `run_concurrency_bench.py`、模型导出脚本 `export_models.py` 与离线测试套件 `test_offline.py`
- `docs/design-and-implementation.md`：四域拆分、按核调度、终端故障隔离与只读诊断 ioctl 设计说明
- `docs/p1-results.md`：14 组 84 轮 ROCK 4D 实板对照、资源回归与结论边界完整报告
- `docs/reproduction-guide.md`：补丁应用、离线 CI、构建与压测复现步骤

## 快速校验

```bash
python3 tools/npu-concurrency-bench/test_offline.py
```
