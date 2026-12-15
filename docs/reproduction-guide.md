# 第 7 题 · 复现与验证指南

本文档说明如何从上游 `MF-B/tgoskits` 基线应用本交付仓补丁、完成离线检查与 StarryOS `rock-4d` 镜像构建，并构建及运行用户态双进程 NPU 并发压测工具。

## 1. 应用内核补丁与离线检查（WSL2 / Linux）

```bash
# 1. 检出上游基线
git clone https://github.com/MF-B/tgoskits.git
cd tgoskits
git checkout -b feat/rknpu-concurrency 4cfe86690c8cbe62bbd56c91a71d40c9e35adf18

# 2. 应用纯 NPU 并发补丁
git apply --check /path/to/os03-task7-npu-concurrency/patches/tgoskits-task7-rknpu-concurrency.patch
git apply /path/to/os03-task7-npu-concurrency/patches/tgoskits-task7-rknpu-concurrency.patch

# 3. 格式、静态检查与单测
git diff --check 4cfe86690 HEAD
cargo fmt -p rockchip-npu -p ax-driver -p starry-kernel --check
cargo xtask sync-lint --since 4cfe86690
python3 scripts/test/check_posix_bindings.py
python3 scripts/test/check_kernel_tls_modes.py
python3 scripts/test/check_axvisor_control_layers.py

cargo test --offline --locked -p rockchip-npu --lib
cargo test --offline --locked -p ax-driver --features rknpu,host-test --lib rknpu
cargo test --offline --locked -p ax-driver --features rknpu,rockchip-soc,host-test --lib
cargo check --offline --locked -p ax-driver --features rknpu,rockchip-soc --target aarch64-unknown-none-softfloat

cargo xtask test --since 4cfe86690
cargo xtask clippy --since 4cfe86690 --jobs 4
cargo xtask starry build --preset rock-4d
```

> 若需要在无主动散热的 Radxa ROCK 4D 实板上运行高功率 NPU 压测，请先叠加 RK3576 TSADC 温度监控支持（见 `MF-B/tgoskits#13`），并确保外置风道开启且全程采样 `/sys/class/thermal/thermal_zone0..5`。

## 2. 构建与离线校验用户态压测工具

```bash
cd /path/to/os03-task7-npu-concurrency

# 1. 运行 Python/C++ 宿主离线测试套件
python3 tools/npu-concurrency-bench/test_offline.py

# 2. 交叉编译板端工具（AArch64）
cd tools/npu-concurrency-bench
export RKNN_INC=/path/to/rknpu2/runtime/Linux/librknn_api/include
export CXX=aarch64-linux-gnu-g++
bash build.sh
```

## 3. 导出模型与固定输入

```bash
export OS03_NPU_ASSETS_ROOT=./npu-assets
export OS03_MODELS_DIR=/path/to/onnx-and-images
export OS03_RKNN_SDK_DIR=/path/to/rknn-sdk
python3 tools/npu-concurrency-bench/export_models.py
```

板端压测目录编排、公共 `[T0, T1)` 窗口协议与 `run_concurrency_bench.py --collect` 离线聚合方法详见 [tools/npu-concurrency-bench/README.md](../tools/npu-concurrency-bench/README.md)。
