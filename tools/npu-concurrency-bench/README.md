# 第 7 题 · RKNN 多模型并发工具

[设计与实现说明](../../docs/design-and-implementation.md) · [RK3576 实板结果](../../docs/p1-results.md)

**安全前提**　下文的板端负载命令仅供 P1 使用。先通过独立复核和目标 StarryOS 无负载连续采温预检，再单独请示。只有用户确认「风道已开启」且能实时监控 `thermal_zone` 才能启动。采样中断、异常升温或降频就停止。没有把压测做成开机自启或定时任务。

## 宿主准备

在 WSL2 的 `workspace/tools/npu-concurrency-bench` 运行。原始日志、构建结果和模型均在 Git 外。`export_models.py` 只在需要重新导出时单独使用。

```bash
export PATH=/opt/aarch64-linux-musl-cross/bin:$PATH
export out=./build
mkdir -p "$out"
TMPDIR=$out python3 -B test_offline.py
bash build.sh
# 复用 P0 已解包的 Ubuntu 交叉工具链，适配仓库自带 glibc Runtime
GNU_ROOT=$out/gnu OUT=$out/glibc bash build.sh
```

- `pair` 是静态协调器。每轮在空目录使用 `pair 毫秒 worker 参数 [-- worker 参数]`。单跑写 A.log，双跑再写 B.log。文件名表示进程槽位，单跑 B 的标签仍是 B，文件是 A.log。标准输出和错误流合并到每个进程的独立文件。协调器自己的输出须保存为 pair.log。重复使用非空目录可能造成记录混淆。
- `rknn_multi_bench` 只需同 ABI 的动态加载器和 Runtime。默认加载 `librknnrt.so`，也可用 `RKNN_RUNTIME` 指定绝对路径。先运行 `rknn_multi_bench --probe-runtime`，应见 `T07_RUNTIME_SYMBOLS_OK`。这只检查加载与符号。默认构建面向 musl，仓库现有库用 glibc 版本。两种程序均不带模型或 Runtime。
- `run_concurrency_bench.py` 在宿主解析回收的目录。板上无需 Python、SSH 或网络。脚本支持 Linux 本机预演，沿用 `--model-a/--input-a/--model-b/--input-b`，配合 `--pair`、`--bin`、`--log-dir`。只有提供两个不同且已验证的 `--big-core-a/--big-core-b` 才加 CPU 绑定组。Linux 预演无法替代目标板诊断。
- 每个工作进程先装载、固定掩码、预热、打开诊断 fd，再发 READY。两路依次初始化，每路限 60 秒。协调器下发同一板端单调时钟的 `[T0,T1)`，提前 100 ms，允许各路最晚在 T0 后 5 ms 开始。超窗收尾限 10 秒。早退、失联、信号、缺日志、迟到均无效。命令行时长范围 10–3600000 ms，只是协议范围。时长按实际温控另定。
- 工作进程接受单输入 UINT8 NHWC，按原生输出类型取回。固定参考以模型、输入和 SDK 版本的 FNV-1a 标识关联，逐输出记录序号、大小、类型、布局、维度和字节哈希。另行保留文件 SHA-256、镜像、Runtime、启动批次、组序、温度、频率可见性和完整命令。不能只凭 SDK 字符串认定环境相同。

## P1 单轮命令模板

先记录本轮版本、启动批次和窗口。以下约定程序、模型、输入在板端同一目录，`D` 为其绝对路径，`MS` 为已确定的测量毫秒数。每条命令单独执行，先检查温度与上一轮状态。路径使用板端实际值。示例不会自动循环。

```sh
W="$D/rknn_multi_bench"
M_A="$D/yolov5s_relu_rk3576.rknn"
I_A="$D/bus_640x640_rgb.bin"
M_B="$D/resnet18_rk3576.rknn"
I_B="$D/space_shuttle_224x224_rgb.bin"
# 仅 V0 首次建立参考。两条命令分别在独立空目录中执行，保留退出码
"$D/pair" "$MS" "$W" --tag A --stats --model "$M_A" --input "$I_A" --core-mask 0 --warmup 5 >pair.log 2>&1
# 下一轮换目录
"$D/pair" "$MS" "$W" --tag B --stats --model "$M_B" --input "$I_B" --core-mask 1 --warmup 5 >pair.log 2>&1
```

宿主回收两个目录后，在 Git 外处理，`S` 为宿主脚本绝对路径。两路分别至少有两个窗口内有效样本且预热与整个窗口稳定才写出新文件。已有参考禁止覆盖。重复单跑核实稳定性。将输出的两串值原样带回板端，分别赋给 `RA`、`RB`。

```bash
python3 -B "$S" --version v0 --collect ref_A ref_B --write-refs refs.json \
  --out-md ref.md --out-json ref.json
python3 -c 'import json; d=json.load(open("refs.json")); print(d["A"]["reference"]); print(d["B"]["reference"])'
```

双路异核正确性轮使用同一份参考。使用相同的写法删除第二个命令或第一个命令和分隔符即可单跑。B 的掩码换成 0 得到同核对照。CPU 组要为每路加对应的 `--cpu-core` 并核实读回。完整矩阵见下表。

```sh
"$D/pair" "$MS" \
  "$W" --tag A --stats --model "$M_A" --input "$I_A" --core-mask 0 --warmup 5 --reference "$RA" -- \
  "$W" --tag B --stats --model "$M_B" --input "$I_B" --core-mask 1 --warmup 5 --reference "$RB" >pair.log 2>&1
```

| 宿主 `--group` | 进程与 NPU 核 | CPU |
|---|---|---|
| solo_A / solo_B / solo_B0 | A@0 / B@1 / B@0 分别单跑 | 不绑 |
| concurrent_unpinned / concurrent_same | A@0 + B@1 / A@0 + B@0 | 不绑 |
| solo_A_pinned / solo_B_pinned | A@0 / B@1 分别单跑 | 各自已核实的大核 |
| concurrent_pinned | A@0 + B@1 | 两路分别与其绑定单跑一致 |

同条件下两路均有成功帧且全部校验一致后，性能轮才将两个 `--reference 值` 都替换为 `--no-verify`。这仍检查每个输出、获取和释放。诊断轮在正确性参数上加 `--profile`。这三种模式严禁混算。脚本不独立批准性能轮。

```bash
python3 -B "$S" --version v2 --refs refs.json --group concurrent_unpinned \
  --collect v2_boot1_ab_verify_1 v2_boot1_ab_verify_2 v2_boot1_ab_verify_3 \
  --out-md v2_boot1_ab_verify.md --out-json v2_boot1_ab_verify.json
```

两版使用相同组名、参考、预热和时长，绑定组另传 `--big-core-a N --big-core-b M`。当前输出逐轮保留，按启动批次与模式分别汇总中位数和范围。先看每路，再看总和。未做控制变量实验时只解释整体差异。

## 如何判读结果

- 最终以宿主采集结果为准。协调器退出 0 只代表子进程返回零。采集按 `INVALID`、`MISMATCH`、`MEASURED_WITH_ERRORS`、`PASS` 的顺序判定，只有全 PASS 时退出 0。失败目录与原始返回码必须保留。无效轮不参与对比。初始化、预热或固定参考在预热期间失败，未建立窗口，判 INVALID。
- `attempted = iters + errors`。iters 是完整 API 调用成功数，包含超窗和校验失败。有效 FPS 只计窗口内完成且通过本轮检查的 valid 帧。P95 在线性插值前使用所有成功调用样本，包含超窗帧。late_ns、error_ns 单列耗时总和，无成功样本的 P95 写 N/A。错误分阶段保留计数及首次 rc、errno。校验异常记首帧与输出编号，日志以 tag 关联模型。
- `--stats` 只针对两版诊断镜像。独立打开 `/dev/dri/card1`，需要 CAP_SYS_RAWIO，使用精确命令 `_IOR('N',0x71,uint64_t[29])`。同一进程只允许一个监测 fd。预热后读零快照进行注册，测量结束、进程销毁前再读并关闭。末尾收尾计入驱动统计。诊断有额外开销，两版对称使用。未注册时不建立计数表项。
- s0–9 按布局、描述符查询、提交、GEM/动作、清理各记录调用数和 Busy 数。清理按执行重试的进程计，不能据此推断原所有者，未注册进程没有全局统计。s10–15 为提交成功、成功掩码按位或、排队次数、排队总 ns、返回 TimedOut、返回 Quarantined。s16–20 为提交 ioctl 次数、成功、EBUSY、EEXIST、ETIMEDOUT。s21–23 为排队超时、触发恢复的故障数及其请求掩码按位或。s24–28 为解码后、归一化前的 flags 按位或、请求掩码按位或、最小与最大 timeout（ms）、已解码请求数。V0 的 s12、s13、s21–23 必须先验证为零，再转为 null。任一层均不得与另一层相加。掩码或、租约峰值与 `hw_elapse_time` 无法证明硬件同时运行。

## 采集器如何处理矛盾与重试

- JSON 的 `workers[].stage_errors` 按 set、run、get、release、perf 保存 count、first_rc 和 first_errno。前四项与 errors 对账，每类首次 errno 至少能在对应桶找到一次。perf 只与 profile 的 perf_query_err 对账，可选查询失败单独展示。缺项、重项、未知阶段、零次失败或成功 rc 均判 INVALID。
- 每次驱动提交都先经过一次成功的布局调用。提交成功数不小于 ioctl 成功数，成功后回写仍可能失败。已归类的 ioctl 拒绝与驱动成功不能落在同一次调用。查询可能多次，帧和 ioctl 不要求一一对应。
- 主表按进程和合计分别列 Layout、Lookup、Submit 的 Busy/调用数，Chain 为这三列的分子、分母分别相加。它计驱动调用，不能解释成拒绝帧数。GEM/动作与 Cleanup 各自单列。排队成功不算 Busy。
- 正式窗口内只要提交链出现 Busy、驱动提交未全部成功或提交 ioctl 未全部成功，即使 Runtime 重试成功也至少判 MEASURED_WITH_ERRORS。保留有效帧与实测 FPS，禁止写 V0 参考。独立清理事件无法归因于当轮请求，需另查资源回归。
