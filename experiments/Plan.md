# KVReady 一期实验计划

## 要回答的问题

1. 相同到达率下，并发、容量与工具时长分布如何影响多轮 TTFT、TPOT、吞吐和排队？
2. 同一批请求中，分片在 CacheStore 的 DRAM 从 Ready 到失效能连续使用多久？

客户端不插入额外探测请求。固定等待组的非末轮一律等 8 秒。Gamma 组从原始拟合分布抽样，等待期间会话继续占用名额。旧实验按回访命中率积分得到的数值与这次的连续驻留时间分别保留。

## 版本与构建

| 项目 | 选择 |
|---|---|
| AgentSim | jxrjxrjxr/AgentSim，main |
| UCM | jxrjxrjxr/unified-cache-management，kvready/residency |
| 上游基线 | ModelEngine-Group/unified-cache-management，develop，e3078825cefc732c9dceb2b640e0f88335ffd8e5 |
| 验证环境 | Linux A2 单 910B3，TP1。参考镜像 quay.io/ascend/vllm-ascend:v0.34.0rc1，旧环境 vLLM 0.34.0、Python 3.12 |
| 模型与缓存 | Qwen2.5-14B-Instruct BF16，逐层 Cache\|Posix，psync + Direct IO，128 token/block |
| 旧实验参照 | 0.95 显存预算下 1263 块 HBM KV，48 分片/块、512 KiB/分片。新构建重新核对 |

本机审阅完成后，A2 分别检出两个已确认的完整提交。上游基线不含探针。保留两个 git rev-parse HEAD 输出。使用隔离的单卡容器，确认设备空闲、模型只读、代码和结果目录可用。移除会覆盖新构建的旧运行文件挂载。以下命令假设在准备好 CANN、编译依赖和引擎的环境执行。A2 的构建与 E0 均待验证。

```bash
cd /work/ucm-kvready
git rev-parse HEAD
cmake -S . -B build-simu -DCMAKE_BUILD_TYPE=Debug -DBUILD_UNIT_TESTS=ON -DRUNTIME_ENVIRONMENT=simu
cmake --build build-simu --target ucmstore.test -j8
ctest --test-dir build-simu -C Debug -R 'UCResidencyTest|Cache2Buffer|Cache2Load|Cache2Dump' --output-on-failure --no-tests=error
```

运行用的 Ascend 产物与 simu 测试分开构建。按该版本 setup.py 的 v1 构建逻辑，Cache2 位于 ucm/store/cache/v2。仅构建 ucm/v2 会遗漏目标。以下为专用 A2 构建环境中的本地包构建示例，沿用已有第三方依赖。

```bash
cd /work/ucm-kvready
export PLATFORM=ascend
export UCM_MAJOR_VERSION=1
uv pip install --python python --no-deps --no-build-isolation -e .
cd /work/AgentSim
git rev-parse HEAD
python -c 'import ucm; print(ucm.__file__)'
```

核对当前 Python 包所在目录、容器挂载、实际加载的 store/cache/libcachestore.so 和构建提交。E0 还要看启动日志和 Worker 是否成功生成探针文件。

## 一批请求

在同一个容器中启动服务和客户端，共用 CLOCK_MONOTONIC。起服脚本设置 32768 上下文、64 条最大序列、8192 批 token 预算、prefix caching 和 FULL_DECODE_ONLY。外部 YAML 用 cache_rank_capacity_gb。按 memfd 日志校验实际字节，另记 HBM token 数。每个点独立起服，专用空 Posix 目录。

单独调用客户端的完整示例见 [README](../README.md)。默认 sessions 等于 concurrency。需要补位时可设 240 与 24。第一个会话在起点准入，后续 constant 间隔 1/λ，poisson 用 expovariate(λ)。计划到达时刻按计划间隔累加，满额后的实际准入可推迟。scheduled_at、admitted_at 是会话级时刻，sent_at 是每轮发出时刻，均为单调秒。seed 默认 42，实验第 r 批为 2026122200 + r。到达、每个会话的输入及工具分别用独立随机流。

每轮输入长度默认为 12288 + (turn − 1) × 1024。模型实际回 16 个 token，工具结果 1008 个 token。最后一轮上下文含输出共 20496。使用 temperature=0、return_token_ids=true、ignore_eos=true、stream=true、max_tokens=16，校验流尾和 usage。TTFT 到首个有效 token，TPOT 为首末有效 token 间隔除以 N−1，N=1 留空。合包时记录客户端实际到达时间。回访时刻从上一轮响应结束算起，扣除拼接已用时间。请求超时仅限单次 HTTP，默认 300 秒，工具等待在调用外。最后一轮无工具调用。失败时记录当前轮并终止该会话。

## 实验顺序与命令

| 组 | 会话数 | DRAM GiB | 工具 | 探针 |
|---|---|---|---|---|
| E0 | 24 | 60 | fixed 8 s | off、on |
| E1 | 24 | 32、48、56、60、64、72、80、96 | fixed 8 s | on |
| E2 | 4、8、12、16、20、24、28、32 | 60 | fixed 8 s | on |
| E3 | 24 | 60 | fixed 8 s、gamma | on |

各组均等距到达 3 会话/秒，每会话 9 轮。每个重复的 E1、E2、E3 共用 fixed-C24G60Rn，E0 另起一对服务。每批独立保留启动和排空。预热两次后确认空闲，记录前快照与起点。最后一轮结束后确认空闲，记录后快照和截止。随后等待一秒、发送 SIGTERM、等待服务退出、校验文件。停服时间不计入驻留。

```bash
cd /work/AgentSim
bash experiments/sweep.sh E0 1 --list
bash experiments/sweep.sh all 3 --list
bash experiments/sweep.sh E0 1 \
    --ucm-dir /work/ucm-kvready \
    --model-path /models/Qwen2.5-14B-Instruct \
    --cache-root /data/kvready/campaign01 \
    --results results/campaign01
```

**E0 的首要验收项是 Worker 能否写完文件尾。** 在探针开启时，服务启动后应出现 residency-rank0.bin。测量结束后向启动的 vLLM 进程发送 SIGTERM，等待退出。程序只核对文件头、尾、长度和计数。若 Worker 跳过析构，56 B 文件尾可能缺失。此时停止后续实验，保留日志、请求与原文件，排查 Worker 的退出路径。定期刷盘不能证明队列已排空。

确认 E0 数据质量和开销后，再执行以下正式矩阵。all 在同一批中生成 E1～E3，每轮 16 个独立点，共用一个交叉点。E1、E2、E3 也可单独运行，每个命令都包含交叉点。分开运行时使用独立目录，正式作图采用同一次交叉点记录。

```bash
bash experiments/sweep.sh all 3 \
    --ucm-dir /work/ucm-kvready \
    --model-path /models/Qwen2.5-14B-Instruct \
    --cache-root /data/kvready/campaign01 \
    --results results/campaign01
```

两个命令都从 AgentSim 根目录执行。sweep.sh 把 CLI 参数传给 [sweep.py](sweep.py)。points() 列出各实验点，run_point() 在该点的新目录生成 ucm.yaml，随后调用 [serve.sh](serve.sh) 启动 vLLM。只有服务进程读取 UCM_RESIDENCY_PATH。客户端直接接收本次启动观测到的容量、图模式和提交信息。单独执行 agent_sim.py 时只记录客户端信息。

检查模型目录、端口、磁盘和内存。默认端口 18081，可用 --port 改。旧 24 会话批次的 Posix 临时数据约 90 GiB，运行后保留。开始整批扫描前按可用空间安排批次与缓存回收。结果或缓存目录已存在时会报出路径并停止，重跑请换新目录。Gamma 长尾可能持续数分钟以上，外部调度要留足等待和排空时间。

## 离线分析

回传每个点的完整结果目录。args.json 记录参数和正式窗口，扫描时还记录两个提交、容量与图模式。requests.jsonl 保留实际返回的 token ID。metrics.json 保存前后快照和增量。用 serve.log、log/ 下的 UCM 日志和 ucm.yaml 复核服务。E0 的 CPU 与内存开销从容器已有监控读取。

```bash
python analyze.py run results/campaign01/E0-off-C24G60R1
python analyze.py run results/campaign01/E0-on-C24G60R1 --export-residency-csv
python analyze.py aggregate results/campaign01 --out results/campaign01/experiments.csv
```

每次 run 默认生成 requests.csv 和 summary.json。首次查询的 HBM、external 块数来自 UCM 日志，缺失留空，rechecks 是日志中可见的额外查询次数。抢占用引擎计数差，不能从重查次数推出。指标按 model_name、engine=0 和 worker_rank=0 取值。前后快照中 Scheduler 的 Posix 计数用 scheduler_ 前缀单列。delta 中 posix_s2h_bytes_total 和 posix_h2s_bytes_total 分别是 Worker 与 Scheduler 各自差分后的读写合计。

UCM 计数器按需注册。起点缺项按 0 计算，终点缺项时该来源贡献 0 增量。原始快照保留缺项，E0 要核对指标确已接通，避免把未采集误读成零回读。核心 vLLM 指标或进程启动时间缺失、服务重启和计数回退均列为错误。cache_load_success_shards_total 对应已就绪的 Cache 加载，cache_load_backend_shards_total 对应后端加载发起。等待其他线程回填的分片不能算作自己发起的后端读。

**二进制 V1** 使用小端。UCM_RESIDENCY_PATH 是独占创建的新文件路径，未设置或为空时关闭。只支持单个 Worker Buffer。头 48 B 为 KVREADY、版本、记录字节数、PID、rank、分片数、Buffer 序号、槽数和开始纳秒。事件 32 B 为 uint64 ns、原始 16 B 块键、uint32 slot、uint16 shard、uint8 type、uint8 reason。ENTER=1 对应 NONE=0，EXIT=2 对应 REPLACE=1 或 OVERWRITE=2。尾 56 B 为 KVRDONE、产生数、写出数、丢弃数、错误数、结束纳秒和正常结束标志。两个 magic 都补一个零字节。

每个生产线程独占一个 SPSC 队列。启用时预分配 64 × 8192 条，事件区约 16 MiB，每队列可用 8191 条。线程退出后保持队列至停服。队列满、生产线程总数超限或字段越界均计丢弃。后台线程分批写入并定期刷新，正常析构排空。异常退出或服务未析构会导致文件尾缺失。

**统计规则** 按槽和时间还原全流，同纳秒结合前态求合法转移。歧义、丢弃、截断和非法状态都使该次驻留分析失效。按逻辑分片入场顺序编号 generation。正式起点仍在场的预热分片单列。截止时仍在场的分片保留时长下界，exit_ns 为空。REPLACE 与 OVERWRITE 都结束区间。首次 REPLACE 只标记开始出现替换，按入场时间分组，不拆跨界区间。

Kaplan–Meier 估计 P50、P90，覆盖不足时留空。RMST 上限在正式比较前统一约定，所有 run 传同一个 `--rmst-limit-s`。不设上限时留空。无替换时只留空该行的替换后估计。预热期已替换时只留空该行的替换前估计。其他覆盖不足的样本同样按行、按阶段处理。如果同一列有效估计使用了不同上限，程序提示统一上限并暂时留空该列。

experiments.csv 每次运行一行，共 23 列。除实验点、质量标记、吞吐、TTFT、TPOT、删失比例和驻留估计外，还列出整批 SSD 回读字节数 `posix_s2h_bytes_total` 和抢占次数 `preemptions`。提交、实际容量、排队、读写明细、首次替换、分阶段样本量和事件校验细节都在 summary.json。正式比较筛选 quality=ok、residency_eligible=True，核对两个提交、图模式和 HBM 容量。

## 验收记录

- [x] 蓝区本机完成客户端与离线单测，复核采样、旧日志和合成事件，检查脚本语法和矩阵。
- [ ] A2 编译、CTest、加载路径核实。检查 Scheduler 不写、Worker 刷盘、两类替换、同键覆盖和异常退出。
- [ ] E0 同一构建 off/on。确认实际容量、图模式和 HBM 块数一致，216 次正式请求完整，核实指标名、单位及标签，比较吞吐、TTFT、TPOT、CPU、内存和抢占。开探针要求无丢失、无错配、完整排空。
- [ ] E0 通过后确定共同 RMST 上限，再进行正式矩阵。当前实现不验证 W1 相对 W2 的收益。
