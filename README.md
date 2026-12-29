# AgentSim

给 vLLM 发送多轮 token ID 请求，测量客户端 TTFT、TPOT 和工具等待。配合 UCM 的可选探针，可离线计算每个 KV 分片在 CacheStore DRAM 中连续可用的时间。

## 从哪里读

1. [agent_sim.py](agent_sim.py) 的 `SessionRunner` 控制新会话准入和逐轮回访。工具等待期间保留并发名额。每次回访携带之前的完整输入、模型实际返回的 token ID 和新模拟的工具结果。
2. [client.py](client.py) 处理流式响应和指标差分。[arrival.py](arrival.py) 只决定新会话的间隔，[tool_use.py](tool_use.py) 只决定下一次回访前的等待。
3. [residency.py](residency.py) 校验二进制、还原驻留区间并估计生存曲线。[analyze.py](analyze.py) 合并请求日志、引擎计数和驻留统计。
4. [实验计划](experiments/Plan.md) 包含 A2 构建、开关对照、正式矩阵、二进制格式和验收项。

## 本地使用

Python 3.11+，发请求和跑客户端测试需要已有的 aiohttp。离线分析只用标准库。在仓库根目录执行。

```bash
python -B -m unittest discover -s tests -v
python agent_sim.py --help
bash experiments/sweep.sh --help
bash experiments/sweep.sh E0 1 --list
```

已启动同机单卡服务时，用一个新目录跑一批。服务需提供 /v1/completions、/metrics、原始 token ID 和 usage。正式实验从仓库根目录执行 [sweep.sh](experiments/sweep.sh)。[sweep.py](experiments/sweep.py) 组合参数、管理每个点的服务起停，[serve.sh](experiments/serve.sh) 直接启动 vLLM。

```bash
python agent_sim.py --url http://127.0.0.1:18081 --model kvready-14b \
  --concurrency 24 --sessions 24 --turns 9 \
  --prompt-tokens 12288 --output-tokens 16 --tool-tokens 1008 \
  --arrival constant --arrival-rate 3 --tool fixed --tool-seconds 8 \
  --seed 2026122201 --out results/C24G60R1
python analyze.py run results/C24G60R1
python analyze.py aggregate results --out results/experiments.csv
```

请求或指标校验失败时进程以非零状态退出，保留诊断。分析原始目录，先检查 summary.json 的 errors、quality 和 residency_eligible。只有显式传入 `--export-residency-csv` 才导出长表。跨实验比较 RMST 时统一指定 `--rmst-limit-s`。某次运行的一段没有样本时，仅该行对应的估计留空。

## 采样来源

Gamma 模式沿用原始 tool_use.py 与 latency_fit.py 的混合分布抽样算法。每个会话传入独立的随机数发生器。原始 fitted_params.py 含 16 类权重和混合分布参数，SHA256 为 `94cff98644c0b760bb488edee5422d3bd18f24b6090ab235c61884a829d3fe6a`。不截断 Ask User 和 Subagent 的长尾。

范围限单机单卡 TP1。外部命中块数可能来自 DRAM 或 SSD。整批读写计数不分摊到单请求。探针只测 DRAM 的 Ready 区间。
