"""Start a fresh vLLM service for each TP1 experiment. Run from the AgentSim root."""
import argparse
import asyncio
import json
import os
import re
import signal
import subprocess
import time
from pathlib import Path

import agent_sim
from residency import trace_info

SERVE = Path(__file__).with_name("serve.sh").resolve()


def points(group):
    """Each point is (sessions, capacity GiB, tool, probe)."""
    if group == "E0":
        return [(24, 60, "fixed", "off"), (24, 60, "fixed", "on")]

    # All three comparisons share this run.
    runs = [(24, 60, "fixed", "on")]
    if group in ("E1", "all"):
        for capacity in (32, 48, 56, 64, 72, 80, 96):
            runs.append((24, capacity, "fixed", "on"))
    if group in ("E2", "all"):
        for sessions in (4, 8, 12, 16, 20, 28, 32):
            runs.append((sessions, 60, "fixed", "on"))
    if group in ("E3", "all"):
        runs.append((24, 60, "gamma", "on"))
    return runs


def wait_for_server(server, log, capacity_gib):
    deadline = time.monotonic() + 1800
    while True:
        if server.poll() is not None:
            raise RuntimeError(f"vLLM exited with status {server.returncode}. See {log}")
        text = log.read_text(encoding="utf-8", errors="replace")
        if "Application startup complete" in text:
            break
        if time.monotonic() >= deadline:
            raise RuntimeError(f"vLLM startup exceeded 1800 seconds. See {log}")
        time.sleep(3)
    if "CUDAGraphMode.FULL_DECODE_ONLY" not in text or "Graph capturing finished" not in text:
        raise RuntimeError(f"FULL_DECODE_ONLY graph capture not confirmed in {log}")

    allocation = re.search(r"memfd page backing ready: .* bytes=(\d+)", text)
    hbm = re.search(r"NPU KV cache size: ([\d,]+) tokens", text)
    if not allocation or not hbm:
        raise RuntimeError(f"missing memfd allocation or NPU KV cache size in {log}")
    actual_bytes = int(allocation.group(1))
    if actual_bytes != capacity_gib * 2**30:
        raise RuntimeError(f"expected {capacity_gib} GiB, allocated {actual_bytes} bytes. See {log}")
    return {"actual_bytes": actual_bytes, "hbm_tokens": int(hbm.group(1).replace(",", "")),
            "graph_mode": "FULL_DECODE_ONLY"}


def run_point(options, workload, capacity_gib, probe, commits):
    output = workload.out
    cache = options.cache_root.resolve() / output.name
    trace = output / "residency-rank0.bin"
    log = output / "serve.log"
    if output.exists() or cache.exists():
        raise FileExistsError(f"choose fresh paths for this run: {output} and {cache}")
    cache.mkdir(parents=True)
    (output / "log").mkdir(parents=True)
    config = f"""use_layerwise: true
ucm_connectors:
  - ucm_connector_name: UcmPipelineStore
    ucm_connector_config:
      store_pipeline: "Cache|Posix"
      storage_backends: {json.dumps(str(cache))}
      cache_rank_capacity_gb: {capacity_gib}
      posix_capacity_gb: 0
      posix_io_engine: psync
      io_direct: true
"""
    (output / "ucm.yaml").write_text(config, encoding="utf-8")
    environment = os.environ.copy()
    environment.pop("UCM_RESIDENCY_PATH", None)
    if probe == "on":
        environment["UCM_RESIDENCY_PATH"] = str(trace)

    command = ["bash", str(SERVE), str(options.model_path.resolve()), str(options.port)]
    with log.open("x") as stream:
        server = subprocess.Popen(command, cwd=output, env=environment,
                                  stdout=stream, stderr=subprocess.STDOUT)
        try:
            info = wait_for_server(server, log, capacity_gib)
            if probe == "on" and not trace.exists():
                raise RuntimeError(f"Worker did not create {trace}. Check the loaded UCM library and {log}")
            info.update(commits, probe=probe, capacity_gib=capacity_gib)
            status = asyncio.run(agent_sim.measure(workload, info))
            time.sleep(1)
        finally:
            server.terminate()
            server.wait()

    if probe == "on":
        try:
            trace_info(trace)
        except (OSError, ValueError) as error:
            raise RuntimeError(f"{trace}: {error}. Check Worker shutdown in {log}") from error
    if status:
        raise RuntimeError(f"measurement failed. See {output}/metrics.json and requests.jsonl")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("E0", "E1", "E2", "E3", "all"))
    parser.add_argument("repeats", type=agent_sim.positive_int, nargs="?", default=1)
    parser.add_argument("--list", action="store_true", help="print the matrix without starting vLLM")
    parser.add_argument("--cache-root", type=Path, help="NVMe directory for new Posix caches")
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--ucm-dir", type=Path, default=Path("../ucm-kvready"))
    parser.add_argument("--model-path", type=Path, default=Path("/models/Qwen2.5-14B-Instruct"))
    parser.add_argument("--port", type=agent_sim.positive_int, default=18081)
    options = parser.parse_args()

    if not options.list:
        if not options.cache_root:
            parser.error("--cache-root is required for live experiments")
        commits = {}
        for field, repo in (("agent_commit", Path.cwd()), ("ucm_commit", options.ucm_dir)):
            commits[field] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()

    for repeat in range(1, options.repeats + 1):
        seed = 2026122200 + repeat
        for sessions, capacity, tool, probe in points(options.group):
            prefix = f"E0-{probe}" if options.group == "E0" else tool
            name = f"{prefix}-C{sessions}G{capacity}R{repeat}"
            print(f"{name} sessions={sessions} GiB={capacity} tool={tool} probe={probe} seed={seed}", flush=True)
            if options.list:
                continue
            workload = agent_sim.parse_args([
                "--url", f"http://127.0.0.1:{options.port}",
                "--concurrency", str(sessions), "--sessions", str(sessions),
                "--turns", "9", "--prompt-tokens", "12288", "--output-tokens", "16", "--tool-tokens", "1008",
                "--arrival", "constant", "--arrival-rate", "3", "--tool", tool, "--tool-seconds", "8",
                "--warmup-requests", "2", "--repeat", str(repeat), "--seed", str(seed),
                "--out", str(options.results.resolve() / name),
            ])
            run_point(options, workload, capacity, probe, commits)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        main()
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error)) from error
