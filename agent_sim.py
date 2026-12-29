"""Generate a bounded workload of independent, multi-turn sessions."""
import argparse
import asyncio
import json
import math
import random
import time
from pathlib import Path

import aiohttp

from arrival import make_arrival_sampler
from client import generate, get_metrics, metric_delta
from tool_use import make_tool_sampler


def positive_int(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--url", default="http://127.0.0.1:18081", help="vLLM server URL")
    parser.add_argument("--model", default="kvready-14b", help="served model name")
    parser.add_argument("--out", required=True, type=Path, help="new run directory")
    parser.add_argument("--concurrency", type=positive_int, default=24, help="active sessions including tool waits")
    parser.add_argument("--sessions", type=positive_int, help="total sessions, defaults to concurrency")
    parser.add_argument("--turns", type=positive_int, default=9, help="requests per session")
    parser.add_argument("--prompt-tokens", type=positive_int, default=12288, help="initial prompt length")
    parser.add_argument("--output-tokens", type=positive_int, default=16, help="model output per request")
    parser.add_argument("--tool-tokens", type=int, default=1008, help="tokens appended after each response")
    parser.add_argument("--max-model-len", type=positive_int, default=32768, help="context limit including output")
    parser.add_argument("--arrival", choices=("constant", "poisson"), default="constant", help="new session arrivals")
    parser.add_argument("--arrival-rate", type=float, default=3, help="new sessions per second")
    parser.add_argument("--tool", choices=("fixed", "gamma"), default="fixed", help="tool wait distribution")
    parser.add_argument("--tool-seconds", type=float, default=8, help="wait in fixed mode")
    parser.add_argument("--timeout-s", type=float, default=300, help="timeout for one HTTP call")
    parser.add_argument("--warmup-requests", type=int, default=0, help="requests before measurement")
    parser.add_argument("--seed", type=int, default=42, help="workload seed")
    parser.add_argument("--repeat", type=positive_int, default=1, help="experiment repeat number")
    args = parser.parse_args(argv)

    args.url = args.url.rstrip("/")
    if args.sessions is None:
        args.sessions = args.concurrency
    if args.tool_tokens < 0 or args.warmup_requests < 0:
        parser.error("--tool-tokens and --warmup-requests must be nonnegative")
    if not math.isfinite(args.arrival_rate) or args.arrival_rate <= 0:
        parser.error("--arrival-rate must be finite and positive")
    if not math.isfinite(args.timeout_s) or args.timeout_s <= 0:
        parser.error("--timeout-s must be finite and positive")
    if args.tool == "gamma":
        args.tool_seconds = None
    elif not math.isfinite(args.tool_seconds) or args.tool_seconds < 0:
        parser.error("--tool-seconds must be finite and nonnegative")

    tokens_per_turn = args.output_tokens + args.tool_tokens
    final_length = args.prompt_tokens + (args.turns - 1) * tokens_per_turn + args.output_tokens
    if final_length > args.max_model_len:
        parser.error(f"last request needs {final_length} tokens, exceeding --max-model-len")
    return args


async def idle_snapshot(client, args):
    deadline = time.monotonic() + 60
    while True:
        snapshot = await get_metrics(client, args)
        running = snapshot["values"].get("num_requests_running")
        waiting = snapshot["values"].get("num_requests_waiting")
        if running is None or waiting is None:
            raise RuntimeError(f"cannot verify idle engine for {args.model} at {args.url}/metrics")
        if snapshot["errors"]:
            raise RuntimeError(", ".join(snapshot["errors"]))
        if running == 0 and waiting == 0:
            return snapshot
        if time.monotonic() >= deadline:
            raise RuntimeError(f"engine still busy after 60 seconds: {running=} {waiting=}")
        await asyncio.sleep(0.5)


async def sleep_until(deadline):
    # Event loops may wake up one clock tick early.
    remaining = deadline - time.monotonic()
    while remaining > 0:
        await asyncio.sleep(remaining)
        remaining = deadline - time.monotonic()


class SessionRunner:
    def __init__(self, args, client, log):
        self.args = args
        self.client = client
        self.log = log
        self.slots = asyncio.Semaphore(args.concurrency)
        arrival_rng = random.Random(f"{args.seed}:arrival")
        self.gap = make_arrival_sampler(args.arrival, args.arrival_rate, arrival_rng)
        self.failures = 0

    def record_request(self, row):
        print(json.dumps(row, ensure_ascii=False), file=self.log, flush=True)
        if row["status"] != "ok":
            self.failures += 1

    async def run_session(self, session_id, scheduled_at, admitted_at):
        args = self.args
        prompt_rng = random.Random(f"{args.seed}:{session_id}:prompt")
        tool_rng = random.Random(f"{args.seed}:{session_id}:tool")
        sample_tool = make_tool_sampler(args.tool, args.tool_seconds, tool_rng)
        vocabulary = range(300, 25000)
        prompt = prompt_rng.choices(vocabulary, k=args.prompt_tokens)
        category = target_wait = previous_end = None

        try:
            for turn in range(1, args.turns + 1):
                if previous_end is not None:
                    await sleep_until(previous_end + target_wait)

                row = await generate(self.client, args, prompt)
                actual_wait = None
                if previous_end is not None:
                    actual_wait = row["sent_at"] - previous_end
                row.update(
                    session_id=session_id,
                    turn=turn,
                    scheduled_at=scheduled_at,
                    admitted_at=admitted_at,
                    tool_category=category,
                    tool_wait_target_s=target_wait,
                    tool_wait_actual_s=actual_wait,
                )
                self.record_request(row)
                if row["status"] != "ok" or turn == args.turns:
                    return

                previous_end = row["end_at"]
                category, target_wait = sample_tool()
                prompt.extend(row["token_ids"])
                prompt.extend(prompt_rng.choices(vocabulary, k=args.tool_tokens))
        finally:
            self.slots.release()

    async def run(self, start):
        scheduled_at = start
        async with asyncio.TaskGroup() as group:
            for session_id in range(self.args.sessions):
                if session_id > 0:
                    scheduled_at += self.gap()
                await sleep_until(scheduled_at)
                await self.slots.acquire()
                admitted_at = time.monotonic()
                group.create_task(self.run_session(session_id, scheduled_at, admitted_at))


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


async def measure(args, server_info):
    """Record workload and timing in a fresh directory owned by the caller."""
    output = args.out
    info = vars(args).copy()
    info.update(server_info)
    info.update(out=str(output), clock="monotonic", start_ns=None, end_ns=None, complete=False)
    save_json(output / "args.json", info)

    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as client:
        for index in range(args.warmup_requests):
            warmup_rng = random.Random(91030 + index)
            prompt = warmup_rng.choices(range(300, 25000), k=min(1024, args.prompt_tokens))
            warmup = await generate(client, args, prompt)
            if warmup["status"] != "ok":
                raise RuntimeError(f"warmup failed: {warmup}")
        if args.warmup_requests:
            await asyncio.sleep(3)

        before = await idle_snapshot(client, args)
        save_json(output / "metrics.json", {"before": before, "errors": ["incomplete"]})
        with (output / "requests.jsonl").open("x", encoding="utf-8") as log:
            runner = SessionRunner(args, client, log)
            info["start_ns"] = time.monotonic_ns()
            save_json(output / "args.json", info)
            await runner.run(info["start_ns"] / 1e9)

        after = await idle_snapshot(client, args)
        info["end_ns"] = time.monotonic_ns()
        metrics = metric_delta(before, after)
        count = metrics["delta"].get("time_to_first_token_seconds_count")
        expected = args.sessions * args.turns
        if count != expected:
            metrics["errors"].append(f"server TTFT count {count}, expected {expected}")
        save_json(output / "metrics.json", metrics)
        info.update(complete=True, failures=runner.failures)
        save_json(output / "args.json", info)

    if runner.failures or metrics["errors"]:
        print(f"{output}: {runner.failures} failed requests, metric errors: {metrics['errors']}")
        return 1
    return 0


async def main(args):
    args.out.mkdir(parents=True, exist_ok=False)
    return await measure(args, server_info={})


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main(parse_args())))
