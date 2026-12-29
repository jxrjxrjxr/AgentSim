"""TP1 vLLM streaming completions and selected Prometheus counters."""
import json
import math
import re
from time import monotonic

import aiohttp

VLLM = (
    "num_requests_running",
    "num_requests_waiting",
    "num_preemptions_total",
    "request_queue_time_seconds_sum",
    "request_queue_time_seconds_count",
    "time_to_first_token_seconds_count",
)
POSIX = ("posix_s2h_bytes_total", "posix_h2s_bytes_total")
UCM = ("cache_load_success_shards_total", "cache_load_backend_shards_total", *POSIX)
PROCESS_START = "process_start_time_seconds"


async def read_stream(response, row):
    """Keep partial output on errors. Usage-only chunks do not advance token times."""
    tokens = row["token_ids"]
    async for line in response.content:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            return

        received_at = monotonic()
        chunk = json.loads(data)
        if "error" in chunk:
            row.update(status="server_error", error=str(chunk["error"])[:512])
            return
        if chunk.get("id"):
            row["request_id"] = chunk["id"]
        if chunk.get("usage"):
            row["usage"] = chunk["usage"]

        for choice in chunk["choices"]:
            token_ids = choice.get("token_ids")
            if token_ids:
                if not isinstance(token_ids, list):
                    raise ValueError("expected token_ids array")
                if not tokens:
                    row["first_token_at"] = received_at
                row["last_token_at"] = received_at
                tokens.extend(token_ids)
            if choice.get("finish_reason"):
                row["finish_reason"] = choice["finish_reason"]

    row["status"] = "interrupted"  # EOF before [DONE]


async def generate(client, args, prompt):
    payload = {
        "model": args.model,
        "prompt": prompt,
        "max_tokens": args.output_tokens,
        "temperature": 0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
        "return_token_ids": True,
    }
    row = {
        "input_tokens": len(prompt), "token_ids": [], "request_id": None,
        "first_token_at": None, "last_token_at": None, "finish_reason": None,
        "usage": None, "status": "ok",
    }
    timeout = aiohttp.ClientTimeout(total=args.timeout_s)
    row["sent_at"] = monotonic()
    try:
        async with client.post(args.url + "/v1/completions", json=payload, timeout=timeout) as response:
            if response.status == 200:
                await read_stream(response, row)
            else:
                message = await response.content.read(512)
                row.update(status="http_error", http_status=response.status,
                           error=message.decode(errors="replace"))
    except TimeoutError:
        row["status"] = "timeout"
    except aiohttp.ClientError as error:
        row.update(status="interrupted", error=str(error))
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        row.update(status="invalid_stream", error=str(error))

    row["end_at"] = monotonic()
    count = len(row["token_ids"])
    usage = row["usage"] or {}
    if row["status"] == "ok":
        if row["finish_reason"] not in (None, "length"):
            row["status"] = "early_stop"
        elif count != args.output_tokens:
            row["status"] = "length_mismatch"
        elif (not isinstance(usage, dict) or usage.get("prompt_tokens") != len(prompt)
              or usage.get("completion_tokens") != count):
            row["status"] = "usage_mismatch"

    row["output_tokens"] = count
    row["e2e_ms"] = 1000 * (row["end_at"] - row["sent_at"])
    row["ttft_ms"] = None
    row["tpot_ms"] = None
    if count:
        row["ttft_ms"] = 1000 * (row["first_token_at"] - row["sent_at"])
    if count > 1:
        token_span = row["last_token_at"] - row["first_token_at"]
        row["tpot_ms"] = 1000 * token_span / (count - 1)
    return row


def parse_metrics(text, model):
    """Select one model, engine 0 and Worker 0. Keep Scheduler I/O separate until subtraction."""
    values = {}
    errors = []
    for line in text.splitlines():
        if not line.startswith(("vllm:", "ucm:", PROCESS_START)):
            continue
        if line.startswith(PROCESS_START + " "):
            name, sample = line.split(maxsplit=1)
        else:
            series, _, sample = line.partition("}")
            metric, _, labels = series.partition("{")
            source, _, name = metric.partition(":")
            if source == "vllm" and name not in VLLM:
                continue
            if source == "ucm" and name not in UCM:
                continue
            tags = dict(re.findall(r'(\w+)="([^"]*)"', labels))
            if tags.get("model_name") != model or tags.get("engine") != "0":
                continue
            if source == "ucm":
                rank = tags.get("worker_rank")
                if rank == "scheduler" and name in POSIX:
                    name = "scheduler_" + name
                elif rank != "0":
                    continue
        value = float(sample.split()[0])
        if name in values or not math.isfinite(value):
            errors.append("invalid or duplicate series: " + name)
            continue
        values[name] = value
    return {"values": values, "errors": errors, "at": monotonic()}


async def get_metrics(client, args):
    timeout = aiohttp.ClientTimeout(total=15)
    async with client.get(args.url + "/metrics", timeout=timeout) as response:
        response.raise_for_status()
        return parse_metrics(await response.text(), args.model)


def metric_delta(before, after):
    baseline = before["values"]
    final = after["values"]
    errors = before["errors"] + after["errors"]
    delta = {}

    for name in (*VLLM, PROCESS_START):
        if name not in baseline or name not in final:
            errors.append("missing: " + name)
        elif name == PROCESS_START:
            if baseline[name] != final[name]:
                errors.append("service restarted")
        elif final[name] < baseline[name]:
            errors.append("counter decreased: " + name)
        else:
            delta[name] = final[name] - baseline[name]

    # UCM only registers a counter when its producer first reports it.
    # If a rank has no end sample it contributes zero to this run.
    for name in UCM:
        sources = [name]
        if name in POSIX:
            sources.append("scheduler_" + name)
        total = 0.0
        for source in sources:
            if source not in final:
                continue
            increment = final[source] - baseline.get(source, 0.0)
            if increment < 0:
                errors.append("counter decreased: " + source)
                continue
            total += increment
        delta[name] = total

    return {"before": before, "after": after, "delta": delta, "errors": errors}
