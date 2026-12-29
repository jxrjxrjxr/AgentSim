"""Analyze one run or write a compact comparison table using the standard library."""
import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path

from residency import Interval, pair_events, read_events, summarize_residency

REQUEST_FIELDS = (
    "session_id", "turn", "request_id", "scheduled_at", "admitted_at", "sent_at",
    "first_token_at", "last_token_at", "end_at", "input_tokens", "output_tokens",
    "tool_category", "tool_wait_target_s", "tool_wait_actual_s", "ttft_ms", "tpot_ms",
    "e2e_ms", "hbm_hit_blocks", "external_hit_blocks", "status", "rechecks", "error",
)
RUN_FIELDS = (
    "run", "quality", "probe", "residency_eligible", "concurrency", "capacity_gib",
    "tool", "repeat", "seed", "throughput_rps", "ttft_p50_ms", "ttft_p95_ms",
    "tpot_p50_ms", "tpot_p95_ms", "preemptions",
)
RESIDENCY_FIELDS = (
    "censored_pct", "residency_p50_s", "residency_p90_s", "rmst_limit_s",
)
QUERY = re.compile(
    r"request_id:\s*([^,]+),\s*total_blocks_num:\s*\d+,\s*"
    r"hit hbm:\s*(\d+),\s*hit external:\s*(\d+)"
)


def add_hits(root, requests):
    hits = defaultdict(list)
    logs = sorted((root / "log").glob("ucm-*.log"))
    if (root / "ucm.log").exists():
        logs = [root / "ucm.log"]
    for log in logs:
        with log.open(encoding="utf-8", errors="replace") as stream:
            for line in stream:
                match = QUERY.search(line)
                if match:
                    request_id, hbm, external = match.groups()
                    # vLLM appends a prompt index and an optional random suffix.
                    request_id = re.sub(r"-0(?:-[0-9a-fA-F]+)?$", "", request_id)
                    hits[request_id].append((int(hbm), int(external)))
    for request in requests:
        queries = hits.get(request.get("request_id"))
        if queries:
            request["hbm_hit_blocks"], request["external_hit_blocks"] = queries[0]
            request["rechecks"] = len(queries) - 1


def write_table(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def percentile(ordered, quantile):
    if not ordered:
        return None
    position = (len(ordered) - 1) * quantile
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def percentiles(values):
    ordered = sorted(value for value in values if value is not None)
    return percentile(ordered, 0.5), percentile(ordered, 0.95)


def session_timing(requests, start_ns):
    first_turns = [request for request in requests if request["turn"] == 1]
    if not first_turns:
        return {}
    last_admission = max(request["admitted_at"] for request in first_turns)
    ends = {}
    for request in requests:
        session = request["session_id"]
        ends[session] = max(ends.get(session, 0), request["end_at"])

    timeline = [(request["admitted_at"], 1) for request in first_turns]
    timeline.extend((end, -1) for end in ends.values())
    active = peak = 0
    for _, change in sorted(timeline):
        active += change
        peak = max(peak, active)

    delays = sorted(request["admitted_at"] - request["scheduled_at"] for request in first_turns)
    return {
        "startup_s": last_admission - start_ns / 1e9,
        "peak_sessions": peak,
        "drain_s": max(ends.values()) - max(last_admission, min(ends.values())),
        "admission_delay_p95_s": percentile(delays, 0.95),
    }


def request_summary(requests, args, delta, errors):
    successful = [request for request in requests if request["status"] == "ok"]
    planned = args["sessions"] * args["turns"]
    failures = len(requests) - len(successful)
    if len(requests) != planned or failures:
        errors.append(f"successful requests: {len(successful)}/{planned}")

    seen = set()
    for request in requests:
        session, turn = request["session_id"], request["turn"]
        if (session, turn) in seen or not 0 <= session < args["sessions"] or not 1 <= turn <= args["turns"]:
            errors.append(f"invalid or duplicate session/turn: {session}/{turn}")
            break
        seen.add((session, turn))

    summary = {
        "requests": len(requests),
        "planned_requests": planned,
        "failures": failures,
        "failure_rate": failures / len(requests) if requests else None,
        "preemptions": delta.get("num_preemptions_total"),
        "hit_logs_matched": sum(1 for request in requests if "hbm_hit_blocks" in request),
        "logged_rechecks": sum(request.get("rechecks", 0) for request in requests),
        "queue_mean_ms": None,
    }
    queue_count = delta.get("request_queue_time_seconds_count")
    queue_total = delta.get("request_queue_time_seconds_sum")
    if queue_count and queue_total is not None:
        summary["queue_mean_ms"] = 1000 * queue_total / queue_count

    summary["ttft_p50_ms"], summary["ttft_p95_ms"] = percentiles(row["ttft_ms"] for row in successful)
    summary["tpot_p50_ms"], summary["tpot_p95_ms"] = percentiles(row["tpot_ms"] for row in successful)
    summary["e2e_p50_ms"], summary["e2e_p95_ms"] = percentiles(row["e2e_ms"] for row in successful)
    waits = [row["tool_wait_actual_s"] for row in successful if row["tool_wait_actual_s"] is not None]
    summary["tool_wait_actual_p50_s"], summary["tool_wait_actual_p95_s"] = percentiles(waits)
    summary["max_tool_wait_s"] = max(waits, default=None)

    start_ns = args.get("start_ns")
    end_ns = args.get("end_ns")
    if not args.get("complete") or start_ns is None or end_ns is None or end_ns <= start_ns:
        errors.append("unfinished measurement")
        return summary
    for request in requests:
        if request["sent_at"] < start_ns / 1e9 or request["end_at"] > end_ns / 1e9:
            errors.append("request outside measurement window")
            break
    elapsed = (end_ns - start_ns) / 1e9
    summary["elapsed_s"] = elapsed
    summary["throughput_rps"] = len(successful) / elapsed
    summary["output_tokens_s"] = sum(row["output_tokens"] for row in successful) / elapsed
    summary.update(session_timing(requests, start_ns))
    return summary


def analyze_trace(root, summary, export, rmst_limit_s):
    files = list(root.glob("residency*.bin"))
    probe = summary.get("probe") or ("on" if files else "off")
    summary["probe"] = probe
    summary["residency"] = None
    if probe == "off":
        if files:
            raise ValueError("probe is off but a trace exists")
        return
    if len(files) != 1:
        raise ValueError(f"expected one TP1 trace, found {len(files)}")
    if "elapsed_s" not in summary:
        return  # request_summary already reported the unfinished measurement

    start_ns, end_ns = summary["start_ns"], summary["end_ns"]
    summary["trace"], events = read_events(files[0], start_ns, end_ns)
    rows, first_replace = pair_events(events, start_ns, end_ns)
    summary["residency"] = summarize_residency(rows, first_replace, start_ns, rmst_limit_s)
    if export:
        records = (row._replace(block_key=row.block_key.hex())._asdict() for row in rows)
        write_table(root / "residency.csv", Interval._fields, records)


def analyze_run(root, export=False, rmst_limit_s=None):
    root = Path(root)
    args = json.loads((root / "args.json").read_text(encoding="utf-8"))
    metrics = {}
    if (root / "metrics.json").exists():
        metrics = json.loads((root / "metrics.json").read_text(encoding="utf-8"))
    errors = list(metrics.get("errors", []))
    if "delta" not in metrics:
        errors.append("missing metric deltas")
    delta = metrics.get("delta", {})

    requests = []
    if (root / "requests.jsonl").exists():
        with (root / "requests.jsonl").open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                try:
                    requests.append(json.loads(line))
                except json.JSONDecodeError:
                    errors.append(f"bad request JSON at line {line_number}")
    add_hits(root, requests)
    write_table(root / "requests.csv", REQUEST_FIELDS, requests)

    summary = args.copy()
    summary.update(run=root.name, metrics=delta, errors=errors)
    summary.update(request_summary(requests, args, delta, errors))
    if args.get("capacity_gib") and args.get("actual_bytes") != args["capacity_gib"] * 2**30:
        errors.append("capacity mismatch")
    try:
        analyze_trace(root, summary, export, rmst_limit_s)
    except ValueError as error:
        errors.append(str(error))
    summary["quality"] = "invalid" if errors else "ok"
    summary["residency_eligible"] = not errors and summary["residency"] is not None
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def aggregate_runs(root, out):
    rows = []
    for path in sorted(Path(root).rglob("summary.json")):
        summary = json.loads(path.read_text(encoding="utf-8"))
        row = {field: summary.get(field) for field in RUN_FIELDS}
        row["posix_s2h_bytes_total"] = summary.get("metrics", {}).get("posix_s2h_bytes_total")
        residency = summary["residency"] if summary["residency_eligible"] else {}
        for field in RESIDENCY_FIELDS:
            row[field] = residency.get(field)

        # Each estimate already accounts for its own sample coverage.
        row["residency_rmst_s"] = residency.get("residency_rmst_s")
        row["before_replace_residency_rmst_s"] = residency.get("before_replace", {}).get("residency_rmst_s")
        row["after_replace_residency_rmst_s"] = residency.get("after_replace", {}).get("residency_rmst_s")
        rows.append(row)

    if not rows:
        raise ValueError("no summary.json found")
    # Only populated estimates participate in the common-horizon check.
    for field in ("residency_rmst_s", "before_replace_residency_rmst_s", "after_replace_residency_rmst_s"):
        limits = {row["rmst_limit_s"] for row in rows if row[field] is not None}
        if len(limits) > 1:
            print(f"{field}: mixed horizons {sorted(limits)}. Reanalyze with one --rmst-limit-s.")
            for row in rows:
                row[field] = None
    write_table(Path(out), rows[0].keys(), rows)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("path", type=Path)
    run.add_argument("--export-residency-csv", action="store_true")
    run.add_argument("--rmst-limit-s", type=float, help="common, predeclared horizon in seconds")
    aggregate = commands.add_parser("aggregate")
    aggregate.add_argument("path", type=Path)
    aggregate.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "run":
        limit = args.rmst_limit_s
        if limit is not None and (not math.isfinite(limit) or limit <= 0):
            parser.error("--rmst-limit-s must be finite and positive")
        result = analyze_run(args.path, args.export_residency_csv, limit)
        print(json.dumps(result, indent=2))
        if result["errors"]:
            raise SystemExit(1)
    else:
        rows = aggregate_runs(args.path, args.out)
        print(len(rows), "runs")
