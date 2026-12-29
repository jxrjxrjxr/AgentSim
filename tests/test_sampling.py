import asyncio
import contextlib
import io
import json
import random
import tempfile
import unittest
from pathlib import Path

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestServer

import agent_sim
import client
from analyze import analyze_run
from arrival import make_arrival_sampler
from fitted_params import NUMS, ORDER
from tool_use import make_tool_sampler


class SamplingTest(unittest.TestCase):
    def test_cli(self):
        a = agent_sim.parse_args(["--out", "run", "--concurrency", "2"])
        self.assertEqual((a.sessions, a.tool_seconds, a.arrival_rate), (2, 8, 3))
        self.assertIsNone(agent_sim.parse_args(["--out", "run", "--tool", "gamma"]).tool_seconds)
        for option, value in [("--sessions", "0"), ("--arrival-rate", "nan"),
                              ("--max-model-len", "20495"), ("--tool-seconds", "-1")]:
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                agent_sim.parse_args(["--out", "run", option, value])

    def test_arrivals(self):
        self.assertEqual(make_arrival_sampler("constant", 4, None)(), .25)
        rng = random.Random("42:arrival")
        draw = make_arrival_sampler("poisson", 4, random.Random("42:arrival"))
        self.assertEqual([draw() for _ in range(10)], [rng.expovariate(4) for _ in range(10)])

    def test_independent_sessions(self):
        def draws(order):
            tools = [make_tool_sampler("gamma", None, random.Random(f"42:{i}:tool")) for i in range(2)]
            samples = [[], []]
            for i in order:
                samples[i].append(tools[i]())
            return samples
        self.assertEqual(len(ORDER), 16)
        self.assertEqual(sum(NUMS.values()), 970869)
        a, b = draws([0, 1] * 10000)
        self.assertEqual([a, b], draws([1] * 10000 + [0] * 10000))
        self.assertNotEqual(a, b)
        self.assertTrue(any(s > 300 for _, s in a + b))
        self.assertTrue({"Ask User", "Subagent"} <= {k for k, _ in a+b})

    def test_lazy_ucm_counters(self):
        before = client.parse_metrics(metrics_text(2), "kvready-14b")
        after = client.parse_metrics(metrics_text(5), "kvready-14b")
        for name in client.UCM:
            del before["values"][name]
        del before["values"]["scheduler_posix_h2s_bytes_total"]
        del after["values"]["posix_s2h_bytes_total"]
        result = client.metric_delta(before, after)
        self.assertEqual(result["errors"], [])
        self.assertEqual(result["delta"]["cache_load_success_shards_total"], 5)
        self.assertEqual(result["delta"]["cache_load_backend_shards_total"], 5)
        self.assertEqual(result["delta"]["posix_s2h_bytes_total"], 0)
        self.assertEqual(result["delta"]["posix_h2s_bytes_total"], 15)

    def test_missing_end_sample_and_missing_required_series(self):
        before = client.parse_metrics(metrics_text(2), "kvready-14b")
        after = client.parse_metrics(metrics_text(5), "kvready-14b")
        del after["values"]["posix_s2h_bytes_total"]
        del after["values"]["scheduler_posix_h2s_bytes_total"]
        result = client.metric_delta(before, after)
        self.assertEqual(result["errors"], [])
        self.assertEqual(result["delta"]["posix_s2h_bytes_total"], 0)
        self.assertEqual(result["delta"]["posix_h2s_bytes_total"], 3)
        del before["values"]["time_to_first_token_seconds_count"]
        del after["values"]["process_start_time_seconds"]
        errors = client.metric_delta(before, after)["errors"]
        self.assertIn("missing: process_start_time_seconds", errors)
        self.assertIn("missing: time_to_first_token_seconds_count", errors)

    def test_metric_labels_reset_and_restart(self):
        text = metrics_text(2)
        snap = client.parse_metrics(text, "kvready-14b")
        self.assertEqual(snap["values"]["posix_h2s_bytes_total"], 2)
        after = client.parse_metrics(metrics_text(5), "kvready-14b")
        good = client.metric_delta(snap, after)
        self.assertFalse(good["errors"])
        self.assertEqual(good["delta"]["posix_h2s_bytes_total"], 9)
        after["values"]["process_start_time_seconds"] += 1
        del snap["values"]["posix_s2h_bytes_total"]
        bad = client.metric_delta(after, snap)
        self.assertIn("service restarted", bad["errors"])
        self.assertNotIn("missing: posix_s2h_bytes_total", bad["errors"])
        self.assertTrue(any("decreased" in s for s in bad["errors"]))


def metrics_text(n):
    model = 'model_name="kvready-14b",engine="0"'
    lines = ["process_start_time_seconds 10"]
    for name in client.VLLM:
        v = 0 if name.startswith("num_") else n
        lines.append(f"vllm:{name}{{{model}}} {v}")
    for name in client.UCM:
        lines.append(f'ucm:{name}{{{model},worker_rank="0"}} {n}')
        lines.append(f'ucm:{name}{{{model},worker_rank="1"}} 400')
    lines.append(f'ucm:posix_h2s_bytes_total{{{model},worker_rank="scheduler"}} {n*2}')
    return "\n".join(lines)


class StreamTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.calls = []
        self.mode = "ok"
        app = web.Application()
        app.router.add_post("/v1/completions", self.completion)
        app.router.add_get("/metrics", self.metrics)
        self.server = TestServer(app, host="127.0.0.1")
        await self.server.start_server()
        self.addAsyncCleanup(self.server.close)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "result"
        self.args = agent_sim.parse_args([
            "--url", str(self.server.make_url("/")), "--out", str(self.out),
            "--prompt-tokens", "5", "--tool-tokens", "2", "--output-tokens", "3",
            "--sessions", "2", "--concurrency", "1", "--turns", "2",
            "--tool-seconds", ".035", "--arrival-rate", "1000"])

    async def metrics(self, request):
        text = metrics_text(len(self.calls))
        if not self.calls:
            text = "\n".join(line for line in text.splitlines() if not line.startswith("ucm:"))
        return web.Response(text=text)

    async def completion(self, request):
        body = await request.json()
        self.calls.append(body)
        if self.mode == "http":
            return web.Response(status=503)
        if self.mode == "slow":
            await asyncio.sleep(.1)
            return web.Response()
        stream = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await stream.prepare(request)
        n = body["max_tokens"]
        rid = f"cmpl-{len(self.calls)}"

        async def send(choices, usage=None):
            chunk = json.dumps(dict(id=rid, choices=choices, usage=usage))
            await stream.write(f"data: {chunk}\n\n".encode())

        await send([{"token_ids": []}])
        await send([{"token_ids": [81]}])
        if self.mode == "interrupted":
            return stream
        if n > 1 and self.mode not in ("short", "stop"):
            await asyncio.sleep(.003)
            await send([{"token_ids": [82, 83]}])
        await send([{"finish_reason": "stop" if self.mode == "stop" else "length"}])
        await asyncio.sleep(.035)
        await send([], dict(prompt_tokens=len(body["prompt"]), completion_tokens=n + (self.mode == "usage")))
        await stream.write(b"data: [DONE]\n\n")
        return stream

    async def test_session_replay_and_analysis(self):
        self.assertEqual(await agent_sim.main(self.args), 0)
        with self.assertRaises(FileExistsError):
            await agent_sim.main(self.args)
        rows = [json.loads(s) for s in (self.out / "requests.jsonl").read_text().splitlines()]
        self.assertEqual([r["session_id"] for r in rows], [0, 0, 1, 1])
        self.assertGreaterEqual(rows[2]["admitted_at"], rows[1]["end_at"])
        self.assertAlmostEqual(rows[2]["scheduled_at"]-rows[0]["scheduled_at"], .001, places=5)
        for i in (0, 2):
            r, followup = rows[i:i+2]
            self.assertIsNone(r["tool_wait_actual_s"])
            self.assertEqual(followup["tool_wait_target_s"], .035)
            self.assertGreaterEqual(followup["tool_wait_actual_s"], .035 - 1e-8)
            self.assertEqual(self.calls[i+1]["prompt"][:-2], self.calls[i]["prompt"] + [81, 82, 83])
            self.assertNotIn("min_tokens", self.calls[i])
            self.assertTrue(self.calls[i]["ignore_eos"])
            self.assertLess(r["last_token_at"], r["end_at"])
            self.assertAlmostEqual(r["tpot_ms"], 500 * (r["last_token_at"] - r["first_token_at"]))
        (self.out / "ucm.log").write_text(
            "request_id: cmpl-1-0-acde, total_blocks_num: 2, hit hbm: 1, hit external: 1\n"
            "request_id: cmpl-1-0-acde, total_blocks_num: 2, hit hbm: 2, hit external: 0\n")
        summary = analyze_run(self.out)
        self.assertEqual(summary["quality"], "ok")
        self.assertIsNone(summary["residency"])
        self.assertEqual(summary["logged_rechecks"], 1)
        self.assertEqual(summary["hit_logs_matched"], 1)
        self.assertFalse((self.out / "residency.csv").exists())

    async def test_errors_and_single_token(self):
        async with aiohttp.ClientSession() as http:
            for self.mode, status in [("http", "http_error"), ("interrupted", "interrupted"),
                                      ("short", "length_mismatch"), ("usage", "usage_mismatch"),
                                      ("stop", "early_stop"), ("slow", "timeout")]:
                self.args.timeout_s = .02 if self.mode == "slow" else 3
                r = await client.generate(http, self.args, [1])
                self.assertEqual(r["status"], status)
            self.mode = "ok"
            self.args.output_tokens, self.args.timeout_s = 1, 3
            r = await client.generate(http, self.args, [1])
            self.assertIsNone(r["tpot_ms"])
            self.assertEqual(r["status"], "ok")

    async def test_failed_session_frees_slot(self):
        self.mode = "http"
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(await agent_sim.main(self.args), 1)
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(analyze_run(self.out)["quality"], "invalid")
