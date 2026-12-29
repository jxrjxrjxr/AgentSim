"""Exercise the experiment driver without a device, installed vLLM or a real service."""
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import agent_sim
from experiments import sweep
from residency import EVENT, HEADER

STARTUP_LOG = """CUDAGraphMode.FULL_DECODE_ONLY
Graph capturing finished
NPU KV cache size: 161,664 tokens
memfd page backing ready: owner=0 device=0 actual=base bytes=64424509440
Application startup complete
"""


class SweepTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.options = SimpleNamespace(cache_root=root / "cache", model_path=root / "model", port=18081)
        self.workload = agent_sim.parse_args(["--out", str(root / "run")])
        self.log = root / "serve.log"

    def test_shared_reference(self):
        combined = sweep.points("all")
        self.assertEqual(len(combined), 16)
        self.assertEqual(combined.count((24, 60, "fixed", "on")), 1)
        self.assertEqual(set(combined), set(sweep.points("E1") + sweep.points("E2") + sweep.points("E3")))
        self.assertEqual(sweep.points("E0"), [(24, 60, "fixed", "off"), (24, 60, "fixed", "on")])

    def test_startup_diagnostics(self):
        server = Mock()
        server.poll.return_value = 7
        server.returncode = 7
        with self.assertRaisesRegex(RuntimeError, "status 7.*serve.log"):
            sweep.wait_for_server(server, self.log, 60)
        server.poll.return_value = None
        self.log.write_text("Application startup complete")
        with self.assertRaisesRegex(RuntimeError, "graph capture.*serve.log"):
            sweep.wait_for_server(server, self.log, 60)
        self.log.write_text(STARTUP_LOG)
        with self.assertRaisesRegex(RuntimeError, "expected 32 GiB.*serve.log"):
            sweep.wait_for_server(server, self.log, 32)
        self.assertEqual(sweep.wait_for_server(server, self.log, 60)["hbm_tokens"], 161664)

    def test_no_automatic_resume(self):
        self.workload.out.mkdir()
        with self.assertRaisesRegex(FileExistsError, "fresh paths"):
            sweep.run_point(self.options, self.workload, 60, "off", {})

    def test_shutdown_and_missing_footer(self):
        server = Mock()
        server.poll.return_value = None

        def launch(command, *, cwd, env, stdout, stderr):
            self.assertEqual(cwd, self.workload.out)
            self.assertEqual(env["UCM_RESIDENCY_PATH"], str(cwd / "residency-rank0.bin"))
            self.assertIn("cache_rank_capacity_gb: 60", (cwd / "ucm.yaml").read_text())
            stdout.write(STARTUP_LOG)
            stdout.flush()
            header = HEADER.pack(b"KVREADY", 1, 32, 7, 0, 48, 1, 100, 1)
            first = EVENT.pack(2, bytes(16), 0, 1, 1, 0)
            second = EVENT.pack(3, bytes(16), 0, 1, 2, 1)
            (cwd / "residency-rank0.bin").write_bytes(header + first + second)
            return server

        with patch.object(sweep.subprocess, "Popen", launch), \
             patch.object(agent_sim, "measure", return_value=0), \
             patch.object(sweep.time, "sleep"), \
             self.assertRaisesRegex(RuntimeError, "footer.*Worker shutdown"):
            sweep.run_point(self.options, self.workload, 60, "on", {})
        server.terminate.assert_called_once()
        server.wait.assert_called_once()

    def test_measurement_error_stops_only_owned_server(self):
        server = Mock()
        with patch.dict(os.environ, {"UCM_RESIDENCY_PATH": "inherited.bin"}), \
             patch.object(sweep.subprocess, "Popen", return_value=server) as launch, \
             patch.object(sweep, "wait_for_server", return_value={}), \
             patch.object(agent_sim, "measure", side_effect=RuntimeError("failed warmup")), \
             self.assertRaisesRegex(RuntimeError, "failed warmup"):
            sweep.run_point(self.options, self.workload, 60, "off", {})
        self.assertNotIn("UCM_RESIDENCY_PATH", launch.call_args.kwargs["env"])
        server.terminate.assert_called_once()
        server.wait.assert_called_once()
