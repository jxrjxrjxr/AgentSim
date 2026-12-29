import csv
import json
import tempfile
import unittest
from pathlib import Path

from analyze import aggregate_runs, analyze_run
from residency import EVENT, FOOTER, HEADER, Event, pair_events, read_events, summarize_residency

A, B = bytes(range(16)), bytes(reversed(range(16)))


def enter(t, key=A, slot=0, shard=1):
    return Event(t, key, slot, shard, 1, 0)


def leave(t, key=A, slot=0, shard=1, reason=1):
    return Event(t, key, slot, shard, 2, reason)


def binary(events, dropped=0, complete=1, errors=0):
    header = HEADER.pack(b"KVREADY\0", 1, 32, 7, 0, 48, 3, 100, 1)
    footer = FOOTER.pack(b"KVRDONE\0", len(events)+dropped, len(events), dropped, errors, 100, complete)
    return header + b"".join(EVENT.pack(*e) for e in events) + footer


class PairTest(unittest.TestCase):
    def test_out_of_order_and_cutoff(self):
        events = [leave(65, B), enter(50, B), leave(50), enter(30), enter(10, B, 2),
                  leave(15, B, 2), enter(5, slot=3, shard=0)]
        rows, first = pair_events(events, 20, 60)
        self.assertEqual(first, 15)
        self.assertEqual([r.enter_ns for r in rows], [5, 30, 50])
        self.assertEqual([r.generation for r in rows], [1, 1, 2])
        self.assertEqual([r.residency_ns for r in rows], [55, 20, 10])
        self.assertIsNone(rows[2].exit_ns)
        self.assertTrue(rows[2].censored)
        info = summarize_residency(rows, first, 20)
        self.assertTrue(info["warmup_replaced"])
        self.assertEqual(info["warmup_resident_shards"], 1)
        self.assertEqual(info["after_replace"]["entered_shards"], 2)
        self.assertEqual(info["entered_shards"], 2)

    def test_tie_rewrite_and_instant_exit(self):
        rows, first = pair_events([enter(20), leave(20, reason=2), enter(10), leave(30)], 1, 40)
        self.assertEqual(first, 30)
        self.assertEqual([r.generation for r in rows], [1, 2])
        self.assertEqual([r.exit_reason for r in rows], ["OVERWRITE", "REPLACE"])
        rows, _ = pair_events([leave(5), enter(5)], 1, 6)
        self.assertEqual(rows[0].residency_ns, 0)

    def test_instant_pair_before_new_resident(self):
        events = [enter(5, B), leave(5), enter(5)]
        rows, first = pair_events(events, 1, 10)
        self.assertEqual(first, 5)
        self.assertEqual(rows[0].residency_ns, 0)
        self.assertEqual(rows[1].block_key, B)
        self.assertTrue(rows[1].censored)

    def test_tie_replace(self):
        rows, first = pair_events([enter(20, B), enter(10), leave(20)], 1, 40)
        self.assertEqual(first, 20)
        self.assertEqual(rows[0].block_key, A)
        self.assertEqual(rows[1].block_key, B)
        info = summarize_residency(rows, first, 1)
        self.assertEqual(info["before_replace"]["replaced_shards"], 1)
        self.assertEqual(info["after_replace"]["censored_shards"], 1)

    def test_invalid(self):
        cases = [
            ([leave(2)], "orphan"),
            ([enter(2), enter(3)], "duplicate"),
            ([enter(2), leave(3, B)], "mismatch"),
            ([enter(2), leave(3, shard=2)], "mismatch"),
            ([enter(2), leave(2, B)], "inconsistent"),
            ([enter(2), enter(2, B), leave(2), leave(2, B)], "ambiguous"),
            ([enter(2), enter(3, slot=1)], "overlapping"),
            ([enter(2), leave(2), enter(2, slot=1)], "ambiguous"),
        ]
        for events, message in cases:
            with self.subTest(events=events), self.assertRaisesRegex(ValueError, message):
                pair_events(events, 1, 10)

    def test_km_and_common_horizon(self):
        # Exit and censor at t=1, then exit at t=3. S(1)=2/3, S(3)=0.
        s = 10**9
        rows, first = pair_events([enter(s), leave(2*s), enter(3*s, B, 1),
                                   enter(s, B, 2, 2), leave(4*s, B, 2, 2)], 1, 4*s)
        info = summarize_residency(rows, first, 1, 2)
        self.assertAlmostEqual(info["residency_rmst_s"], 1+2/3)
        self.assertEqual(info["residency_p50_s"], 3.)
        self.assertEqual(info["residency_p90_s"], 3.)
        self.assertIsNone(info["after_replace"]["residency_rmst_s"])
        self.assertIsNone(info["after_replace"]["residency_p50_s"])

    def test_no_replacement(self):
        rows, first = pair_events([enter(2), leave(12)], 1, 10)
        info = summarize_residency(rows, first, 1)
        self.assertIsNone(info["first_replace_s"])
        self.assertIsNone(info["residency_rmst_s"])
        self.assertEqual(info["after_replace"]["entered_shards"], 0)
        self.assertEqual(info["censored_pct"], 100)


class FileTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "residency-rank0.bin"

    def test_binary_contract(self):
        self.assertEqual((HEADER.size, EVENT.size, FOOTER.size), (48, 32, 56))
        self.path.write_bytes(binary([enter(5), leave(15)]))
        info, events = read_events(self.path, 2, 80)
        self.assertEqual(info["written"], 2)
        self.assertEqual(events[0], enter(5))
        with self.assertRaisesRegex(ValueError, "window"):
            read_events(self.path, 2, 120)

    def test_bad_streams(self):
        valid = binary([enter(5)])
        for data in (valid[:-1], valid[:-58]+valid[-56:], valid[:8]+b"\2"+valid[9:],
                     binary([enter(1)], dropped=1), binary([], errors=1), binary([], complete=0),
                     binary([enter(5, slot=100)]), binary([enter(5, shard=48)]),
                     binary([leave(5, reason=0)]), binary([enter(101)])):
            self.path.write_bytes(data)
            with self.assertRaises(ValueError):
                read_events(self.path)

    def make_run(self, name):
        root = self.root / name
        root.mkdir()
        args = dict(sessions=1, turns=1, complete=True, start_ns=2, end_ns=80, probe="on")
        row = dict(session_id=0, turn=1, status="ok", sent_at=3e-9, end_at=6e-9,
                   scheduled_at=2e-9, admitted_at=2e-9, ttft_ms=1e-6, tpot_ms=None, e2e_ms=3e-6,
                   output_tokens=1, tool_wait_actual_s=None)
        (root / "args.json").write_text(json.dumps(args))
        (root / "requests.jsonl").write_text(json.dumps(row))
        (root / "metrics.json").write_text('{"delta": {}, "errors": []}')
        (root / self.path.name).write_bytes(binary([enter(10), leave(40), enter(50, B)]))
        return root

    def test_empty_phase_and_short_run_do_not_erase_other_estimates(self):
        regular = self.make_run("regular")
        no_replace = self.make_run("no_replace")
        early_replace = self.make_run("early_replace")
        short = self.make_run("short")
        (no_replace / self.path.name).write_bytes(binary([enter(10)]))
        (early_replace / self.path.name).write_bytes(binary([enter(1), leave(1), enter(3, B)]))
        (short / self.path.name).write_bytes(binary([enter(79)]))
        for run in (regular, no_replace, early_replace, short):
            analyze_run(run, rmst_limit_s=1e-8)
        rows = aggregate_runs(self.root, self.root / "experiments.csv")
        by_run = {row["run"]: row for row in rows}
        self.assertEqual(by_run["regular"]["residency_rmst_s"], 1e-8)
        self.assertEqual(by_run["regular"]["before_replace_residency_rmst_s"], 1e-8)
        self.assertEqual(by_run["regular"]["after_replace_residency_rmst_s"], 1e-8)
        self.assertIsNone(by_run["no_replace"]["after_replace_residency_rmst_s"])
        self.assertIsNone(by_run["early_replace"]["before_replace_residency_rmst_s"])
        self.assertIsNone(by_run["short"]["residency_rmst_s"])
        self.assertNotIn("trace_pid", rows[0])

    def test_experiment_table_preserves_io_and_preemptions(self):
        for name, read_bytes, preemptions in [("a", 0, 0), ("b", 164029792256, 2)]:
            run = self.make_run(name)
            delta = {
                "posix_s2h_bytes_total": read_bytes,
                "num_preemptions_total": preemptions,
            }
            (run / "metrics.json").write_text(json.dumps({"delta": delta, "errors": []}))
            analyze_run(run)
        analyze_run(self.make_run("c"))

        output = self.root / "experiments.csv"
        aggregate_runs(self.root, output)
        with output.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows[0]), 23)
        self.assertEqual([row["posix_s2h_bytes_total"] for row in rows], ["0", "164029792256", ""])
        self.assertEqual([row["preemptions"] for row in rows], ["0", "2", ""])

    def test_end_to_end(self):
        run1 = self.make_run("run1")
        summary = analyze_run(run1, rmst_limit_s=1e-8)
        self.assertTrue(summary["residency_eligible"])
        self.assertFalse((run1 / "residency.csv").exists())
        self.assertEqual(summary["residency"]["first_replace_ns"], 40)
        run2 = self.make_run("run2")
        analyze_run(run2, export=True, rmst_limit_s=2e-8)
        self.assertIn(A.hex(), (run2 / "residency.csv").read_text())
        out = self.root / "experiments.csv"
        rows = aggregate_runs(self.root, out)
        self.assertEqual(len(rows), 2)
        self.assertIsNone(rows[0]["residency_rmst_s"])
        analyze_run(run2, rmst_limit_s=1e-8)
        self.assertEqual(aggregate_runs(self.root, out)[0]["residency_rmst_s"], 1e-8)
        (run1 / self.path.name).write_bytes(binary([enter(4)], dropped=1))
        invalid = analyze_run(run1)
        self.assertIsNone(invalid["residency"])
        self.assertFalse(invalid["residency_eligible"])
        self.assertEqual(invalid["quality"], "invalid")
        self.assertTrue((run1 / "requests.csv").exists())
