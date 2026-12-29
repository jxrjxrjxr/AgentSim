"""Decode one Cache2 Buffer stream. All boundaries use CLOCK_MONOTONIC ns."""
import struct
from collections import Counter
from itertools import groupby
from pathlib import Path
from typing import NamedTuple

HEADER = struct.Struct("<8sHHIIIQQQ")
EVENT = struct.Struct("<Q16sIHBB")
FOOTER = struct.Struct("<8sQQQQQQ")
ENTER = 1
EXIT = 2
REPLACE = 1
OVERWRITE = 2
REASONS = {REPLACE: "REPLACE", OVERWRITE: "OVERWRITE"}


class Event(NamedTuple):
    ns: int
    key: bytes
    slot: int
    shard: int
    kind: int
    reason: int

    @property
    def logical_key(self):
        return self.key, self.shard


class Span(NamedTuple):
    enter: Event
    leave: Event | None


class Interval(NamedTuple):
    block_key: bytes
    shard_index: int
    slot_id: int
    generation: int
    enter_ns: int
    exit_ns: int | None
    residency_ns: int
    exit_reason: str | None
    censored: bool


def trace_info(path, start_ns=None, end_ns=None):
    """Check framing at server shutdown without scanning the event payload."""
    path = Path(path)
    file_size = path.stat().st_size
    if file_size < HEADER.size + FOOTER.size:
        raise ValueError("truncated header/footer")
    with path.open("rb") as stream:
        header = HEADER.unpack(stream.read(HEADER.size))
        stream.seek(-FOOTER.size, 2)
        footer = FOOTER.unpack(stream.read(FOOTER.size))

    magic, version, size, pid, rank, shards, instance, slots, begin = header
    if magic != b"KVREADY\0" or version != 1 or size != EVENT.size:
        raise ValueError("invalid V1 header")
    if not pid or rank != 0 or not instance or not 0 < slots <= 2**32 or not 0 < shards <= 2**16:
        raise ValueError("invalid TP1 Buffer identity or geometry")

    tail, produced, written, dropped, errors, end, complete = footer
    if tail != b"KVRDONE\0" or not 0 < begin <= end:
        raise ValueError("missing or invalid footer: check Worker shutdown")
    if complete != 1 or errors or dropped or produced != written:
        raise ValueError(f"unclean stream: {produced=} {written=} {dropped=} {errors=} {complete=}")
    if file_size != HEADER.size + written * size + FOOTER.size:
        raise ValueError("event count/length mismatch")
    if written == 0:
        raise ValueError("empty probe stream")
    if start_ns is not None and not begin <= start_ns < end_ns <= end:
        raise ValueError("probe does not cover measurement window")

    return {
        "version": version, "pid": pid, "rank": rank, "instance": instance,
        "slots": slots, "shards_per_block": shards, "produced": produced,
        "written": written, "dropped": dropped, "errors": errors,
        "complete": True, "start_ns": begin, "end_ns": end,
    }


def read_events(path, start_ns=None, end_ns=None):
    info = trace_info(path, start_ns, end_ns)
    with Path(path).open("rb") as stream:
        stream.seek(HEADER.size)
        payload = stream.read(info["written"] * EVENT.size)

    events = []
    for index, record in enumerate(EVENT.iter_unpack(payload)):
        event = Event(*record)
        if not info["start_ns"] <= event.ns <= info["end_ns"]:
            raise ValueError(f"invalid event timestamp at index {index}")
        if event.slot >= info["slots"] or event.shard >= info["shards_per_block"]:
            raise ValueError(f"invalid slot/shard at index {index}")
        if (event.kind, event.reason) not in ((ENTER, 0), (EXIT, REPLACE), (EXIT, OVERWRITE)):
            raise ValueError(f"invalid event type/reason at index {index}")
        events.append(event)
    return info, events


def _tie_order(active, pending):
    """An occupied slot must exit first. In an empty slot, close same-tick pairs first."""
    while pending:
        if active is not None:
            choices = {event for event in pending
                       if event.kind == EXIT and event.logical_key == active.logical_key}
        else:
            exits = {event.logical_key for event in pending if event.kind == EXIT}
            choices = {event for event in pending
                       if event.kind == ENTER and (not exits or event.logical_key in exits)}
        if not choices:
            raise ValueError("inconsistent tie")
        if len(choices) > 1:
            raise ValueError("ambiguous tie")
        event = choices.pop()
        pending.remove(event)
        active = event if event.kind == ENTER else None
        yield event


def slot_spans(events):
    active = None
    for _, simultaneous in groupby(events, key=lambda event: event.ns):
        batch = list(simultaneous)
        if len(batch) > 1:
            batch = _tie_order(active, batch)
        for event in batch:
            if event.kind == ENTER:
                if active is not None:
                    raise ValueError("duplicate ENTER")
                active = event
                continue
            if active is None:
                raise ValueError("orphan EXIT")
            if active.logical_key != event.logical_key:
                raise ValueError("key/shard mismatch")
            yield Span(active, event)
            active = None
    if active is not None:
        yield Span(active, None)


def pair_events(events, start_ns, end_ns):
    """Validate the entire trace, then censor only at the formal cutoff."""
    if start_ns >= end_ns:
        raise ValueError("invalid observation window")
    events.sort(key=lambda event: (event.slot, event.ns))
    spans = []
    issues = Counter()
    for _, history in groupby(events, key=lambda event: event.slot):
        try:
            spans.extend(slot_spans(history))
        except ValueError as error:
            issues[str(error)] += 1
    if issues:
        raise ValueError(f"invalid slot histories: {dict(issues)}")

    spans.sort(key=lambda span: span.enter.ns)
    last_span = {}
    generations = Counter()
    first_replace = None
    rows = []
    for span in spans:
        enter, leave = span
        logical_key = enter.logical_key
        previous = last_span.get(logical_key)
        if previous is not None:
            if previous.enter.ns == enter.ns and previous.enter.slot != enter.slot:
                raise ValueError("ambiguous generation across slots")
            if previous.leave is None or previous.leave.ns > enter.ns:
                raise ValueError("overlapping generations")
        last_span[logical_key] = span
        generations[logical_key] += 1

        # Even a completed warmup interval can establish the first replacement.
        if leave and leave.reason == REPLACE and leave.ns <= end_ns:
            if first_replace is None or leave.ns < first_replace:
                first_replace = leave.ns
        if enter.ns > end_ns or (leave and leave.ns < start_ns):
            continue

        closed = leave is not None and leave.ns <= end_ns
        observed_until = leave.ns if closed else end_ns
        rows.append(Interval(
            block_key=enter.key,
            shard_index=enter.shard,
            slot_id=enter.slot,
            generation=generations[logical_key],
            enter_ns=enter.ns,
            exit_ns=leave.ns if closed else None,
            residency_ns=observed_until - enter.ns,
            exit_reason=REASONS[leave.reason] if closed else None,
            censored=not closed,
        ))
    return rows, first_replace


def _survival(rows, rmst_limit_s):
    """Kaplan–Meier. At a tied duration apply exits before removing censors."""
    reasons = Counter(row.exit_reason for row in rows)
    ordered = sorted(rows, key=lambda row: row.residency_ns)
    at_risk = len(rows)
    survival = 1.0
    area = 0.0
    previous_s = 0.0
    p50 = p90 = None

    for duration_ns, group in groupby(ordered, key=lambda row: row.residency_ns):
        duration_s = duration_ns / 1e9
        if rmst_limit_s is not None and previous_s < rmst_limit_s:
            area += survival * (min(duration_s, rmst_limit_s) - previous_s)

        exits = censored = 0
        for row in group:
            if row.censored:
                censored += 1
            else:
                exits += 1
        survival *= (at_risk - exits) / at_risk
        at_risk -= exits + censored
        if p50 is None and survival <= 0.5:
            p50 = duration_s
        if p90 is None and survival <= 0.1:
            p90 = duration_s
        previous_s = duration_s

    supported = False
    if rows and rmst_limit_s is not None:
        supported = previous_s >= rmst_limit_s or survival == 0
    return {
        "entered_shards": len(rows),
        "replaced_shards": reasons["REPLACE"],
        "overwritten_shards": reasons["OVERWRITE"],
        "censored_shards": reasons[None],
        "censored_pct": 100 * reasons[None] / len(rows) if rows else None,
        "max_observed_s": previous_s if rows else None,
        "residency_p50_s": p50,
        "residency_p90_s": p90,
        "rmst_limit_s": rmst_limit_s,
        "rmst_supported": supported,
        "residency_rmst_s": area if supported else None,
    }


def summarize_residency(rows, first_replace, start_ns, rmst_limit_s=None):
    formal = [row for row in rows if row.enter_ns >= start_ns]
    before = []
    after = []
    for row in formal:
        if first_replace is None or row.enter_ns < first_replace:
            before.append(row)
        else:
            after.append(row)

    summary = _survival(formal, rmst_limit_s)
    summary["first_replace_ns"] = first_replace
    summary["first_replace_s"] = None
    if first_replace is not None:
        summary["first_replace_s"] = (first_replace - start_ns) / 1e9
    summary["warmup_replaced"] = first_replace is not None and first_replace < start_ns
    summary["warmup_resident_shards"] = len(rows) - len(formal)
    summary["before_replace"] = _survival(before, rmst_limit_s)
    summary["after_replace"] = _survival(after, rmst_limit_s)
    return summary
