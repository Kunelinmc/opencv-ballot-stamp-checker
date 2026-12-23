"""Compare the original solver with frame-first alignment and early layout rejection."""
import argparse
import csv
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import alignment
import ballot_service
from layout import load_layout
from tests.helpers import LAYOUT


def measure(path, layout, use_rules):
    route = "identity"
    elapsed = 0
    rules = alignment._align_by_rules
    layout_mismatch = alignment._layout_mismatch

    def attempt(*args):
        nonlocal route
        route = "fallback" if use_rules else "original"
        result = rules(*args) if use_rules else None
        if result is not None:
            route = "rules+warp" if result.offsets is not None else "rules"
        return result

    def check_layout(*args):
        nonlocal route
        # The baseline bypasses early rejection and continues to the original solver.
        result = layout_mismatch(*args) if use_rules else None
        if result is not None:
            route = "layout_mismatch"
        return result

    def timed(*args, **kwargs):
        nonlocal elapsed
        start = perf_counter()
        result = alignment.align_to_template(*args, **kwargs)
        elapsed = (perf_counter() - start) * 1000
        return result

    with (patch.object(alignment, "_layout_mismatch", check_layout),
          patch.object(alignment, "_align_by_rules", attempt),
          patch.object(ballot_service, "align_to_template", timed)):
        start = perf_counter()
        ballot = ballot_service.prepare_ballot(path, layout)
        total = (perf_counter() - start) * 1000
    return ballot, route, elapsed, total


def decisions(ballot):
    marks = tuple((m.kind, m.template_kind, m.polar.kind if m.polar else None) for m in ballot.marks)
    return ballot.retake, ballot.matches_blank, ballot.summary, marks


def compare(path, layout, round_number, reverse):
    runs = {}
    for use_rules in ([True, False] if reverse else [False, True]):
        runs[use_rules] = measure(path, layout, use_rules)
    before, _, old_align, old_total = runs[False]
    after, route, new_align, new_total = runs[True]
    same = decisions(before) == decisions(after)
    shift = max((abs(x - y) for a, b in zip(before.marks, after.marks)
                 for x, y in zip(a.box, b.box)), default=0)
    return dict(photo=path.name, round=round_number, route=route,
                old_align_ms=old_align, new_align_ms=new_align,
                old_total_ms=old_total, new_total_ms=new_total,
                old_status=before.summary.state, new_status=after.summary.state,
                old_marks=len(before.marks), new_marks=len(after.marks),
                same_decision=same, max_box_delta_px=shift if same else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photos", nargs="+", type=Path)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    layout = load_layout(LAYOUT)
    rows = []
    for r in range(args.rounds + 1):
        for i, path in enumerate(args.photos):
            row = compare(path, layout, r, (r + i) % 2)
            if r:  # Warm both solvers and exclude the first pair from timings.
                rows.append(row)
        print(f"Round {r}/{args.rounds}" if r else "Warmup complete", flush=True)

    if args.csv:
        with args.csv.open("w", encoding="utf-8-sig", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    print("Median ms: alignment before/after, total before/after, matching decisions")
    for i, path in enumerate(args.photos):
        group = rows[i::len(args.photos)]
        times = [median(row[k] for row in group) for k in
                 ("old_align_ms", "new_align_ms", "old_total_ms", "new_total_ms")]
        routes = ", ".join(sorted({row["route"] for row in group}))
        matches = sum(row["same_decision"] for row in group)
        print(path.name, *(round(ms, 1) for ms in times), f"{matches}/{args.rounds}", routes)
    if not all(row["same_decision"] for row in rows):
        raise SystemExit("Recognition changed. Inspect the affected images before relying on the timings.")


if __name__ == "__main__":
    main()
