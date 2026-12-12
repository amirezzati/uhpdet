"""How long each (model, benchmark) took, per phase, read from the run logs.

run_baselines.sh writes the tqdm progress bars to Results/Baselines/logs/<model>_<BENCH>.log.
Every bar state carries its elapsed time, so this sums, for each phase bar, the last
elapsed time of every run (a resumed or extended run starts a new bar and is added on).
Model loading between phases is not inside a bar, so add ~1-2 min per phase for it.

    python Baselines/report_timing.py                       # Results/Baselines/logs
    python Baselines/report_timing.py --logs Results/Baselines_test/logs
"""
from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PHASES = ["1/4 VLU rephrase", "2/4 LVLM", "3/4 SelfCheckGPT", "4/4 VLU clustering"]
BAR = re.compile(r"(\S+/\S+) ([1-4]/4 [A-Za-z ]+?):\s+\d+%\|[^|]*\|\s*(\d+)/(\d+) \[([\d:]+)<")


def seconds(t: str) -> int:
    s = 0
    for part in t.split(":"):
        s = s * 60 + int(part)
    return s


def fmt(s: float) -> str:
    s = int(round(s))
    return f"{s // 3600}h {s % 3600 // 60:02d}m {s % 60:02d}s"


def parse(text: str):
    """{phase: (seconds, samples)} summed over every run in the log."""
    totals = defaultdict(lambda: [0, 0])
    current = {}  # phase -> (elapsed, n) of the bar being drawn
    for seg in re.split(r"[\r\n]", text):
        m = BAR.search(seg)
        if not m:
            continue
        phase, n, el = m.group(2), int(m.group(3)), seconds(m.group(5))
        prev = current.get(phase)
        if prev and (n < prev[1] or el < prev[0]):  # a new bar started (resumed / extended run)
            totals[phase][0] += prev[0]
            totals[phase][1] += prev[1]
        current[phase] = (el, n)
    for phase, (el, n) in current.items():
        totals[phase][0] += el
        totals[phase][1] += n
    return totals


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--logs", default=str(REPO_ROOT / "Results" / "Baselines" / "logs"))
    logs = sorted(Path(p.parse_args().logs).glob("*.log"))
    if not logs:
        raise SystemExit("no logs found")
    grand = 0
    rows = []
    for f in logs:
        totals = parse(f.read_text(errors="ignore"))
        if not totals:
            continue
        setting = f.stem.replace("_", " / ", 1)
        total = sum(v[0] for v in totals.values())
        grand += total
        n = max(v[1] for v in totals.values())
        rows.append((setting, total, n, totals))
    for setting, total, n, totals in rows:
        print(f"\n{setting}: {fmt(total)} for {n} samples ({total / max(n, 1):.1f} s/sample)")
        for ph in PHASES:
            if ph in totals:
                el, k = totals[ph]
                print(f"    {ph:<20} {fmt(el)}   ({k} samples, {el / max(k, 1):.1f} s/sample)")
    print(f"\nAll settings: {fmt(grand)} (plus ~1-2 min of model loading per phase)")


if __name__ == "__main__":
    main()
