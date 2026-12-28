"""Compare a Track D run with the published reference run, validation point by validation point.

Standard library only. Read-only.

  - Before the cooldown (step 12,817) the data are identical to the reference.
    With --same-seed (seed 1337) the runs must match within 0.001 nat;
    with a different seed the differences are only printed.
  - After the cooldown starts: STOP if the run is more than 0.05 nat above the reference.
  - A NaN loss stops the run.

Usage (from ~/miniple-challenge):
  python ~/scripts/stop_check.py --run runs/candidate_seed1338/metrics.jsonl
  python ~/scripts/stop_check.py --run runs/track_d_seed1337/metrics.jsonl --same-seed

Exit codes: 0 = keep going, 1 = stop, 2 = mismatch before the cooldown (investigate).
"""
import argparse, json, math, sys
from pathlib import Path

COOLDOWN_STEP = 12817
PRE_TOLERANCE = 0.001
STOP_MARGIN = 0.05


def validation_points(path):
    pts = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row.get("event") == "validation":
                pts[row["step"]] = row["loss"]
    return pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--reference", type=Path, default=Path("baselines/3b/metrics.jsonl"))
    ap.add_argument("--same-seed", action="store_true",
                    help="the run uses the reference seed (1337): require a match before the cooldown")
    args = ap.parse_args()

    ref = validation_points(args.reference)
    run = validation_points(args.run)
    shared = sorted(set(ref) & set(run))
    if not shared:
        print("No matching validation points yet.")
        return 0

    status = 0
    print(f"{'step':>7} {'reference':>10} {'run':>10} {'diff':>9}  note")
    for s in shared:
        diff = run[s] - ref[s]
        if math.isnan(run[s]):
            note, status = "NaN: STOP", 1
        elif s < COOLDOWN_STEP:
            if args.same_seed and abs(diff) > PRE_TOLERANCE:
                note, status = "MISMATCH before cooldown", max(status, 2)
            else:
                note = "before cooldown"
        elif diff > STOP_MARGIN:
            note, status = "STOP: more than 0.05 above reference", 1
        else:
            note = "ok"
        print(f"{s:>7} {ref[s]:>10.4f} {run[s]:>10.4f} {diff:>+9.4f}  {note}")
    print()
    print({0: "KEEP GOING", 1: "STOP THE RUN", 2: "INVESTIGATE: runs differ before the cooldown"}[status])
    return status


if __name__ == "__main__":
    sys.exit(main())
