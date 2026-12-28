"""Summarize the Track D runs across seeds against the published reference. Read-only.

Gain = reference CE - run CE (positive = run better). Reports the gain per seed, mean,
standard deviation, standard error and a 95% t-interval, plus benchmark differences.

Usage (from ~/miniple-challenge):
  python ~/scripts/summarize_replicates.py runs/track_d_seed1337 runs/candidate_seed1338 runs/candidate_seed1339
"""
import argparse, json, math, statistics as st, sys
from pathlib import Path

REFERENCE_CE = 3.0082439556717873
THRESHOLD = 0.01
TASKS = [("hellaswag", "acc_norm"), ("piqa", "acc"), ("arc_easy", "acc"), ("arc_challenge", "acc_norm")]
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def load(path):
    p = Path(path)
    if not p.exists():
        sys.exit(f"MISSING FILE: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="run folders containing validation.json and evaluation.json")
    ap.add_argument("--reference-bench", default="baselines/3b/evaluation.json")
    a = ap.parse_args()

    ref = load(a.reference_bench)["results"]
    gains, diffs = [], {t: [] for t, _ in TASKS}

    print(f"== Validation CE (reference {REFERENCE_CE:.6f})")
    print(f"{'run':<28}{'CE':>11}{'gain':>11}")
    for r in a.runs:
        ce = load(Path(r) / "validation.json")["loss"]
        g = REFERENCE_CE - ce
        gains.append(g)
        print(f"{Path(r).name:<28}{ce:>11.6f}{g:>+11.4f}")
        res = load(Path(r) / "evaluation.json")["results"]
        for t, m in TASKS:
            diffs[t].append((res[t][f"{m},none"] - ref[t][f"{m},none"]) * 100)

    n = len(gains)
    mean = st.mean(gains)
    print(f"\nmean gain {mean:.4f}  (threshold {THRESHOLD})")
    if n > 1:
        sd = st.stdev(gains)
        se = sd / math.sqrt(n)
        t = T975.get(n - 1, 1.96)
        print(f"SD {sd:.4f}  SE {se:.4f}  95% t-interval {mean - t * se:.4f} - {mean + t * se:.4f}")

    print("\n== Benchmarks (run minus reference, points; allowed decrease = 2 x reference SE)")
    print(f"{'task':<15}" + "".join(f"{Path(r).name[-8:]:>10}" for r in a.runs) + f"{'mean':>9}{'allowed':>9}")
    for t, m in TASKS:
        limit = 2 * ref[t][f"{m}_stderr,none"] * 100
        row = "".join(f"{d:>+10.2f}" for d in diffs[t])
        print(f"{t:<15}{row}{st.mean(diffs[t]):>+9.2f}{-limit:>9.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
