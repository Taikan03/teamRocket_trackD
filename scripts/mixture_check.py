"""Stdlib-only check for a Track D cooldown mixture. Runs on any laptop, no GPU or torch.

It repeats the arithmetic the trainer uses (train.py / prepare_data.py defaults):
  - the cooldown pattern must divide the cooldown microbatch count evenly
  - the pattern fractions must match what you declare
  - the per-file token budgets are derived from those fractions
"""
from fractions import Fraction
from collections import Counter

TOKENS_PER_STEP = 20 * 2048 * 4          # micro_batch * seq_len * grad_accum
TOTAL_TOKENS = 2_999_910_400
STAGE1_TOKENS = 2_100_000_000            # end of stable learning-rate stage
MIX_START_TOKENS = 1_500_000_000         # mixture starts here
GRAD_ACCUM = 4
MICRO_BATCH = 20
SEQ_LEN = 2048
STABLE_PATTERN = ("l2", "l2", "l2", "qa", "l2", "l2", "l2", "style")   # 75 / 12.5 / 12.5


def check(name, pattern, steps, declared):
    problems = []
    mbs = steps * GRAD_ACCUM
    if mbs % len(pattern):
        problems.append(f"{mbs} microbatches not divisible by pattern length {len(pattern)}")
    counts = Counter(pattern)
    actual = {k: Fraction(v, len(pattern)) for k, v in counts.items()}
    for k, v in declared.items():
        if actual.get(k, 0) != v:
            problems.append(f"{k}: pattern gives {actual.get(k, 0)}, declared {v}")
    # Microbatches per source across the stage
    per_source = {k: (mbs // len(pattern)) * counts[k] for k in counts}
    print(f"[{name}] steps={steps} microbatches={mbs} pattern={pattern}")
    for k in sorted(per_source):
        tokens = per_source[k] * MICRO_BATCH * SEQ_LEN
        print(f"    {k:6s} microbatches={per_source[k]:>7,}  tokens={tokens:>14,}  share={float(actual[k]):.4f}")
    print("    RESULT:", "PASS" if not problems else "FAIL")
    for p in problems:
        print("    -", p)
    return not problems


if __name__ == "__main__":
    total_steps = TOTAL_TOKENS // TOKENS_PER_STEP
    stage1_steps = STAGE1_TOKENS // TOKENS_PER_STEP
    stable_steps = stage1_steps - MIX_START_TOKENS // TOKENS_PER_STEP
    cooldown_steps = total_steps - stage1_steps
    print(f"total steps {total_steps}, stable-mix steps {stable_steps}, cooldown steps {cooldown_steps}\n")

    check("stable (unchanged)", STABLE_PATTERN, stable_steps,
          {"l2": Fraction(3, 4), "qa": Fraction(1, 8), "style": Fraction(1, 8)})
    print()
    check("cooldown baseline 50/25/25", ("l2", "l2", "qa", "style"), cooldown_steps,
          {"l2": Fraction(1, 2), "qa": Fraction(1, 4), "style": Fraction(1, 4)})
    print()
    check("cooldown Track D 2/3-1/6-1/6", ("l2", "l2", "l2", "l2", "qa", "style"), cooldown_steps,
          {"l2": Fraction(2, 3), "qa": Fraction(1, 6), "style": Fraction(1, 6)})
    print()
    check("cooldown 60/20/20 (EXPECTED FAIL)", ("l2", "l2", "l2", "qa", "style"), cooldown_steps,
          {"l2": Fraction(3, 5), "qa": Fraction(1, 5), "style": Fraction(1, 5)})
