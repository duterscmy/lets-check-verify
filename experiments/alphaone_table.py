#!/usr/bin/env python3
"""AlphaOne-style runs under a total budget of 8,192 tokens, as Markdown tables.

Standard library only. The baseline is the unchanged thinking traces of the
`end` runs: an answer counts only if thinking plus answer fit the budget.
Intervals resample problems (4,000 draws). AIME24 and AMC23 are pooled over
traces; MATH500 is kept apart.
"""

import glob
import gzip
import json
import random
from collections import defaultdict

BUDGET = 8192
NAMES = [("base", "baseline（到上限直接截断）"), ("end", "只收尾"), ("wait+end", "wait + 收尾（原版 AlphaOne）"),
         ("wait/250+end", "wait + 收尾"), ("check/250+end", "check + 收尾"), ("verify/250+end", "verify + 收尾"),
         ("wait/250", "只加 wait"), ("check/250", "只加 check"), ("verify/250", "只加 verify")]
PAIRS = [("wait+end", "end"), ("wait/250+end", "end"), ("check/250+end", "end"), ("verify/250+end", "end"),
         ("check/250+end", "wait/250+end"), ("verify/250+end", "wait/250+end")]


def read(*patterns):
    for pattern in patterns:
        for path in sorted(glob.glob(pattern)):
            with gzip.open(path, "rt") as handle:
                for line in handle:
                    yield json.loads(line)


data = defaultdict(lambda: defaultdict(list))  # condition -> problem -> [(correct, tokens, no answer, forced, inserted)]
for row in read("raw/q3-1.7b-end-s*.jsonl.gz", "raw/q3-1.7b-math500-end.jsonl.gz"):
    b = row["base"]
    used = b["think_tokens"] + 2 + b["answer_tokens"]
    fits = used <= BUDGET
    data["base"][tuple(row["key"][:2])].append((b["correct"] and fits, min(used, BUDGET), not fits, False, 0))
for row in read("raw/q3-1.7b-alphaone-s*.jsonl.gz", "raw/q3-1.7b-alphaone-math500.jsonl.gz"):
    data[row["key"][3]][tuple(row["key"][:2])].append(
        (row["correct"], row["think_tokens"] + 2 + row["answer_tokens"], row["pred"] is None, row["forced_end"], row["inserted"]))


def mean(values):
    return sum(values) / len(values)


def pick(condition, benches, field=0):
    return {p: [t[field] for t in v] for p, v in data[condition].items() if p[0] in benches}


def difference(a, b, benches):
    x, y = pick(a, benches), pick(b, benches)
    problems = sorted(set(x) & set(y))
    d = [mean(x[p]) - mean(y[p]) for p in problems]
    rng = random.Random(0)
    draws = sorted(mean(rng.choices(d, k=len(d))) for _ in range(4000))
    return "{:+.1f}（{:+.1f} 到 {:+.1f}）".format(100 * mean(d), 100 * draws[100], 100 * draws[3899])


def average(condition, benches, field):
    return mean([v for values in pick(condition, benches, field).values() for v in values])


HARD = ("aime24", "amc23")
print("| 条件 | AIME24 | AMC23 | MATH500 | 平均 | 没有答案（AIME24） | 平均 token | 每条插入次数 |")
print("|---|---:|---:|---:|---:|---:|---:|---:|")
for key, name in NAMES:
    acc = [100 * average(key, (b,), 0) for b in ("aime24", "amc23", "math500")]
    tokens = mean([average(key, (b,), 1) for b in ("aime24", "amc23", "math500")])
    inserted = mean([average(key, (b,), 4) for b in ("aime24", "amc23", "math500")])
    print(f"| {name} | " + " | ".join(f"{a:.1f}" for a in acc) + f" | {mean(acc):.1f} | {100 * average(key, ('aime24',), 2):.0f}% | {tokens:,.0f} | {inserted:.1f} |")
print("\n| 相对 baseline | AIME24 + AMC23 | MATH500 |\n|---|---:|---:|")
for key, name in NAMES[1:]:
    print(f"| {name} | {difference(key, 'base', HARD)} | {difference(key, 'base', ('math500',))} |")
print("\n| 直接比较 | AIME24 + AMC23 | MATH500 |\n|---|---:|---:|")
label = dict(NAMES)
for a, b in PAIRS:
    print(f"| {label[a]} − {label[b]} | {difference(a, b, HARD)} | {difference(a, b, ('math500',))} |")
print("\n条数：" + "，".join(f"{label[k]} {sum(map(len, v.values()))}" for k, v in data.items()))
