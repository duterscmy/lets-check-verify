#!/usr/bin/env python3
"""Summarise the injection runs (numpy, and the project's grader on PYTHONPATH).

Two gradings are reported, applied alike to baseline and injected answers:
  grader  the project's grader on the last *complete* \\boxed{}. (An answer cut
          inside \\boxed{ would otherwise lose the answers it had already given.)
  value   the same, but "2 + 5 = 7" or "m + n = 18" counts as its right-hand
          side, so that merely rewriting the box is not counted as a correction.

Every interval is a bootstrap over problems: problems are resampled, all
samples of a problem stay together. In `end` mode the differences between
phrases and against k=0 are paired on the same original trace.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from slime.rollout.rm_hub.math_utils import grade_answer_verl

REPS = 4000
PHRASES = {"wait": "Wait", "check": "Let me check", "verify": "Let me verify", "neutral": "Let me continue"}
GRADES = {}


def last_complete_box(text):
    """Content of the last \\boxed{...} whose braces are closed."""
    for match in reversed(list(re.finditer(r"\\boxed\s*\{", text))):
        depth = 1
        for i in range(match.end(), len(text)):
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            if depth == 0:
                return text[match.end() : i]
    return None


def grade(pred, label, by_value):
    if pred is None:
        return False
    if by_value and "=" in pred and "=" not in label:
        pred = pred.rsplit("=", 1)[1].strip()
    key = (pred, label)
    if key not in GRADES:
        GRADES[key] = bool(grade_answer_verl("\\boxed{" + pred + "}", label))
    return GRADES[key]


def regrade(row, by_value, text_is_answer):
    """text_is_answer: thinking off, where the saved text contains the answer itself."""
    label = row["label"]

    def fix(state, text):
        pred = state["pred"]
        if pred is None and text_is_answer:
            pred = last_complete_box(text)
        return {**state, "pred": pred, "correct": grade(pred, label, by_value)}

    if "base" not in row:
        return fix(row, row["text"])
    chains = {}
    for name, steps in row["chains"].items():
        text, chains[name] = row["base"]["text"], []
        for step in steps:
            text += "\n\n" + PHRASES[name] + step["added"]
            chains[name].append(fix(step, text))
    return {**row, "base": fix(row["base"], row["base"]["text"]), "chains": chains}


def read(paths):
    rows = {}
    for path in paths:
        with gzip.open(path, "rt") as handle:
            for line in handle:
                row = json.loads(line)
                rows[tuple(row["key"])] = row
    return list(rows.values())


def boot(values, problems, rng):
    """Mean of per-trace values with a 95% interval, resampling problems."""
    groups = defaultdict(list)
    for value, problem in zip(values, problems, strict=True):
        groups[problem].append(value)
    sums = np.array([sum(g) for g in groups.values()], dtype=float)
    sizes = np.array([len(g) for g in groups.values()], dtype=float)
    pick = rng.integers(0, len(sums), size=(REPS, len(sums)))
    means = sums[pick].sum(1) / sizes[pick].sum(1)
    return [float(sums.sum() / sizes.sum()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def state(row, name, k):
    """Outcome after k injections; a chain that ran out of budget stays where it stopped."""
    if k == 0 or row["base"]["truncated"]:
        return row["base"]
    steps = row["chains"][name]
    return steps[min(k, len(steps)) - 1]


def strict(s):
    """Correct only if the model finished thinking by itself."""
    return float(s["correct"] and not s["truncated"])


def analyse_end(rows, rng):
    names = list(next(r for r in rows if r["chains"])["chains"])
    max_k = max(len(c) for r in rows for c in r["chains"].values())
    problems = [f"{r['key'][0]}:{r['key'][1]}" for r in rows]
    base = [state(r, None, 0) for r in rows]
    out = {
        "traces": len(rows),
        "problems": len(set(problems)),
        "base": {
            "accuracy": boot([float(s["correct"]) for s in base], problems, rng),
            "accuracy_strict": boot([strict(s) for s in base], problems, rng),
            "think_tokens": float(np.mean([s["think_tokens"] for s in base])),
            "truncated": float(np.mean([s["truncated"] for s in base])),
            "counts_per_trace": {n: float(np.mean([s["counts"][n] for s in base])) for n in base[0]["counts"]},
        },
        "phrases": {},
        "check_verify_vs_control": {},
    }
    table = {}
    for name in names:
        out["phrases"][name] = {}
        for k in range(1, max_k + 1):
            now = [state(r, name, k) for r in rows]
            good = [float(s["correct"]) for s in now]
            table[name, k] = good
            delta = [g - float(b["correct"]) for g, b in zip(good, base, strict=True)]
            fixed, broken = sum(d > 0 for d in delta), sum(d < 0 for d in delta)
            out["phrases"][name][k] = {
                "accuracy": boot(good, problems, rng),
                "accuracy_strict": boot([strict(s) for s in now], problems, rng),
                "gain_over_base": boot(delta, problems, rng),
                "wrong_to_right": fixed,
                "right_to_wrong": broken,
                "answer_changed": float(np.mean([s["pred"] != b["pred"] for s, b in zip(now, base, strict=True)])),
                "think_tokens": float(np.mean([s["think_tokens"] for s in now])),
                "truncated": float(np.mean([s["truncated"] for s in now])),
            }
    for name in ("check", "verify"):
        for control in ("neutral", "wait"):
            if name in names and control in names:
                out["check_verify_vs_control"][f"{name}-{control}"] = {
                    k: boot(np.subtract(table[name, k], table[control, k]).tolist(), problems, rng)
                    for k in range(1, max_k + 1)
                }
    return out


def majority(rows, rng, draws=300):
    """Self-consistency baseline: majority vote over n independent base traces."""
    groups = defaultdict(list)
    for r in rows:
        groups[r["key"][0], r["key"][1]].append(r["base"])
    out = {}
    for n in (1, 2, 3, 4, 8):
        if n > min(len(g) for g in groups.values()):
            break
        hits, tokens = [], []
        for g in groups.values():
            right = {s["pred"]: s["correct"] for s in g}
            score = 0.0
            for _ in range(draws):
                votes = Counter(g[i]["pred"] for i in rng.choice(len(g), n, replace=False) if g[i]["pred"] is not None)
                if votes:
                    top = max(votes.values())
                    tied = [p for p, v in votes.items() if v == top]
                    score += np.mean([right[p] for p in tied])
            hits.append(score / draws)
            tokens.append(n * np.mean([s["think_tokens"] for s in g]))
        out[n] = {"accuracy": float(np.mean(hits)), "think_tokens": float(np.mean(tokens))}
    return out


def analyse_flat(rows, base_rows, rng):
    """interval / bias runs, compared with the uninjected traces of the same problems."""
    base_by_problem = defaultdict(list)
    for r in base_rows:
        base_by_problem[f"{r['key'][0]}:{r['key'][1]}"].append(float(r["base"]["correct"]))
    groups = defaultdict(list)
    for r in rows:
        groups[r["key"][3], r["key"][4]].append(r)
    by_problem, out = {}, {}
    for (name, value), group in sorted(groups.items()):
        problems = [f"{r['key'][0]}:{r['key'][1]}" for r in group]
        good = [float(r["correct"]) for r in group]
        cell = defaultdict(list)
        for p, g in zip(problems, good, strict=True):
            cell[p].append(g)
        by_problem[name, value] = {p: float(np.mean(v)) for p, v in cell.items()}
        shared = [p for p in cell if p in base_by_problem]
        out[f"{name}@{value:g}"] = {
            "traces": len(group),
            "accuracy": boot(good, problems, rng),
            "accuracy_strict": boot([strict(r) for r in group], problems, rng),
            "gain_over_base": boot([np.mean(cell[p]) - np.mean(base_by_problem[p]) for p in shared], shared, rng) if shared else None,
            "think_tokens": float(np.mean([r["think_tokens"] for r in group])),
            "truncated": float(np.mean([r["truncated"] for r in group])),
            "inserted": float(np.mean([r.get("inserted", 0) for r in group])),
            "counts_per_trace": {n: float(np.mean([r["counts"][n] for r in group])) for n in group[0]["counts"]},
        }
    contrasts = {}
    for name, value in by_problem:
        for control in ("neutral", "wait"):
            if name in ("check", "verify") and (control, value) in by_problem:
                a, b = by_problem[name, value], by_problem[control, value]
                shared = sorted(set(a) & set(b))
                contrasts[f"{name}-{control}@{value:g}"] = boot([a[p] - b[p] for p in shared], shared, rng)
    return {"conditions": out, "check_verify_vs_control": contrasts}


def pct(ci, sign=False):
    form = "{:+.1f} [{:+.1f}, {:+.1f}]" if sign else "{:.1f} [{:.1f}, {:.1f}]"
    return form.format(*(100 * v for v in ci))


def report_group(rows, rng):
    modes = defaultdict(list)
    for row in rows:
        modes[row["mode"]].append(row)
    out = {}
    for bench in ["all"] + sorted({r["key"][0] for r in rows}):
        pick = {m: [r for r in g if bench in ("all", r["key"][0])] for m, g in modes.items()}
        out[bench] = {}
        print(f"\n#### {bench}")
        if any(any(r["chains"].values()) for r in pick.get("end", [])):
            res = out[bench]["end"] = analyse_end(pick["end"], rng)
            res["majority_vote"] = majority(pick["end"], rng)
            b = res["base"]
            print(f"base: traces {res['traces']} problems {res['problems']} acc {pct(b['accuracy'])} "
                  f"think {b['think_tokens']:.0f} trunc {100 * b['truncated']:.1f}% counts {b['counts_per_trace']}")
            for name, ks in res["phrases"].items():
                for k, s in ks.items():
                    print(f"{name:8s} k={k} acc {100 * s['accuracy'][0]:.1f} gain {pct(s['gain_over_base'], True)} "
                          f"W>R {s['wrong_to_right']} R>W {s['right_to_wrong']} changed {100 * s['answer_changed']:.1f}% "
                          f"think {s['think_tokens']:.0f} trunc {100 * s['truncated']:.1f}%")
            for name, ks in res["check_verify_vs_control"].items():
                print(f"{name:16s} " + "  ".join(f"k{k} {pct(ks[k], True)}" for k in ks if k in (1, 2, 4, 8)))
            print("majority vote (n: accuracy, tokens)",
                  {n: (round(100 * v["accuracy"], 1), round(v["think_tokens"])) for n, v in res["majority_vote"].items()})
        if pick.get("interval"):
            res = out[bench]["interval"] = analyse_flat(pick["interval"], pick.get("end", []), rng)
            print("-- interval")
            for name, s in res["conditions"].items():
                gain = pct(s["gain_over_base"], True) if s["gain_over_base"] else "n/a"
                print(f"{name:12s} n {s['traces']} acc {100 * s['accuracy'][0]:.1f} gain {gain} inserted {s['inserted']:.1f} "
                      f"think {s['think_tokens']:.0f} trunc {100 * s['truncated']:.1f}% counts "
                      + " ".join(f"{k}={v:.1f}" for k, v in s["counts_per_trace"].items()))
            for name, ci in res["check_verify_vs_control"].items():
                print(f"{name:20s} {pct(ci, True)}")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", nargs="+", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--no-think", action="store_true", help="runs with thinking switched off")
    args = parser.parse_args()
    rows = read(args.raw)
    report = {"files": [p.name for p in args.raw], "no_think": args.no_think}
    for name, by_value in (("grader", False), ("value", True)):
        print(f"\n################ {args.output_json.stem}: grading = {name}")
        report[name] = report_group([regrade(r, by_value, args.no_think) for r in rows], np.random.default_rng(0))
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    main()
