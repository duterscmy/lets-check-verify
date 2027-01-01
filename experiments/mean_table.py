#!/usr/bin/env python3
"""Mean accuracy of every method and setting as two Markdown tables.

Standard library only, so it runs on the login node. It reuses the grades
saved during generation: a (answer, label) pair is looked up among them, and
only pairs never graded are compared as strings. As in the "value" grading of
analyze_inject.py, "2 + 5 = 7" counts as 7 and the last complete \\boxed{}
is used when an answer was cut off.
"""

import glob
import gzip
import json
import sys
from collections import defaultdict

BENCHES = ["aime24", "amc23", "math500"]
WORDS = {"check": "Let me check", "verify": "Let me verify", "wait": "Wait", "neutral": "Let me continue"}


def read(patterns):
    for pattern in patterns:
        for path in sorted(glob.glob(pattern)):
            with gzip.open(path, "rt") as handle:
                for line in handle:
                    yield json.loads(line)


def last_complete_box(text):
    at = len(text)
    while (at := text.rfind("\\boxed{", 0, at)) >= 0:
        depth = 0
        for i in range(at + 6, len(text)):
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            if depth == 0:
                return text[at + 7 : i]
    return None


def plain(answer):
    """Spelling-insensitive form, for the few answers that were never graded."""
    for old, new in (("dfrac", "frac"), ("tfrac", "frac"), ("\\left", ""), ("\\right", ""), ("\\,", ""), ("\\!", ""), ("\\ ", ""),
                     ("^\\circ", ""), ("\\$", ""), ("$", ""), (",\\!", ""), (" ", "")):
        answer = answer.replace(old, new)
    return answer.rstrip(".")


def collect(patterns, no_think):
    grades, answers, tokens, unseen = {}, defaultdict(list), defaultdict(list), set()

    def add(name, bench, state, label, text):
        pred = state["pred"]
        if pred is None and no_think:
            pred = last_complete_box(text())
        elif pred is not None:
            grades[pred, label] = state["correct"]
        answers[name, bench].append((pred, label))
        tokens[name, bench].append(state["think_tokens"])

    for row in read(patterns):
        bench, label = row["key"][0], row["label"]
        if row["mode"] == "interval":
            add(("interval", row["key"][3], row["key"][4]), bench, row, label, lambda: row["text"])
            continue
        base = row["base"]
        add(("base",), bench, base, label, lambda: base["text"])
        for word in WORDS:
            steps = row["chains"].get(word, [])
            for k in (1, 2, 4, 8):
                used = steps[: min(k, len(steps))]
                add(("end", word, k), bench, used[-1] if used else base, label,
                    lambda: base["text"] + "".join("\n\n" + WORDS[word] + s["added"] for s in used))

    def correct(pred, label):
        if pred is None:
            return False
        if "=" in pred and "=" not in label:
            pred = pred.rsplit("=", 1)[1].strip()
        if (pred, label) not in grades:
            unseen.add((pred, label))
            return plain(pred) == plain(label)
        return grades[pred, label]

    acc = {key: 100 * sum(correct(*a) for a in v) / len(v) for key, v in answers.items()}
    print(f"{len(unseen)} pairs compared as strings, {sum(plain(p) == plain(l) for p, l in unseen)} equal", file=sys.stderr)
    return acc, {key: sum(v) / len(v) for key, v in tokens.items()}


def table(acc, tokens):
    print("| 方法 | 超参 | AIME24 | AMC23 | MATH500 | 三者平均 | 平均 token |\n|---|---|---:|---:|---:|---:|---:|")
    rows = [(("base",), "baseline（不干预）", "—")]
    rows += [(("end", w, k), f"结尾注入 {w}", f"{k} 次") for w in WORDS for k in (1, 2, 4, 8)]
    rows += [(("interval", w, c), f"中途注入 {w}", f"最多 {c} 次") for w in WORDS for c in (4, 16)]
    for key, name, setting in rows:
        a = [acc[key, b] for b in BENCHES]
        t = sum(tokens[key, b] for b in BENCHES) / 3
        print(f"| {name.replace('neutral', '中性句')} | {setting} | " + " | ".join(f"{x:.1f}" for x in a) + f" | {sum(a) / 3:.1f} | {t:,.0f} |")


if __name__ == "__main__":
    R = "raw/q3-1.7b-"
    print("### 关闭思考\n")
    table(*collect([R + p + ".jsonl.gz" for p in ("nothink-end-s*", "nothink-interval-s*", "nothink-math500-end", "nothink-math500-interval")], True))
    print("\n### 打开思考\n")
    table(*collect([R + p + ".jsonl.gz" for p in ("end-s*", "interval-s*", "math500-end", "math500-interval-c*")], False))
