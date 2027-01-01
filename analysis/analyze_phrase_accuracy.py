#!/usr/bin/env python3
"""Do reflection phrases go with correct answers once the problem is held fixed?

Reads saved evaluation dumps (32 answers per problem), counts phrase groups in
every answer and compares correct against incorrect answers of the *same
problem from the same model*, so problem difficulty and the model are held
fixed. Three analyses:

A. within-problem difference of phrase density (correct minus incorrect),
   with a bootstrap over problems and a Wilcoxon signed-rank test;
B. a linear probability model with problem fixed effects, all phrase groups
   and log length entered together, bootstrap over problems;
C. accuracy by within-problem tercile of each phrase density.

Everything is reported for the whole answer and for the part before the first
committed answer (`\\boxed`), because checking written after the answer cannot
have produced it. The main population is answers that finished normally and
did not loop. This is correlational: it does not show that adding a phrase
raises accuracy.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy import stats

DATASETS = {
    "aime24": "aime-2024/aime-2024.jsonl",
    "aime25": "aime-2025/aime-2025.jsonl",
    "hmmt25": "hmmt-feb-2025/hmmt-feb-2025.jsonl",
    "amc23": "amc-2023/amc-2023.jsonl",
    "math500": "math-500/math-500.jsonl",
}

PHRASES = {
    "wait": r"\bwait\b",
    "check / verify": r"\b(?:check|verify|double-check|sanity)\w*\b",
    "actually": r"\bactually\b",
    "mistake / error / wrong": r"\b(?:mistake|error|wrong|incorrect)\w*\b",
    "let me re- / go back": r"\blet(?:'s| me| us) (?:re-?\w+|go back|start over)\b",
    "alternatively": r"\balternatively\b",
    "another approach": r"\banother (?:approach|way|method)\b",
    "let me try": r"\blet(?:'s| me| us) try\b",
    "try again / start over": r"\b(?:try again|start over|start again)\b",
    "therefore / thus / hence": r"\b(?:therefore|thus|hence)\b",
    "so": r"\bso\b",
    "but": r"\bbut\b",
}
GROUPS = {
    "wait": ["wait"],
    "check_verify": ["check / verify"],
    "self_negation": ["actually", "mistake / error / wrong", "let me re- / go back"],
    "switch_approach": ["alternatively", "another approach", "let me try", "try again / start over"],
    "conclusion": ["therefore / thus / hence"],
    "so": ["so"],
    "but": ["but"],
}
PHRASE_RES = {name: re.compile(pattern, re.IGNORECASE) for name, pattern in PHRASES.items()}
COMMIT_RE = re.compile(r"\\boxed\s*\{")
FEATURES = list(GROUPS) + list(PHRASES)[2:10]


def question_text(prompt) -> str:
    if isinstance(prompt, list):
        return " ".join(str(m.get("content", "")) for m in prompt if isinstance(m, dict))
    return str(prompt)


def load_questions(data_root: Path):
    questions = []
    for name, rel in DATASETS.items():
        path = data_root / rel
        if not path.exists():
            continue
        with path.open() as handle:
            for index, line in enumerate(handle):
                text = question_text(json.loads(line).get("prompt", "")).strip()
                if text:
                    questions.append((name, index, text))
    return questions


def reward_value(reward) -> float:
    if isinstance(reward, (bool, int, float)):
        return float(reward)
    if isinstance(reward, dict):
        for key in ("score", "reward", "acc", "accuracy", "correct"):
            if isinstance(reward.get(key), (int, float, bool)):
                return float(reward[key])
    return 0.0


def densities(text: str, tokens: float) -> dict:
    counts = {name: len(regex.findall(text)) for name, regex in PHRASE_RES.items()}
    per_1k = 1000.0 / max(tokens, 1.0)
    out = {group: per_1k * sum(counts[m] for m in members) for group, members in GROUPS.items()}
    out.update({name: per_1k * counts[name] for name in list(PHRASES)[2:10]})
    return out


def read_dump(path: Path, model: str, questions, max_len: int):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    samples = payload["samples"] if isinstance(payload, dict) else payload
    cache, rows = {}, []
    for sample in samples:
        if hasattr(sample, "to_dict"):
            sample = sample.to_dict()
        prompt = question_text(sample.get("prompt", ""))
        if prompt not in cache:
            cache[prompt] = next(((n, i) for n, i, q in questions if q in prompt), ("unmatched", None))
        bench, index = cache[prompt]
        if index is None:
            continue
        text = str(sample.get("response") or "")
        n = int(sample.get("response_length") or 0)
        if not text or n <= 0:
            continue
        status = str(getattr(sample.get("status"), "value", sample.get("status")))
        lines = [line.strip() for line in text.split("\n") if len(line.strip()) >= 20]
        dup = (sum(c - 1 for c in Counter(lines).values()) / len(lines)) if lines else 0.0
        commit = COMMIT_RE.search(text)
        cut = commit.start() if commit else len(text)
        pre_tokens = n * cut / len(text)
        rows.append(
            {
                "model": model,
                "bench": bench,
                "problem": f"{bench}:{index}",
                "stratum": f"{model}|{bench}:{index}",
                "correct": reward_value(sample.get("reward")) > 0,
                "length": n,
                "truncated": status == "truncated" or n >= max_len,
                "loop": dup > 0.5,
                "pre_tokens": pre_tokens,
                "pre_fraction": cut / len(text),
                "whole": densities(text, n),
                "pre": densities(text[:cut], pre_tokens) if pre_tokens >= 200 else None,
            }
        )
    return rows


def boot_ci(values_by_cluster: dict, rng, reps: int = 2000):
    """Mean over problems; resample clusters (benchmark problems, shared across models)."""
    clusters = list(values_by_cluster)
    arrays = [np.asarray(values_by_cluster[c], dtype=float) for c in clusters]
    sums = np.array([a.sum() for a in arrays])
    sizes = np.array([len(a) for a in arrays], dtype=float)
    draws = rng.integers(0, len(clusters), size=(reps, len(clusters)))
    means = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def holm(pvalues: dict) -> dict:
    items = sorted(((p, k) for k, p in pvalues.items() if p is not None), key=lambda x: x[0])
    adjusted, running = {}, 0.0
    for rank, (p, key) in enumerate(items):
        running = max(running, min(1.0, p * (len(items) - rank)))
        adjusted[key] = running
    return adjusted


def within_problem(rows, view: str, rng, min_each: int):
    by_stratum = defaultdict(list)
    for row in rows:
        if row[view] is not None:
            by_stratum[row["stratum"]].append(row)
    result, pvalues = {}, {}
    for feature in FEATURES:
        diffs, aucs, clusters, cor_mean, inc_mean = [], [], defaultdict(list), [], []
        for group in by_stratum.values():
            good = [r[view][feature] for r in group if r["correct"]]
            bad = [r[view][feature] for r in group if not r["correct"]]
            if len(good) < min_each or len(bad) < min_each:
                continue
            diff = float(np.mean(good) - np.mean(bad))
            diffs.append(diff)
            clusters[group[0]["problem"]].append(diff)
            cor_mean.append(float(np.mean(good)))
            inc_mean.append(float(np.mean(bad)))
            u = stats.mannwhitneyu(good, bad, alternative="two-sided").statistic
            aucs.append(float(u / (len(good) * len(bad))))
        if len(diffs) < 5:
            result[feature] = {"strata": len(diffs)}
            continue
        nonzero = [d for d in diffs if d != 0]
        p = float(stats.wilcoxon(nonzero).pvalue) if len(nonzero) >= 5 else None
        low, high = boot_ci(clusters, rng)
        pvalues[feature] = p
        result[feature] = {
            "strata": len(diffs),
            "problems": len(clusters),
            "density_correct": float(np.mean(cor_mean)),
            "density_incorrect": float(np.mean(inc_mean)),
            "mean_diff": float(np.mean(diffs)),
            "ci95": [low, high],
            "median_diff": float(np.median(diffs)),
            "share_positive": float(np.mean([d > 0 for d in diffs])),
            "mean_auc": float(np.mean(aucs)),
            "wilcoxon_p": p,
        }
    for feature, value in holm(pvalues).items():
        result[feature]["holm_p"] = value
    return result


def fixed_effects(rows, view: str, rng, with_length: bool, min_n: int = 8, reps: int = 1000):
    """OLS of correctness on standardized densities after removing stratum means."""
    names = list(GROUPS) + (["log_length"] if with_length else [])
    by_stratum = defaultdict(list)
    for row in rows:
        if row[view] is not None:
            by_stratum[row["stratum"]].append(row)
    xs, ys, cluster_ids = [], [], []
    for group in by_stratum.values():
        y = np.array([r["correct"] for r in group], dtype=float)
        if len(group) < min_n or y.min() == y.max():
            continue
        x = np.array(
            [
                [r[view][g] for g in GROUPS]
                + ([math.log(r["length"] if view == "whole" else max(r["pre_tokens"], 1.0))] if with_length else [])
                for r in group
            ]
        )
        xs.append(x - x.mean(axis=0))
        ys.append(y - y.mean())
        cluster_ids.extend([group[0]["problem"]] * len(group))
    if not xs:
        return {}
    x, y = np.concatenate(xs), np.concatenate(ys)
    scale = x.std(axis=0)
    scale[scale == 0] = 1.0
    x = x / scale
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    cluster_ids = np.array(cluster_ids)
    index = {c: np.flatnonzero(cluster_ids == c) for c in np.unique(cluster_ids)}
    keys = list(index)
    draws = []
    for _ in range(reps):
        pick = np.concatenate([index[keys[i]] for i in rng.integers(0, len(keys), len(keys))])
        draws.append(np.linalg.lstsq(x[pick], y[pick], rcond=None)[0])
    draws = np.array(draws)
    return {
        "answers": int(len(y)),
        "problems": len(keys),
        "strata": len(xs),
        "coefficients": {
            name: {
                "beta_per_sd": float(beta[i]),
                "ci95": [float(np.percentile(draws[:, i], 2.5)), float(np.percentile(draws[:, i], 97.5))],
                "sd_within_problem": float(scale[i]),
            }
            for i, name in enumerate(names)
        },
    }


def terciles(rows, view: str, min_n: int = 12):
    by_stratum = defaultdict(list)
    for row in rows:
        if row[view] is not None:
            by_stratum[row["stratum"]].append(row)
    out = {}
    for feature in GROUPS:
        hits, totals = [0, 0, 0], [0, 0, 0]
        for group in by_stratum.values():
            correct = [r["correct"] for r in group]
            if len(group) < min_n or all(correct) or not any(correct):
                continue
            order = stats.rankdata([r[view][feature] for r in group], method="average")
            for rank, row in zip(order, group, strict=True):
                bucket = min(2, int(3 * (rank - 0.5) / len(group)))
                hits[bucket] += row["correct"]
                totals[bucket] += 1
        out[feature] = {
            "accuracy_low_mid_high": [h / t if t else None for h, t in zip(hits, totals, strict=True)],
            "answers": totals,
        }
    return out


def between_problems(rows, view: str):
    """Across problems of one model and benchmark: mean density against accuracy."""
    by_mb = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row[view] is not None:
            by_mb[(row["model"], row["bench"])][row["problem"]].append(row)
    out = {}
    for feature in GROUPS:
        rhos = []
        for problems in by_mb.values():
            if len(problems) < 10:
                continue
            acc = [np.mean([r["correct"] for r in g]) for g in problems.values()]
            dens = [np.mean([r[view][feature] for r in g]) for g in problems.values()]
            if len(set(acc)) > 1 and len(set(dens)) > 1:
                rhos.append(float(stats.spearmanr(dens, acc).statistic))
        out[feature] = {"mean_spearman": float(np.mean(rhos)) if rhos else None, "model_benchmarks": len(rhos)}
    return out


def analyse(rows, rng, min_each):
    return {
        view: {
            "within_problem": within_problem(rows, view, rng, min_each),
            "fixed_effects": fixed_effects(rows, view, rng, with_length=False),
            "fixed_effects_with_length": fixed_effects(rows, view, rng, with_length=True),
            "terciles": terciles(rows, view),
            "between_problems": between_problems(rows, view),
        }
        for view in ("whole", "pre")
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dump", action="append", required=True, help="model_name=path[:max_len]")
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--min-each", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    questions = load_questions(args.data_root)
    rows, sources = [], []
    for spec in args.dump:
        model, rest = spec.split("=", 1)
        path, _, max_len = rest.partition(":")
        new = read_dump(Path(path), model, questions, int(max_len or 32768))
        per_bench = Counter(r["bench"] for r in new)
        sources.append({"model": model, "file": Path(path).parent.name + "/" + Path(path).name, "answers": dict(per_bench)})
        rows.extend(new)
        print(f"{model:45s} {dict(per_bench)}", flush=True)

    rng = np.random.default_rng(args.seed)
    clean = [r for r in rows if not r["truncated"] and not r["loop"]]
    populations = {"finished_no_loop": clean, "all_answers": rows}
    report = {
        "sources": sources,
        "counts": {
            name: {
                "answers": len(pop),
                "correct": sum(r["correct"] for r in pop),
                "strata": len({r["stratum"] for r in pop}),
                "problems": len({r["problem"] for r in pop}),
            }
            for name, pop in populations.items()
        },
        "excluded": {
            "truncated": sum(r["truncated"] for r in rows),
            "loop_not_truncated": sum(r["loop"] and not r["truncated"] for r in rows),
        },
        "pre_fraction_median": {
            "correct": float(np.median([r["pre_fraction"] for r in clean if r["correct"]])),
            "incorrect": float(np.median([r["pre_fraction"] for r in clean if not r["correct"]])),
        },
        "pooled": {name: analyse(pop, rng, args.min_each) for name, pop in populations.items()},
        "by_benchmark": {
            bench: analyse([r for r in clean if r["bench"] == bench], rng, args.min_each)["whole"]["within_problem"]
            for bench in sorted({r["bench"] for r in clean})
        },
        "by_model": {
            model: analyse([r for r in clean if r["model"] == model], rng, args.min_each)["whole"]["within_problem"]
            for model in sorted({r["model"] for r in clean})
        },
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n")

    main_view = report["pooled"]["finished_no_loop"]
    for view in ("whole", "pre"):
        print(f"\n== within problem, finished answers, {view} ==")
        for feature, r in main_view[view]["within_problem"].items():
            if "mean_diff" in r:
                print(
                    f"{feature:26s} strata {r['strata']:4d} correct {r['density_correct']:.3f} incorrect "
                    f"{r['density_incorrect']:.3f} diff {r['mean_diff']:+.3f} [{r['ci95'][0]:+.3f},{r['ci95'][1]:+.3f}] "
                    f"pos {r['share_positive']:.2f} auc {r['mean_auc']:.3f} holm {r.get('holm_p')}"
                )
        for key in ("fixed_effects", "fixed_effects_with_length"):
            print(f"-- {key}, {view} --")
            for name, c in main_view[view][key].get("coefficients", {}).items():
                print(f"{name:18s} {c['beta_per_sd']:+.4f} [{c['ci95'][0]:+.4f},{c['ci95'][1]:+.4f}]")
        print(f"-- terciles, {view} --")
        for feature, r in main_view[view]["terciles"].items():
            print(feature, [None if a is None else round(a, 3) for a in r["accuracy_low_mid_high"]])
    print("PHRASE ACCURACY ANALYSIS DONE")


if __name__ == "__main__":
    main()
