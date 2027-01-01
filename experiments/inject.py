#!/usr/bin/env python3
"""Inject check / verify / wait / neutral phrases while a model is thinking.

Talks to a running SGLang server with token ids, so the prefix of every
continuation is exactly what the model wrote. Four modes:

end       s1-style. Generate one ordinary thinking trace; whenever the model
          emits </think>, drop it, append the phrase and let it think on, up to
          --max-k times. All phrases branch from the *same* trace, and after
          every step the thinking is also closed to read off the answer, so one
          chain gives the whole curve k = 0..max_k, paired across phrases.
interval  During thinking. After every --interval tokens, at the next blank
          line, append the phrase, at most --cap times; then run to the end.
bias      Constant logit bias on the phrase's tokens during thinking.
alphaone  AlphaOne's schedule (arXiv 2505.24863 and its released code) under a
          total budget of --total-budget tokens, thinking plus answer. Before
          the alpha moment T_m the phrase is put after a blank line with
          probability 1 - t/T_m; after it the first "Wait" the model writes is
          replaced by </think>. T_m = 1.4 x the average thinking length the
          authors hard-coded for their 1.5B model. Conditions: "<phrase>+end"
          both phases, "<phrase>" first phase only, "end" second phase only.
          "<phrase>/250" leaves at least 250 tokens between insertions; without
          it almost every early blank line gets the phrase, which "Wait"
          survives but which sends longer phrases into endless repetition.
          A trace that does not reach </think> within the budget has no answer.

One JSON line per trace is appended to --output; finished traces are skipped
on restart.
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import hashlib
import json
import random
import re
import time
from pathlib import Path

import aiohttp
from slime.rollout.rm_hub.math_utils import extract_answer, grade_answer_verl
from transformers import AutoTokenizer

BENCHES = {
    "aime24": "aime-2024/aime-2024.jsonl",
    "aime25": "aime-2025/aime-2025.jsonl",
    "hmmt25": "hmmt-feb-2025/hmmt-feb-2025.jsonl",
    "amc23": "amc-2023/amc-2023.jsonl",
    "math500": "math-500/math-500.jsonl",
}
PHRASES = {
    "wait": "Wait",
    "check": "Let me check",
    "verify": "Let me verify",
    "neutral": "Let me continue",
}
# Phrases as the model itself writes them, for the alphaone mode.
NATURAL = {"wait": "Wait", "check": "But let me check", "verify": "But let me verify"}
ALPHA_MOMENT = {"aime24": 6300, "amc23": 4200, "math500": 3430}
BIAS_WORDS = {"wait": ["wait", "Wait"], "check": ["check", "Check"], "verify": ["verify", "Verify"]}
SUFFIX = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
COUNT_RES = {
    "wait": re.compile(r"\bwait\b", re.I),
    "check": re.compile(r"\b(?:double-)?check\w*\b", re.I),
    "verify": re.compile(r"\bverif\w*\b", re.I),
}


def seed_of(*parts) -> int:
    return int.from_bytes(hashlib.sha256(repr(parts).encode()).digest()[:4], "big") % (2**31 - 1)


class Runner:
    def __init__(self, args):
        self.args = args
        self.tok = AutoTokenizer.from_pretrained(args.model_path)
        self.end_think = self.tok.convert_tokens_to_ids("</think>")
        self.eos = self.tok.eos_token_id
        assert isinstance(self.end_think, int) and self.end_think != self.tok.unk_token_id
        self.session = None

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    def prompt_ids(self, question):
        text = self.tok.apply_chat_template(
            [{"role": "user", "content": question + SUFFIX}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        if not text.rstrip().endswith("<think>"):
            text += "<think>\n"
        return self.encode(text)

    async def generate(self, ids, max_new, seed, stop_ids=None, stop=None, bias=None):
        params = {
            "max_new_tokens": int(max_new),
            "temperature": self.args.temperature,
            "top_p": self.args.top_p,
            "top_k": self.args.top_k,
            "sampling_seed": seed,
            "skip_special_tokens": False,
            "no_stop_trim": True,
        }
        if stop_ids:
            params["stop_token_ids"] = stop_ids
        if stop:
            params["stop"] = stop
        if bias:
            params["logit_bias"] = bias
        body = {"input_ids": ids, "sampling_params": params}
        for attempt in range(4):
            try:
                async with self.session.post(self.args.endpoint, json=body) as response:
                    if response.status != 200:
                        raise RuntimeError(f"HTTP {response.status}: {(await response.text())[:300]}")
                    out = await response.json()
                break
            except (aiohttp.ClientError, RuntimeError):
                if attempt == 3:
                    raise
                await asyncio.sleep(2**attempt)
        reason = out["meta_info"]["finish_reason"] or {}
        new = list(out["output_ids"])
        ended = False  # the model tried to stop thinking (or stop altogether)
        if new and new[-1] in (self.end_think, self.eos):
            new.pop()
            ended = True
        return new, ended, reason.get("type")

    async def think(self, ids, budget, seed, bias=None):
        """Think until </think>; returns (new ids, truncated)."""
        if budget <= 0:
            return [], True
        new, ended, _ = await self.generate(ids, budget, seed, stop_ids=[self.end_think], bias=bias)
        return new, not ended

    async def answer(self, prompt, think, label, seed):
        """Close the thinking and read off the final answer."""
        ids = prompt + think + [self.end_think] + self.encode("\n\n")
        new, _, _ = await self.generate(ids, self.args.answer_tokens, seed)
        text = self.tok.decode(new)
        return {"correct": bool(grade_answer_verl(text, label)), "pred": extract_answer(text), "answer_tokens": len(new)}

    def append_phrase(self, think, phrase):
        """Strip trailing white space, start a new paragraph with the phrase."""
        think = list(think)
        while think and not self.tok.decode([think[-1]]).strip():
            think.pop()
        if think:
            last = self.tok.decode([think[-1]])
            if "\ufffd" in last:
                think += self.encode("\n\n")
            else:
                think[-1:] = self.encode(last.rstrip() + "\n\n")
        return think + self.encode(phrase)

    def counts(self, text):
        return {name: len(regex.findall(text)) for name, regex in COUNT_RES.items()}

    async def run_end(self, key, prompt, label):
        budget = self.args.max_think
        base, truncated = await self.think(prompt, budget, seed_of(key, "think"))
        first = await self.answer(prompt, base, label, seed_of(key, "ans"))
        text = self.tok.decode(base)
        record = {
            "base": {**first, "think_tokens": len(base), "truncated": truncated, "counts": self.counts(text), "text": text},
            "chains": {},
        }
        if truncated:
            return record

        async def chain(name):
            think, steps = base, []
            for k in range(1, self.args.max_k + 1):
                start = self.append_phrase(think, PHRASES[name])
                new, cut = await self.think(prompt + start, budget - len(start), seed_of(key, name, k))
                think = start + new
                result = await self.answer(prompt, think, label, seed_of(key, name, k, "ans"))
                steps.append({"k": k, **result, "think_tokens": len(think), "truncated": cut, "added": self.tok.decode(new)})
                if cut:
                    break
            record["chains"][name] = steps

        await asyncio.gather(*(chain(name) for name in self.args.phrases))
        return record

    async def run_interval(self, key, prompt, label, name, cap):
        budget, think, positions = self.args.max_think, [], []
        ended = truncated = False
        for k in range(cap):
            new, ended, _ = await self.generate(
                prompt + think, min(self.args.interval, budget - len(think)), seed_of(key, k, "a"), stop_ids=[self.end_think]
            )
            think += new
            if ended or len(think) >= budget:
                break
            new, ended, reason = await self.generate(
                prompt + think, min(1024, budget - len(think)), seed_of(key, k, "b"), stop_ids=[self.end_think], stop=["\n\n"]
            )
            think += new
            if ended or len(think) >= budget - 16:
                break
            if reason == "stop":
                think = self.append_phrase(think, PHRASES[name])
                positions.append(len(think))
        if not ended:
            new, truncated = await self.think(prompt + think, budget - len(think), seed_of(key, "tail"))
            think += new
        return await self.finish(key, prompt, think, label, truncated, {"positions": positions, "inserted": len(positions)})

    async def run_bias(self, key, prompt, label, name, value):
        bias = {}
        for word in BIAS_WORDS[name]:
            for form in (word, " " + word):
                ids = self.encode(form)
                if len(ids) == 1:
                    bias[str(ids[0])] = value
        think, truncated = await self.think(prompt, self.args.max_think, seed_of(key, "think"), bias=bias)
        return await self.finish(key, prompt, think, label, truncated, {"bias_tokens": bias})

    async def run_alphaone(self, key, prompt, label, condition):
        total, moment = self.args.total_budget, ALPHA_MOMENT[key[0]]
        name = condition.removesuffix("end").removesuffix("+")
        name, _, gap = name.partition("/")
        gap = int(gap or 0)
        force_end = condition.endswith("end")
        rng = random.Random(seed_of(key, "insert"))
        think, positions, ended, forced, step = [], [], False, False, 0
        if name:
            phrase = self.encode(NATURAL[name])
            while not ended and len(think) < moment:
                step += 1
                new, ended, reason = await self.generate(
                    prompt + think, moment - len(think), seed_of(key, step), stop_ids=[self.end_think], stop=["\n\n"]
                )
                think += new
                at_break = reason == "stop" and not ended
                spaced = not positions or len(think) - positions[-1] >= gap
                if at_break and spaced and rng.random() < 1 - len(think) / moment:
                    positions.append(len(think))
                    think = think + phrase
        elif force_end:
            think, ended, _ = await self.generate(prompt, moment, seed_of(key, "first"), stop_ids=[self.end_think])
        if not ended and len(think) < total:
            words = {ids[0] for w in ("Wait", " Wait") if len(ids := self.encode(w)) == 1} if force_end else set()
            new, ended, _ = await self.generate(
                prompt + think, total - len(think), seed_of(key, "tail"), stop_ids=[self.end_think, *words]
            )
            if new and new[-1] in words:
                new, ended, forced = new[:-1], True, True
            think += new
        text = self.tok.decode(think)
        room = total - len(think) - 2
        if ended and room > 0:
            new, _, _ = await self.generate(
                prompt + think + [self.end_think] + self.encode("\n\n"), room, seed_of(key, "ans")
            )
            answer = self.tok.decode(new)
            result = {"correct": bool(grade_answer_verl(answer, label)), "pred": extract_answer(answer), "answer_tokens": len(new)}
        else:
            result = {"correct": False, "pred": None, "answer_tokens": 0}
        return {**result, "think_tokens": len(think), "truncated": not ended, "forced_end": forced, "inserted": len(positions),
                "positions": positions, "counts": self.counts(text), "text": text}

    async def finish(self, key, prompt, think, label, truncated, extra):
        result = await self.answer(prompt, think, label, seed_of(key, "ans"))
        text = self.tok.decode(think)
        return {**result, "think_tokens": len(think), "truncated": truncated, "counts": self.counts(text), **extra, "text": text}

    async def main(self):
        args = self.args
        jobs = []
        for bench in args.benches:
            lines = (args.data_root / BENCHES[bench]).read_text().splitlines()
            for index, line in enumerate(lines[: args.limit or None]):
                row = json.loads(line)
                question = row["prompt"][0]["content"].strip()
                for sample in range(args.sample_start, args.sample_start + args.samples):
                    if args.mode == "end":
                        conditions = [("end", None)]
                    elif args.mode == "interval":
                        conditions = [(p, c) for p in args.phrases for c in args.caps]
                    elif args.mode == "alphaone":
                        conditions = [(c, args.total_budget) for c in args.conditions]
                    else:
                        conditions = [(p, b) for p in args.phrases if p in BIAS_WORDS for b in args.biases]
                    for name, value in conditions:
                        jobs.append((bench, index, sample, name, value, question, str(row["label"])))
        done = set()
        if args.output.exists():
            with gzip.open(args.output, "rt") as handle:
                try:
                    done = {tuple(json.loads(line)["key"]) for line in handle}
                except (EOFError, json.JSONDecodeError) as error:
                    raise SystemExit(f"{args.output} is damaged ({error}); move it away first")
        # Round-robin over samples so that a job cut short still covers every problem.
        jobs = sorted((j for j in jobs if j[:5] not in done), key=lambda j: j[2])
        print(f"{len(jobs)} traces to run, {len(done)} already done", flush=True)

        gate, started, finished, failed = asyncio.Semaphore(args.concurrency), time.time(), 0, 0
        timeout = aiohttp.ClientTimeout(total=None, sock_read=7200)
        async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=0)) as self.session:

            async def one(job):
                nonlocal finished, failed
                bench, index, sample, name, value, question, label = job
                key = (bench, index, sample, name, value)
                async with gate:
                    try:
                        prompt = self.prompt_ids(question)
                        if args.mode == "end":
                            body = await self.run_end(key, prompt, label)
                        elif args.mode == "interval":
                            body = await self.run_interval(key, prompt, label, name, value)
                        elif args.mode == "alphaone":
                            body = await self.run_alphaone(key, prompt, label, name)
                        else:
                            body = await self.run_bias(key, prompt, label, name, value)
                    except Exception as error:  # keep the other traces; reported and non-zero exit below
                        failed += 1
                        print(f"FAILED {key}: {error!r}", flush=True)
                        return
                with gzip.open(args.output, "at") as handle:
                    handle.write(json.dumps({"key": key, "mode": args.mode, "label": label, **body}, ensure_ascii=False) + "\n")
                finished += 1
                if finished % 20 == 0 or finished == len(jobs):
                    print(f"{finished}/{len(jobs)} after {time.time() - started:.0f}s", flush=True)

            await asyncio.gather(*(one(job) for job in jobs))
        print(f"INJECTION DONE finished={finished} failed={failed} seconds={time.time() - started:.0f}")
        if failed:
            raise SystemExit(1)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["end", "interval", "bias", "alphaone"], required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--benches", nargs="+", default=["aime24", "amc23"], choices=list(BENCHES))
    parser.add_argument("--phrases", nargs="+", default=list(PHRASES), choices=list(PHRASES))
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--sample-start", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0, help="first n problems of each benchmark (smoke tests)")
    parser.add_argument("--max-k", type=int, default=8)
    parser.add_argument("--interval", type=int, default=1000)
    parser.add_argument("--caps", type=int, nargs="+", default=[4, 16])
    parser.add_argument("--biases", type=float, nargs="+", default=[1.0, 2.0, 4.0])
    parser.add_argument("--conditions", nargs="+", default=["end", "wait+end", "wait/250+end", "check/250+end", "verify/250+end", "wait/250", "check/250", "verify/250"])
    parser.add_argument("--total-budget", type=int, default=8192)
    parser.add_argument("--max-think", type=int, default=32768)
    parser.add_argument("--answer-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--concurrency", type=int, default=64)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    asyncio.run(Runner(arguments).main())
