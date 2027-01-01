#!/usr/bin/env python3
"""End-of-answer injection with thinking off, on top of saved baseline answers.

BASE_FROM  output of inject_nothink.py --mode end --max-k 0; its answers are
           the k = 0 state, so baseline and injection share the same answers.
STEP_CAP   most tokens one continuation may write. Forced continuations often
           loop until the length limit; a continuation that reaches the cap is
           marked truncated, keeps its last \\boxed{} and ends the chain.
"""

from __future__ import annotations

import asyncio
import gzip
import json
import os

from inject import PHRASES, parse_args, seed_of
from inject_nothink import NoThinkRunner


class EndRunner(NoThinkRunner):
    def __init__(self, args):
        super().__init__(args)
        self.step_cap = int(os.environ.get("STEP_CAP", "4096"))
        with gzip.open(os.environ["BASE_FROM"], "rt") as handle:
            rows = [json.loads(line) for line in handle]
        self.base = {tuple(row["key"][:3]): row["base"] for row in rows}
        print(f"{len(self.base)} baseline answers, step cap {self.step_cap}", flush=True)

    async def run_end(self, key, prompt, label):
        base = self.base[key[:3]]
        record = {"base": base, "chains": {}, "step_cap": self.step_cap}
        if base["truncated"]:
            return record
        start = self.encode(base["text"])

        async def chain(name):
            text, steps = start, []
            for k in range(1, self.args.max_k + 1):
                prefix = self.append_phrase(text, PHRASES[name])
                room = min(self.step_cap, self.args.max_think - len(prefix))
                new, cut = await self.think(prompt + prefix, room, seed_of(key, name, k))
                text = prefix + new
                result = await self.answer(prompt, text, label, None)
                steps.append({"k": k, **result, "think_tokens": len(text), "truncated": cut, "added": self.tok.decode(new)})
                if cut:
                    break
            record["chains"][name] = steps

        await asyncio.gather(*(chain(name) for name in self.args.phrases))
        return record


if __name__ == "__main__":
    arguments = parse_args()
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    asyncio.run(EndRunner(arguments).main())
