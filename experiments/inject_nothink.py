#!/usr/bin/env python3
"""The injections of inject.py with Qwen3's thinking switched off.

The reasoning is then ordinary answer text that ends with <|im_end|>. So "the
model wants to stop" means <|im_end|> instead of </think>, no separate answer
is generated, and the answer after every step is the last \\boxed{} so far.
"""

from __future__ import annotations

import asyncio

from inject import SUFFIX, Runner, extract_answer, grade_answer_verl, parse_args


class NoThinkRunner(Runner):
    def __init__(self, args):
        super().__init__(args)
        self.end_think = self.eos

    def prompt_ids(self, question):
        text = self.tok.apply_chat_template(
            [{"role": "user", "content": question + SUFFIX}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        assert text.endswith("<think>\n\n</think>\n\n"), text[-80:]
        return self.encode(text)

    async def answer(self, prompt, think, label, seed):
        text = self.tok.decode(think)
        return {"correct": bool(grade_answer_verl(text, label)), "pred": extract_answer(text), "answer_tokens": 0}


if __name__ == "__main__":
    arguments = parse_args()
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    asyncio.run(NoThinkRunner(arguments).main())
