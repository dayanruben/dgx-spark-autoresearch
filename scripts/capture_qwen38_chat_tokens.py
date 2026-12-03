#!/usr/bin/env python3
"""Capture text request token IDs using the retained Qwen chat template."""

import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer

from bench_qwen_match import TURNS, build_shared_repo_context


MODEL = Path("models/qwen38-nvfp4")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    tools = [{"type": "function", "function": {
        "name": "check", "description": "Check café notes",
        "parameters": {"type": "object", "properties": {"items": {"type": "array"}}},
    }}]
    tool_history = [
        {"role": "system", "content": "Use tools as needed."},
        {"role": "user", "content": "Check the notes."},
        {"role": "assistant", "content": "", "reasoning_content": "Use the tool.",
         "tool_calls": [{"name": "check", "arguments": {"items": ["café", 2]}}]},
        {"role": "tool", "content": "done"},
        {"role": "tool", "content": "two"},
    ]
    cases = [
        ("unicode", [{"role": "user", "content": "cafe\u0301   hello\n\t🙂"}], [],
         False, "medium", True),
        ("tools", tool_history, tools, True, "xhigh", True),
        ("strip historical thinking", tool_history + [{"role": "user", "content": "Next."}],
         tools, True, "low", False),
    ]
    history = [{"role": "system", "content": build_shared_repo_context("spark-bench-c1")}]
    for number, (user, answer) in enumerate(TURNS, 1):
        history.append({"role": "user", "content": f"Session 0, turn {number}. {user}"})
        cases.append((f"coding turn {number}", history.copy(), [], False, "medium", True))
        history.append({"role": "assistant", "content": answer})
    traces = [
        dict(name=name, messages=messages, tools=tools, thinking=thinking, effort=effort,
             preserve=preserve, ids=tokenizer.apply_chat_template(
                 messages, tools=tools, enable_thinking=thinking, reasoning_effort=effort,
                 preserve_thinking=preserve, add_generation_prompt=True, tokenize=True,
                 return_dict=False))
        for name, messages, tools, thinking, effort, preserve in cases
    ]
    args.output.write_text(json.dumps(traces, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
