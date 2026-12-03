#!/usr/bin/env python3
"""Run the same three-turn coding workload against OpenAI-compatible servers."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from statistics import mean, median
import time
from urllib.request import Request, urlopen

from bench_coding import build_shared_repo_context


DEFAULT_MODEL = "Qwen3.8-3.6-27B-blend"

TURNS = (
    (
        "Review the RingSlot indexing scheme. Explain the first correctness issue and propose a small Rust fix.",
        "The indices wrap at u32, so use wrapping subtraction and validate that mask + 1 is a power of two.",
    ),
    (
        "Write a concise Rust unit test for index wraparound. Include the expected length after two writes.",
        "Initialize head and tail at u32::MAX; advance tail twice with wrapping_add and expect the length to be 2.",
    ),
    (
        "Explain how to make the fix safe under two producers. Give the recommended memory orderings in Rust.",
        "",
    ),
)


def memory_available():
    with open("/proc/meminfo", encoding="ascii") as meminfo:
        for line in meminfo:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("MemAvailable is missing")


def run_turn(url, model, messages, max_tokens):
    body = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "top_p": 1,
        "top_k": 1,
        "seed": 42,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "cache_prompt": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request = Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    start = time.perf_counter()
    emissions = []
    content = []
    reasoning = []
    timings = {}
    usage = {}
    finish_reason = None
    done = False
    with urlopen(request, timeout=260) as response:
        for raw in response:
            if not raw.startswith(b"data: "):
                continue
            data = raw[6:].strip()
            if data == b"[DONE]":
                done = True
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(event["error"])
            timings = event.get("timings") or timings
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                text = delta.get("content") or ""
                thought = delta.get("reasoning_content") or ""
                if text or thought:
                    emissions.append(time.perf_counter())
                    content.append(text)
                    reasoning.append(thought)
                finish_reason = choice.get("finish_reason") or finish_reason
    elapsed = time.perf_counter() - start
    gaps = sorted(1000 * (later - earlier) for earlier, later in zip(emissions, emissions[1:]))
    completion_tokens = usage.get("completion_tokens", timings.get("predicted_n"))
    if not done or not finish_reason or not emissions or not completion_tokens:
        raise RuntimeError(f"Incomplete benchmark stream: {finish_reason=}, {usage=}")
    decode_seconds = emissions[-1] - emissions[0]
    matched_request = {key: value for key, value in body.items() if key != "model"}
    return {
        "elapsed_s": elapsed,
        "ttft_ms": 1000 * (emissions[0] - start),
        "sse_decode_tps": (completion_tokens - 1) / decode_seconds if decode_seconds > 0 else None,
        "sse_chunk_gap_ms_mean": mean(gaps) if gaps else None,
        "sse_chunk_gap_ms_p50": median(gaps) if gaps else None,
        "sse_chunk_gap_ms_p95": gaps[int(0.95 * (len(gaps) - 1))] if gaps else None,
        "output_tokens": completion_tokens,
        "input_tokens": usage.get("prompt_tokens"),
        "cached_tokens": timings.get("cache_n", usage.get("prompt_tokens_details", {}).get("cached_tokens")),
        "server_timings": timings,
        "end_to_end_tps": completion_tokens / elapsed,
        "finish_reason": finish_reason,
        "request_sha256": hashlib.sha256(json.dumps(matched_request).encode()).hexdigest(),
        "content_sha256": hashlib.sha256("".join(content).encode()).hexdigest(),
        "reasoning_sha256": hashlib.sha256("".join(reasoning).encode()).hexdigest(),
    }


def run_stream(url, model, system, stream_id, max_tokens):
    history = [{"role": "system", "content": system}]
    turns = []
    started = time.perf_counter()
    for number, (user, assistant) in enumerate(TURNS, 1):
        history.append({"role": "user", "content": f"Session {stream_id}, turn {number}. {user}"})
        turns.append(run_turn(url, model, history, max_tokens))
        history.append({"role": "assistant", "content": assistant})
    output_tokens = sum(turn["output_tokens"] for turn in turns)
    elapsed = time.perf_counter() - started
    return {"stream": stream_id, "turns": turns, "output_tokens": output_tokens,
            "elapsed_s": elapsed, "end_to_end_tps": output_tokens / elapsed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL, help="model ID exposed by the endpoint")
    parser.add_argument("--label", required=True)
    parser.add_argument("--concurrency", type=int, choices=[1, 4, 8], required=True)
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()

    available_before = memory_available()
    url = options.url.rstrip("/")
    context = build_shared_repo_context(f"spark-bench-c{options.concurrency}")
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=options.concurrency) as executor:
        jobs = [executor.submit(run_stream, url, options.model, context, stream_id, options.max_tokens)
                for stream_id in range(options.concurrency)]
        streams = [job.result() for job in jobs]
    elapsed = time.perf_counter() - start
    result = {
        "label": options.label,
        "model": options.model,
        "concurrency": options.concurrency,
        "turns_per_stream": len(TURNS),
        "max_output_tokens_per_turn": options.max_tokens,
        "temperature": 0,
        "elapsed_s": elapsed,
        "aggregate_end_to_end_tps": sum(stream["output_tokens"] for stream in streams) / elapsed,
        "mem_available_before_bytes": available_before,
        "mem_available_after_bytes": memory_available(),
        "streams": streams,
    }
    options.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"{options.label} C={options.concurrency}: {result['aggregate_end_to_end_tps']:.2f} tok/s")


if __name__ == "__main__":
    main()
