#!/usr/bin/env python3
"""Measure the Basalt micro-turn loop against a running OpenAI-compatible API.

Run in the engine's network namespace, for example:
  docker exec -i ksia-gpus python3 - --base-url http://127.0.0.1:44837 \
    < scripts/bench-turn.py
"""

import argparse
import json
import math
import statistics
import sys
import time
import urllib.error
import urllib.request


def request_json(base_url, path, body=None, timeout=30):
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode()
    headers = {} if body is None else {"Content-Type": "application/json"}
    request = urllib.request.Request(base_url + path, data=data, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", "replace")
        raise RuntimeError(f"{path}: HTTP {error.code}: {detail[:500]}") from error


def engine_completion(base_url, body):
    return request_json(base_url, "/v1/chat/completions", body, timeout=30)


def ban_ids(base_url, candidates, prefix):
    ids = set()
    for candidate in candidates:
        text = candidate["token"]
        if text.startswith(prefix):
            result = request_json(
                base_url,
                "/tokenize",
                {"content": text, "parse_special": True},
            )
            ids.update(result.get("tokens", []))
    if not ids:
        raise RuntimeError("no token ids found for listen candidates")
    return {str(token_id): -100 for token_id in ids}


def percentile(values, percentile):
    ordered = sorted(values)
    rank = max(1, math.ceil(percentile * len(ordered)))
    return ordered[rank - 1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:44837")
    parser.add_argument("--model", help="served model id (defaults to the first /v1/models entry)")
    parser.add_argument("--ticks", type=int, default=60)
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--listen-threshold", type=float, default=0.3)
    parser.add_argument("--listen-prefix", default="<")
    parser.add_argument("--session-id", default="basalt-turn-bench")
    args = parser.parse_args()
    if args.ticks < 1 or args.max_tokens < 1:
        parser.error("--ticks and --max-tokens must be positive")

    base_url = args.base_url.rstrip("/")
    model = args.model
    if not model:
        models = request_json(base_url, "/v1/models")
        entries = models.get("data") or models.get("models") or []
        if not entries or not entries[0].get("id"):
            raise RuntimeError("/v1/models did not return a served model id")
        model = entries[0]["id"]

    messages = [
        {
            "role": "system",
            "content": (
                "You are in an experimental micro-turn conversation. Every 0.6 seconds, "
                "you get the latest speech slice or <no voice>. Reply with at most three "
                "words to say now, or exactly <listen> when you should keep listening. "
                "Do not explain."
            ),
        }
    ]
    total_ms = []
    cached_tokens = []
    retries = 0
    total_input = 0
    total_output = 0
    for tick in range(args.ticks):
        heard = (
            "I'm thinking about what to do next."
            if tick % 4 == 0
            else "<no voice>"
            if tick % 4 == 1
            else "Should I keep going?"
            if tick % 4 == 2
            else "<no voice>"
        )
        messages.append({"role": "user", "content": heard})
        body = {
            "model": model,
            "messages": messages,
            "max_tokens": args.max_tokens,
            "temperature": 0,
            "logprobs": True,
            "top_logprobs": 20,
            "reasoning_budget": 0,
            "enable_thinking": False,
            "reasoning_effort": "off",
            "chat_template_kwargs": {"enable_thinking": False},
            "session_id": args.session_id,
        }
        started = time.perf_counter()
        attempts = []
        first = engine_completion(base_url, body)
        attempts.append(first)
        choice = first["choices"][0]
        text = choice["message"].get("content") or ""
        positions = choice.get("logprobs", {}).get("content") or []
        if not positions or "top_logprobs" not in positions[0]:
            raise RuntimeError(f"tick {tick}: first-position top_logprobs missing")
        top = positions[0]["top_logprobs"]
        probability = sum(
            math.exp(candidate["logprob"])
            for candidate in top
            if candidate["token"].startswith(args.listen_prefix)
        )
        if text.startswith(args.listen_prefix) and probability < args.listen_threshold:
            retry_body = dict(body)
            retry_body["logit_bias"] = ban_ids(base_url, top, args.listen_prefix)
            retry = engine_completion(base_url, retry_body)
            attempts.append(retry)
            text = retry["choices"][0]["message"].get("content") or ""
            retries += 1

        elapsed = (time.perf_counter() - started) * 1000
        total_ms.append(elapsed)
        tick_cached = 0
        for attempt in attempts:
            usage = attempt.get("usage", {})
            tick_cached += usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)
            total_input += usage.get("prompt_tokens", 0)
            total_output += usage.get("completion_tokens", 0)
        cached_tokens.append(tick_cached)
        messages.append({"role": "assistant", "content": text})
        if (tick + 1) % 10 == 0:
            print(f"completed {tick + 1}/{args.ticks} ticks", file=sys.stderr, flush=True)

    print(
        json.dumps(
            {
                "model": model,
                "session_id": args.session_id,
                "ticks": args.ticks,
                "max_tokens": args.max_tokens,
                "top_logprobs": 20,
                "listen_threshold": args.listen_threshold,
                "retry_ticks": retries,
                "retry_rate": retries / args.ticks,
                "median_total_ms": statistics.median(total_ms),
                "p90_total_ms": percentile(total_ms, 0.90),
                "median_cached_tokens_per_tick": statistics.median(cached_tokens),
                "total_cached_tokens": sum(cached_tokens),
                "total_input_tokens_all_attempts": total_input,
                "total_output_tokens_all_attempts": total_output,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
