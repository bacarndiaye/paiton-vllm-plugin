#!/usr/bin/env python3
"""Reproducible code-generation + concurrency + vision benchmark for Paiton on ms1."""

import argparse
import base64
import concurrent.futures
import json
import os
import re
import struct
import sys
import time
import urllib.request
import zlib


def fetch_metrics(base_url: str) -> dict[str, float]:
    url = base_url.rstrip("/") + "/metrics"
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            txt = resp.read().decode("utf-8", errors="ignore")
    except Exception:
        return {}
    out: dict[str, float] = {}
    for key in (
        "vllm:num_preemptions_total",
        "vllm:spec_decode_num_drafts_total",
        "vllm:spec_decode_num_draft_tokens_total",
        "vllm:spec_decode_num_accepted_tokens_total",
        "vllm:prefix_cache_queries_total",
        "vllm:prefix_cache_hits_total",
        "vllm:request_queue_time_seconds_sum",
        "vllm:request_prefill_time_seconds_sum",
        "vllm:request_decode_time_seconds_sum",
    ):
        m = re.search(rf"^{re.escape(key)}\{{[^}}]*\}}\s+([0-9eE.+\-]+)", txt, re.M)
        if m:
            out[key] = float(m.group(1))
    return out


def call_stream(
    base_url: str,
    api_key: str,
    messages: list,
    max_tokens: int = 512,
    temperature: float = 0.0,
    thinking: bool = False,
    seed: int = 0,
) -> dict:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    body = {
        "model": "qwen4",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
    t0 = time.perf_counter()
    ttft = None
    usage = None
    chunks = 0
    content_parts = []
    reasoning_parts = []
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="ignore").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content") or ""
                r = delta.get("reasoning") or delta.get("reasoning_content") or ""
                if c or r:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    chunks += 1
                    if c:
                        content_parts.append(c)
                    if r:
                        reasoning_parts.append(r)
    t1 = time.perf_counter()
    total = t1 - t0
    comp = (usage or {}).get("completion_tokens", chunks)
    prompt = (usage or {}).get("prompt_tokens", 0)
    cached = ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    gen_time = max(1e-6, total - (ttft or 0.0))
    return {
        "prompt_tokens": prompt,
        "cached_tokens": cached,
        "completion_tokens": comp,
        "ttft_s": round(ttft or total, 3),
        "total_s": round(total, 3),
        "decode_tok_s": round(comp / gen_time, 1),
        "e2e_tok_s": round(comp / total, 1),
        "preview": ("".join(content_parts) or "".join(reasoning_parts))[:70].replace("\n", " "),
    }


SAMPLE_GO = """package billing

import (
    "context"
    "errors"
    "fmt"
    "time"
)

type InvoiceLine struct {
    ID          int64
    Description string
    Quantity    int64
    UnitPrice   int64
    VATRateBps  int64
    DiscountBps int64
}

type Invoice struct {
    ID          int64
    CompanyID   int64
    CustomerID  int64
    Number      string
    Currency    string
    IssuedAt    time.Time
    DueAt       time.Time
    Status      string
    Lines       []InvoiceLine
}

func ComputeLineHT(line InvoiceLine) int64 {
    gross := line.Quantity * line.UnitPrice
    disc := (gross * line.DiscountBps) / 10000
    return gross - disc
}

func ComputeLineVAT(line InvoiceLine) int64 {
    ht := ComputeLineHT(line)
    return (ht * line.VATRateBps) / 10000
}

func ComputeInvoiceTotals(inv Invoice) (ht int64, vat int64, ttc int64) {
    for _, line := range inv.Lines {
        lht := ComputeLineHT(line)
        lvat := ComputeLineVAT(line)
        ht += lht
        vat += lvat
    }
    return ht, vat, ht + vat
}
"""


def make_red_png() -> str:
    w, h = 64, 64
    raw = b"".join(b"\x00" + b"\xff\x00\x00" * w for _ in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )
    return base64.b64encode(png).decode()


def run_bench(base_url: str, api_key: str, tag: str, skip_heavy: bool = False, stress_long: bool = False) -> dict:
    m0 = fetch_metrics(base_url)
    results: dict = {"tag": tag, "ts": time.strftime("%Y-%m-%d %H:%M:%S")}

    go_prompt = (
        "Write a complete, production-ready Go HTTP middleware package implementing a "
        "sliding-window token-bucket rate limiter per client IP with automatic stale-entry "
        "cleanup, Redis-compatible interface, metrics hooks, and unit tests. Output only Go code."
    )
    r1a = call_stream(base_url, api_key, [{"role": "user", "content": go_prompt}], 768, 0.0, False)
    r1b = call_stream(base_url, api_key, [{"role": "user", "content": go_prompt}], 768, 0.7, True)
    results["1a_go_t0_nothink"] = r1a
    results["1b_go_t07_think"] = r1b

    # Copy-heavy code edit (ideal for copy16 + tree)
    edit_src = "\n".join(f"// Section {i}\n{SAMPLE_GO}" for i in range(1, 13))
    edit_prompt = (
        f"Here is a Go file:\n```go\n{edit_src}\n```\n"
        "Reproduce Section 1 verbatim, then add a `RoundingMode string` field to `Invoice`, "
        "validate non-negative quantities, and reproduce ComputeInvoiceTotals using the updated struct. "
        "Output only Go code."
    )
    r2 = call_stream(base_url, api_key, [{"role": "user", "content": edit_prompt}], 768, 0.0, False)
    results["2_code_edit_copy"] = r2

    # Warm-prefix 4-way & 8-way concurrent coding (~20K shared context)
    shared_ctx = "\n".join(f"// Tresogo module {i}\n{SAMPLE_GO}" for i in range(1, 61))
    def worker(idx: int):
        return call_stream(
            base_url,
            api_key,
            [
                {"role": "system", "content": shared_ctx},
                {
                    "role": "user",
                    "content": (
                        f"Task #{idx}: Write comprehensive Go unit tests TestBillingCase{idx} "
                        f"for ComputeLineHT, ComputeLineVAT, and ComputeInvoiceTotals with VAT rate {1000 + idx * 100} bps."
                    ),
                },
            ],
            512,
            0.0,
            False,
        )

    warm = worker(0)
    results["3a_cold_20k_prefill"] = warm

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        r4 = list(ex.map(worker, [1, 2, 3, 4]))
    dt4 = time.perf_counter() - t0
    tok4 = sum(r["completion_tokens"] for r in r4)
    results["3b_4way_warm"] = {
        "wall_s": round(dt4, 2),
        "agg_tok_s": round(tok4 / dt4, 1),
        "decode_per_req": [r["decode_tok_s"] for r in r4],
        "ttft_per_req": [r["ttft_s"] for r in r4],
        "cached_per_req": [r["cached_tokens"] for r in r4],
    }

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        r8 = list(ex.map(worker, [11, 12, 13, 14, 15, 16, 17, 18]))
    dt8 = time.perf_counter() - t0
    tok8 = sum(r["completion_tokens"] for r in r8)
    results["3c_8way_warm"] = {
        "wall_s": round(dt8, 2),
        "agg_tok_s": round(tok8 / dt8, 1),
        "decode_per_req": [r["decode_tok_s"] for r in r8],
        "ttft_per_req": [r["ttft_s"] for r in r8],
        "cached_per_req": [r["cached_tokens"] for r in r8],
    }

    # Heavy multi-session prefix hibernation test (5 distinct ~40K sessions, revisited)
    if not skip_heavy:
        def session_ctx(s: int) -> str:
            return "\n".join(f"// Session {s} file {i} token_salt_{s}_{i}\n{SAMPLE_GO}" for i in range(1, 115))

        t0 = time.perf_counter()
        pass1 = []
        for s in range(1, 6):
            pass1.append(call_stream(
                base_url, api_key,
                [{"role": "system", "content": session_ctx(s)}, {"role": "user", "content": f"Summarize struct Invoice for session {s} in 2 lines."}],
                64, 0.0, False,
            ))
        # Revisit session 1 & 2 (checks whether prefix cache evicted them or extend-cache kept them!)
        revisit = []
        for s in (1, 2):
            revisit.append(call_stream(
                base_url, api_key,
                [{"role": "system", "content": session_ctx(s)}, {"role": "user", "content": f"Now list all fields of InvoiceLine for session {s}."}],
                64, 0.0, False,
            ))
        dt_h = time.perf_counter() - t0
        results["4_multi_session_cache"] = {
            "wall_s": round(dt_h, 2),
            "pass1_prompts": [r["prompt_tokens"] for r in pass1],
            "revisit_ttfts": [r["ttft_s"] for r in revisit],
            "revisit_cached": [r["cached_tokens"] for r in revisit],
        }

    # Long-context multi-session hibernation stress test (6 sessions x ~150K = ~900K tokens > 828K old VRAM cap)
    if stress_long:
        def big_ctx(s: int) -> str:
            return "\n".join(f"// BigSession {s} file {i} unique_salt_{s}_{i}\n{SAMPLE_GO}" for i in range(1, 430))

        t0 = time.perf_counter()
        p1 = []
        for s in range(1, 7):
            p1.append(call_stream(
                base_url, api_key,
                [{"role": "system", "content": big_ctx(s)}, {"role": "user", "content": f"Session {s}: return struct Invoice name only."}],
                32, 0.0, False,
            ))
        rev = []
        for s in (1, 2):
            rev.append(call_stream(
                base_url, api_key,
                [{"role": "system", "content": big_ctx(s)}, {"role": "user", "content": f"Session {s}: list Invoice fields."}],
                64, 0.0, False,
            ))
        results["4b_stress_900k_hibernation"] = {
            "wall_s": round(time.perf_counter() - t0, 2),
            "session_prompts": [r["prompt_tokens"] for r in p1],
            "revisit_ttfts": [r["ttft_s"] for r in rev],
            "revisit_cached": [r["cached_tokens"] for r in rev],
        }

    # Vision check
    b64 = make_red_png()
    rv = call_stream(
        base_url,
        api_key,
        [{
            "role": "user",
            "content": [
                {"type": "text", "text": "What single color is this image? Answer in one word."},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            ],
        }],
        32,
        0.0,
        False,
    )
    results["5_vision"] = rv

    m1 = fetch_metrics(base_url)
    if m0 and m1:
        drafts = m1.get("vllm:spec_decode_num_drafts_total", 0) - m0.get("vllm:spec_decode_num_drafts_total", 0)
        acc = m1.get("vllm:spec_decode_num_accepted_tokens_total", 0) - m0.get("vllm:spec_decode_num_accepted_tokens_total", 0)
        results["metrics_delta"] = {
            "preemptions": int(m1.get("vllm:num_preemptions_total", 0) - m0.get("vllm:num_preemptions_total", 0)),
            "mean_accept_len": round((acc / drafts) + 1.0, 2) if drafts > 0 else 0.0,
            "queue_s": round(m1.get("vllm:request_queue_time_seconds_sum", 0) - m0.get("vllm:request_queue_time_seconds_sum", 0), 2),
            "prefill_s": round(m1.get("vllm:request_prefill_time_seconds_sum", 0) - m0.get("vllm:request_prefill_time_seconds_sum", 0), 2),
            "decode_s": round(m1.get("vllm:request_decode_time_seconds_sum", 0) - m0.get("vllm:request_decode_time_seconds_sum", 0), 2),
        }
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=os.environ.get("PAITON_URL", "http://192.168.1.199:8000"))
    ap.add_argument("--api-key", default=os.environ.get("PAITON_API_KEY", ""))
    ap.add_argument("--tag", default="run")
    ap.add_argument("--skip-heavy", action="store_true")
    ap.add_argument("--stress-long", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    res = run_bench(args.url, args.api_key, args.tag, skip_heavy=args.skip_heavy, stress_long=args.stress_long)
    s = json.dumps(res, indent=2)
    print(s)
    if args.out:
        with open(args.out, "w") as f:
            f.write(s + "\n")


if __name__ == "__main__":
    main()
