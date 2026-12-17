#!/usr/bin/env python3
"""Correctness, host-RAM resume equivalence, thinking-ON accuracy, and concurrency starvation verifier for Paiton ms1."""

import argparse
import base64
import concurrent.futures as cf
import json
import os
import random
import re
import struct
import subprocess
import sys
import time
import urllib.request
import zlib
from pathlib import Path


def fetch_metrics(base_url: str) -> dict[str, float]:
    try:
        txt = urllib.request.urlopen(base_url.rstrip("/") + "/metrics", timeout=10).read().decode("utf-8", "ignore")
    except Exception:
        return {}
    out: dict[str, float] = {}
    for key in (
        "vllm:num_preemptions_total",
        "vllm:prefix_cache_hits_total",
        "vllm:prefix_cache_queries_total",
    ):
        m = re.search(rf"^{re.escape(key)}\{{[^}}]*\}}\s+([0-9eE.+\-]+)", txt, re.M)
        if m:
            out[key] = float(m.group(1))
    return out


def chat(
    base_url: str,
    api_key: str,
    messages: list,
    *,
    temperature: float = 0.0,
    max_tokens: int = 512,
    thinking: bool = True,
    salt: str | None = None,
    stream: bool = False,
) -> dict:
    body: dict = {
        "model": "qwen4",
        "messages": messages,
        "temperature": temperature,
        "top_p": 1.0 if temperature == 0 else 0.95,
        "seed": 0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    if salt:
        body["cache_salt"] = salt
    if stream:
        body["stream"] = True
        body["stream_options"] = {"include_usage": True}

    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    t0 = time.perf_counter()
    if not stream:
        with urllib.request.urlopen(req, timeout=600) as r:
            d = json.load(r)
        dt = time.perf_counter() - t0
        msg = d["choices"][0]["message"]
        u = d.get("usage") or {}
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        return {
            "s": round(dt, 3),
            "ttft_s": round(dt, 3),
            "prompt": u.get("prompt_tokens", 0),
            "cached": cached,
            "comp": u.get("completion_tokens", 0),
            "content": (msg.get("content") or "").strip(),
            "reasoning": (msg.get("reasoning") or msg.get("reasoning_content") or "").strip(),
        }

    ttft = None
    usage = None
    content_parts, reasoning_parts = [], []
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data: "):
                continue
            p = line[6:]
            if p == "[DONE]":
                break
            obj = json.loads(p)
            if obj.get("usage"):
                usage = obj["usage"]
            ch = obj.get("choices") or []
            if ch:
                delta = ch[0].get("delta") or {}
                c = delta.get("content") or ""
                rs = delta.get("reasoning") or delta.get("reasoning_content") or ""
                if c or rs:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    if c:
                        content_parts.append(c)
                    if rs:
                        reasoning_parts.append(rs)
    dt = time.perf_counter() - t0
    u = usage or {}
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    comp = u.get("completion_tokens", 0)
    gen_t = max(1e-6, dt - (ttft or 0.0))
    return {
        "s": round(dt, 3),
        "ttft_s": round(ttft or dt, 3),
        "prompt": u.get("prompt_tokens", 0),
        "cached": cached,
        "comp": comp,
        "decode_tok_s": round(comp / gen_t, 1),
        "content": "".join(content_parts).strip(),
        "reasoning": "".join(reasoning_parts).strip(),
    }


def load_corpus(src: Path, chars: int, skip: int = 0) -> str:
    files = sorted(p for p in src.rglob("*.go") if not p.name.endswith("_test.go"))
    out, n = [], 0
    for p in files[skip:]:
        t = f"// FILE {p.relative_to(src)}\n{p.read_text(errors='ignore')}\n"
        out.append(t)
        n += len(t)
        if n >= chars:
            break
    return "".join(out)


def check_host_resume_in_journal(since_ts: str) -> list[str]:
    try:
        out = subprocess.check_output(
            ["journalctl", "--user", "-u", "paiton.service", "--since", since_ts, "--no-pager"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return [l for l in out.splitlines() if "PAITON_FN_KV_HOST" in l and "resume:" in l]
    except Exception:
        return []


def test_t1_host_ram_resume(base_url: str, api_key: str, src: Path, fillers: int = 4) -> dict:
    rng = random.Random(42)
    needles = {
        f"codeSecret{c}": f"{c[0]}{rng.randint(1000, 9999)}-{rng.randint(10, 99)}"
        for c in ("Alpha", "Bravo", "Charlie", "Delta", "Echo")
    }
    base = load_corpus(src, 460_000)
    parts, step = [], len(base) // 6
    for i, (k, v) in enumerate(needles.items()):
        parts.append(base[i * step : (i + 1) * step] + f'\nconst {k} = "{v}"\n')
    parts.append(base[5 * step :])
    q = (
        "\n\nQuestion : ce code contient cinq constantes nommées codeSecretAlpha, codeSecretBravo, "
        "codeSecretCharlie, codeSecretDelta et codeSecretEcho. Donne leurs valeurs exactes, une par ligne "
        "au format nom=valeur, sans rien d'autre. Puis, sur une dernière ligne, le nom du tout premier "
        "fichier (ligne // FILE)."
    )
    prompt = "".join(parts) + q
    first_file = re.search(r"// FILE (\S+)", base).group(1)

    def score(text: str) -> tuple[int, bool]:
        compact = text.replace(" ", "")
        n_ok = sum(f"{k}={v}" in compact for k, v in needles.items())
        return n_ok, first_file in text

    results = {}
    for mode, thinking, max_tok in (("nothink", False, 200), ("think", True, 2048)):
        salt = f"t1-{mode}-{int(time.time())}"
        print(f"\n[T1 {mode}] Cold A...", flush=True)
        r_cold = chat(
            base_url, api_key, [{"role": "user", "content": prompt}], thinking=thinking, max_tokens=max_tok, salt=salt
        )
        n_c, f_c = score(r_cold["content"])
        print(f"  cold: {r_cold['s']}s prompt={r_cold['prompt']} cached={r_cold['cached']} needles={n_c}/5 file={f_c}", flush=True)

        print(f"[T1 {mode}] Warm A (card cache)...", flush=True)
        r_warm = chat(
            base_url, api_key, [{"role": "user", "content": prompt}], thinking=thinking, max_tokens=max_tok, salt=salt
        )
        n_w, f_w = score(r_warm["content"])
        print(
            f"  warm: {r_warm['s']}s cached={r_warm['cached']} needles={n_w}/5 file={f_w} same_as_cold={r_warm['content'] == r_cold['content']}",
            flush=True,
        )

        # Push A off the ~650K-750K card into 48 GiB host RAM without overflowing host RAM (~4-5 x 140K = ~600K)
        for i in range(fillers):
            fill_prompt = load_corpus(src, 480_000, skip=400 + i * 180) + "\n\nRésume ce code en 5 mots."
            rf = chat(
                base_url,
                api_key,
                [{"role": "user", "content": fill_prompt}],
                thinking=False,
                max_tokens=24,
                salt=f"fill-{mode}-{i}-{int(time.time())}",
            )
            print(f"  filler {i}: {rf['s']}s prompt={rf['prompt']}", flush=True)

        since_ts = time.strftime("%Y-%m-%d %H:%M:%S")
        print(f"[T1 {mode}] Resumed A (HOST RAM expected)...", flush=True)
        r_res = chat(
            base_url, api_key, [{"role": "user", "content": prompt}], thinking=thinking, max_tokens=max_tok, salt=salt
        )
        n_r, f_r = score(r_res["content"])
        host_lines = check_host_resume_in_journal(since_ts)
        in_host = any("in the host pool" in l and "0 in the host pool" not in l for l in host_lines)
        print(
            f"  resumed: {r_res['s']}s cached={r_res['cached']} needles={n_r}/5 file={f_r} "
            f"same_as_cold={r_res['content'] == r_cold['content']} host_pool_confirmed={in_host}",
            flush=True,
        )
        results[mode] = {
            "cold": {k: r_cold[k] for k in ("s", "prompt", "cached", "comp")},
            "warm": {k: r_warm[k] for k in ("s", "cached", "comp")},
            "resumed": {k: r_res[k] for k in ("s", "cached", "comp")},
            "needles_ok": {"cold": n_c, "warm": n_w, "resumed": n_r},
            "first_file_ok": {"cold": f_c, "warm": f_w, "resumed": f_r},
            "exact_match_warm": r_warm["content"] == r_cold["content"],
            "exact_match_resumed": r_res["content"] == r_cold["content"],
            "host_pool_confirmed": in_host,
            "host_resume_logs": host_lines[-3:],
        }
    return results


def test_t2_thinking_accuracy_and_copy(base_url: str, api_key: str, src: Path) -> dict:
    # Real math / Python mental execution WITH thinking=True (must be 100% right!)
    math_tasks = [
        ("Calcule 7843 * 67. Réponds uniquement par le nombre.", str(7843 * 67)),
        ("Calcule 9157 * 89. Réponds uniquement par le nombre.", str(9157 * 89)),
        (
            "Que affiche ce programme Python ? Réponds uniquement par le nombre.\nprint(sum(i*i for i in range(1, 17)) % 97)",
            str(sum(i * i for i in range(1, 17)) % 97),
        ),
        (
            "Que affiche ce programme Python ? Réponds uniquement par le nombre.\nprint(sum(i*i for i in range(1, 23)) % 97)",
            str(sum(i * i for i in range(1, 23)) % 97),
        ),
    ]

    # 4 exact Go function renames (copy-heavy, tests COPY16 + TREE correctness)
    go_tasks = []
    for p in sorted(src.rglob("*.go")):
        if p.name.endswith("_test.go"):
            continue
        for m in re.finditer(r"^func [^\n]*\{\n(?:.*\n){20,55}?^\}\n", p.read_text(errors="ignore"), re.M):
            body = m.group(0)
            ids = [i for i in set(re.findall(r"\b([a-z][a-zA-Z]{3,})\s*:=", body)) if len(re.findall(rf"\b{i}\b", body)) >= 3]
            if ids:
                ident = sorted(ids)[0]
                new = ident + "Renomme"
                go_tasks.append((body, ident, new))
                break
        if len(go_tasks) >= 4:
            break

    print("\n[T2] Running thinking=True math + Go copy-rename (sequential then 8-way concurrent)...", flush=True)
    seq_math_ok = 0
    math_details = []
    for q, exp in math_tasks:
        r = chat(base_url, api_key, [{"role": "user", "content": q}], thinking=True, max_tokens=2048)
        got_nums = re.findall(r"-?\d+", r["content"])
        passed = bool(got_nums) and got_nums[-1] == exp
        seq_math_ok += int(passed)
        math_details.append({"expected": exp, "got": r["content"][:60], "ok": passed, "s": r["s"]})

    # Concurrent 8-way (4 math with thinking=True + 4 Go copy-renames with thinking=False)
    def run_go_rename(item):
        body, ident, new = item
        q = (
            f"Réécris exactement cette fonction Go en renommant uniquement l'identifiant Go `{ident}` en `{new}` "
            f"(ne touche pas aux commentaires ni aux chaînes littérales). Réponds uniquement par le code Go.\n\n{body}"
        )
        r = chat(base_url, api_key, [{"role": "user", "content": q}], thinking=False, max_tokens=1024, stream=True)
        txt = re.sub(r"^```[a-z]*\n|\n```$", "", r["content"].strip())
        ok_code = (new in txt) and (body.splitlines()[0].split("(")[0] in txt) and (len(txt) >= int(len(body) * 0.85))
        return {"ident": ident, "ok": ok_code, "decode_tok_s": r["decode_tok_s"], "s": r["s"]}

    seq_go = [run_go_rename(g) for g in go_tasks]

    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        f_math = [ex.submit(chat, base_url, api_key, [{"role": "user", "content": q}], thinking=True, max_tokens=2048) for q, _ in math_tasks]
        f_go = [ex.submit(run_go_rename, g) for g in go_tasks]
        conc_math_ok = 0
        for fut, (_, exp) in zip(f_math, math_tasks):
            r = fut.result()
            got_nums = re.findall(r"-?\d+", r["content"])
            conc_math_ok += int(bool(got_nums) and got_nums[-1] == exp)
        conc_go = [f.result() for f in f_go]

    print(
        f"  math(thinking=True): seq={seq_math_ok}/{len(math_tasks)} conc={conc_math_ok}/{len(math_tasks)} | "
        f"go_rename: seq={sum(x['ok'] for x in seq_go)}/{len(seq_go)} (tok/s={[x['decode_tok_s'] for x in seq_go]}) "
        f"conc={sum(x['ok'] for x in conc_go)}/{len(conc_go)}",
        flush=True,
    )
    return {
        "math_thinking_seq": f"{seq_math_ok}/{len(math_tasks)}",
        "math_thinking_conc8": f"{conc_math_ok}/{len(math_tasks)}",
        "math_details": math_details,
        "go_rename_seq": seq_go,
        "go_rename_conc8": conc_go,
    }


def test_t3_starvation_100k_under_load(base_url: str, api_key: str, src: Path, bg_workers: int = 7) -> dict:
    """Measure TTFT of a 100K prompt arriving while bg_workers are actively decoding."""
    print(f"\n[T3] Starvation test: 100K prompt while {bg_workers} agents decode...", flush=True)
    ctx_100k = load_corpus(src, 350_000, skip=900)
    needle = "STARVATION_CHECK_94721"
    mid = len(ctx_100k) // 2
    long_prompt = (
        ctx_100k[:mid]
        + f'\nconst verifyToken = "{needle}"\n'
        + ctx_100k[mid:]
        + "\n\nQuelle est la valeur exacte de la constante verifyToken ? Réponds uniquement par la valeur."
    )

    def bg(i: int):
        return chat(
            base_url,
            api_key,
            [{"role": "user", "content": f"Écris un module Go complet de cache LRU thread-safe #{i} avec tests unitaires."}],
            thinking=False,
            max_tokens=768,
            stream=True,
        )

    with cf.ThreadPoolExecutor(max_workers=bg_workers + 1) as ex:
        bg_futs = [ex.submit(bg, i) for i in range(bg_workers)]
        time.sleep(0.6)  # let bg workers enter active decode
        long_fut = ex.submit(
            chat,
            base_url,
            api_key,
            [{"role": "user", "content": long_prompt}],
            thinking=False,
            max_tokens=64,
            salt=f"starve-{int(time.time())}",
            stream=True,
        )
        r_long = long_fut.result()
        r_bgs = [f.result() for f in bg_futs]

    ok_needle = needle in r_long["content"]
    print(
        f"  100K prompt ({r_long['prompt']} tok) under {bg_workers} decoders: "
        f"TTFT={r_long['ttft_s']}s total={r_long['s']}s needle_ok={ok_needle} | "
        f"bg_decode_tok_s={[r['decode_tok_s'] for r in r_bgs]}",
        flush=True,
    )
    return {
        "prompt_tokens": r_long["prompt"],
        "ttft_s": r_long["ttft_s"],
        "total_s": r_long["s"],
        "needle_ok": ok_needle,
        "bg_workers": bg_workers,
        "bg_decode_tok_s": [r["decode_tok_s"] for r in r_bgs],
    }


def test_t4_vision(base_url: str, api_key: str) -> dict:
    def make_png(rgb):
        w, h = 64, 64
        raw = b"".join(b"\x00" + bytes(rgb) * w for _ in range(h))
        def chunk(tag, data):
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        return base64.b64encode(
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw))
            + chunk(b"IEND", b"")
        ).decode()

    msgs = [{
        "role": "user",
        "content": [
            {"type": "text", "text": "Name the color of image 1 and image 2 in English (one short sentence)."},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{make_png((255, 0, 0))}"}},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{make_png((0, 0, 255))}"}},
        ],
    }]
    r_nt = chat(base_url, api_key, msgs, thinking=False, max_tokens=64, stream=True)
    r_th = chat(base_url, api_key, msgs, thinking=True, max_tokens=512, stream=True)
    ok_nt = "red" in r_nt["content"].lower() and "blue" in r_nt["content"].lower()
    ok_th = "red" in r_th["content"].lower() and "blue" in r_th["content"].lower()
    print(f"\n[T4 Vision] nothink={ok_nt} ({r_nt['s']}s: {r_nt['content']!r}) | think={ok_th} ({r_th['s']}s: {r_th['content']!r})", flush=True)
    return {"nothink_ok": ok_nt, "think_ok": ok_th, "nothink": r_nt["content"], "think": r_th["content"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=os.environ.get("PAITON_URL", "http://192.168.1.199:8000"))
    ap.add_argument("--api-key", default=os.environ.get("PAITON_API_KEY", ""))
    ap.add_argument("--src", type=Path, default=Path("/data/projets/tresogo/go-backend"))
    ap.add_argument("--fillers", type=int, default=4)
    ap.add_argument("--bg-workers", type=int, default=7)
    ap.add_argument("--only", default="t1,t2,t3,t4")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    only = set(args.only.split(","))
    m0 = fetch_metrics(args.url)
    report: dict = {"ts": time.strftime("%Y-%m-%d %H:%M:%S")}
    if "t1" in only:
        report["t1_host_ram_resume"] = test_t1_host_ram_resume(args.url, args.api_key, args.src, fillers=args.fillers)
    if "t2" in only:
        report["t2_thinking_and_copy"] = test_t2_thinking_accuracy_and_copy(args.url, args.api_key, args.src)
    if "t3" in only:
        report["t3_starvation_100k"] = test_t3_starvation_100k_under_load(args.url, args.api_key, args.src, bg_workers=args.bg_workers)
    if "t4" in only:
        report["t4_vision"] = test_t4_vision(args.url, args.api_key)
    m1 = fetch_metrics(args.url)
    report["preemptions_delta"] = int(m1.get("vllm:num_preemptions_total", 0) - m0.get("vllm:num_preemptions_total", 0))
    print("\n=== SUMMARY JSON ===")
    s = json.dumps(report, indent=2, ensure_ascii=False)
    print(s)
    if args.out:
        Path(args.out).write_text(s + "\n")


if __name__ == "__main__":
    main()
