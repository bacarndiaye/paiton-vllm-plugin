"""Paiton Qwen4-35B-A3B on one AMD Radeon AI PRO R9700: fetch and check the pinned weights, then start vLLM.

The defaults are the measured release mode: 3-bit weights, our drafter on, fp8 KV pages, a context of 499,712 tokens
per request (262,144 with the 4-bit weights), up to 8 requests, thinking off unless a request turns it on, the fast
prompt path with every weight set (--fast-prefill; --exact-prefill gives the exact one), and with --weights 3bit the
draft tree. --weights 3bit-lowrefusal keeps the chain draft (no answer gate ran on those weights). Options that change this are listed in --help;
anything else is refused, because it was not measured. --vision (opt-in) adds image input; see vision/vision.json.
"""
import argparse
import hashlib
import json
import math
import os
import re
import secrets
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEV = Path('/dev')
SYSFS = Path('/sys')
R9700_PCI = ('0x1002', '0x7551')
WRONG_GPU_EXIT = 78  # distinct from argparse (2) and generic startup errors (1)
VIEW = Path('/models/view')  # the weight repo's config.json names this folder (quantization_config.view_dir)
READY = Path('/tmp/paiton-ready')
VISION = HERE / 'vision'  # --vision: settings (vision.json) and the image processor files the weight repos do not carry
TP2_PROFILE = 'engine-profile-tp2.json'  # what --tp 2 changes in engine-profile.json; without --tp 2 it is not read
SEED = '/opt/paiton/cache-seed'  # compile caches of the default commands, one folder per weight set
# --prefix-cache (opt-in): exact prefix caching in vLLM's align mode. One step budget for every --max-num-seqs up to 8
# (2,048 + the drafter rows of 8 requests): one compile range and one seed; prompt chunks stay on 2,048 boundaries.
FAST_PREFILL = {
    'set': {'--max-num-batched-tokens': '8192'},
    'environment': {'PAITON_TP_A8': '1', 'PAITON_TP_A8_SH': '1', 'PAITON_Q4_HC_Q8': '1', 'PAITON_HC_Q8_UP': '15', 'PAITON_HC_Q8_CACHE': '2',
                    'PAITON_FN_QSA_ROWS_FAST': '1', 'PAITON_FN_MOE_PREFILL_ROWS': '8192', 'PAITON_FN_GDN_PF_SUB': '1024',
                    'PYTORCH_ALLOC_CONF': 'max_split_size_mb:256,per_process_memory_fraction:0.95'},
}
PREFIX_CACHE = {
    'drop': ['--no-enable-prefix-caching'],
    'add': ['--enable-prefix-caching', '--mamba-cache-mode', 'align', '--block-size', '2048', '--enable-prompt-tokens-details',
            '--prefix-cache-retention-interval', '8192'],  # keep long prompts after up to 4 new ones
    'set': {'--max-num-batched-tokens': '2132'},
    'environment': {'PAITON_Q4_STATE_COPY': '/opt/paiton/q4/state-copy', 'PAITON_FN_GDN_STATE_PAGES_ALIGN': '1',
                    'PAITON_FN_Q8_ROWS': '2176', 'PAITON_FN_MOE_PREFILL_ROWS': '2176'},
}
# Host RAM a start keeps in use, measured under docker --memory caps (lowram/NOTES-20261207.md): pinned n-gram table
# 19.7 GiB + token embedding 0.95 GiB + the server's processes; --vision adds 1.4-1.5 GiB (2 here, as in the model guide).
# --low-ram: 4.9 GiB that cannot be reclaimed (processes 3.5 + embedding and staging 1.4); the table's pages in the page
# cache come on top and are given back under pressure (served at a 16 GiB cap).
SEATS_PC = 8  # requests at once with --prefix-cache, --extend-cache or the KV pager (gated at 8)
KV_HOST_MAX = 1046528  # the largest context served with --kv-host (gate G3 at 1,044,438 tokens)
KV_HOST_TOKEN_BYTES = 12364800 / 1104  # host pool bytes per token past the card (3-bit QSA block of 1,104 tokens)
RAM_GIB = {'pinned': 25.0, 'low-ram': 5.0}
VISION_RAM_GIB = 2.0
FILLER = 'The quick brown fox jumps over the lazy dog while the river runs past the old mill. '
# Base-image Dockerfile defaults that engine-profile.json intentionally overrides; any other os.environ value
# came from the caller (e.g. docker run -e PAITON_Q4_TREE=0 or -e PAITON_Q4_P3_BUDGET=16) and wins over defaults.
TREE_NEEDS_FP8 = 'Paiton Qwen4-35B-A3B: the draft tree needs --kv fp8'
R8_NOT_WITH_PC = 'Paiton Qwen4-35B-A3B: the fast prompt attention rows (PAITON_FN_QSA_ROWS_FAST) do not run with prefix caching'
COPY16_NOT_WITH_PC = 'Paiton Qwen4-35B-A3B: the copy window (PAITON_Q4_COPY16) does not run with prefix caching in this release'
IMAGE_ENV_DEFAULTS = {
    'PAITON_MOE_GROUPED_PATH': '/opt/paiton/runtime/moe-grouped',
    'PAITON_TP_COLLECTIVE_PATH': '/opt/paiton/runtime/tp-collective',
    'VLLM_PLUGINS': 'register_paiton_models',
    'VLLM_ROCM_USE_AITER': '1',
    'VLLM_ROCM_USE_AITER_UNIFIED_ATTENTION': '1',
}


def bounded(name, low, high):
    def parse(value):
        try:
            n = int(value)
        except ValueError:
            raise argparse.ArgumentTypeError(f'{name} must be an integer')
        if not low <= n <= high:
            raise argparse.ArgumentTypeError(f'{name} must be between {low:,} and {high:,} (validated range)')
        return n
    return parse


def file_sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        while chunk := f.read(16 << 20):
            h.update(chunk)
    return h.hexdigest()


def verify(folder, spec, stamp):
    """Sizes on every start; sha256 of every file once, then again whenever a file's size or mtime changes."""
    try:  # another container sharing --cache may be writing it: an unreadable stamp means check every file again
        seen = json.loads(stamp.read_text())
    except (OSError, ValueError):
        seen = {}
    now = {}
    for name, want in spec['files'].items():
        p = folder / name
        if not p.is_file() or p.stat().st_size != want['bytes']:
            raise SystemExit(f'Missing or wrong-size weight file: {p} (expected {want["bytes"]:,} bytes)')
        key = f'{p.stat().st_size}:{p.stat().st_mtime_ns}'
        if seen.get(name) != [key, want['sha256']]:
            print(f'Checking {name}...', flush=True)
            if file_sha256(p) != want['sha256']:
                raise SystemExit(f'Checksum mismatch: {p}')
        now[name] = [key, want['sha256']]
    stamp.parent.mkdir(parents=True, exist_ok=True)
    tmp = stamp.with_name(f'{stamp.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp')  # containers share PID 1
    try:
        tmp.write_text(json.dumps(now))
        os.replace(tmp, stamp)  # atomic: a reader sees the old stamp or the new one, never a partial file
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def fetch(spec, cache, offline):
    if spec['revision'] == 'TBD':
        raise SystemExit('This build pins no weight revision: mount the weights and pass --weights-dir')
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import RepositoryNotFoundError, RevisionNotFoundError
    print(f"Downloading {spec['repository']} at {spec['revision']} (about 42-45 GB once)...", flush=True)
    try:
        return Path(snapshot_download(repo_id=spec['repository'], revision=spec['revision'],
                                      allow_patterns=list(spec['files']), cache_dir=str(cache / 'hub'),
                                      local_files_only=offline, max_workers=4))
    except (RepositoryNotFoundError, RevisionNotFoundError):  # e.g. a weight set whose upload has not finished
        raise SystemExit(f"{spec['repository']} is not on Hugging Face yet, or not public. "
                         'Start with --weights 3bit or --weights 4bit, or try again later.')


def build_view(repo, vision=False):
    """The runtime reads one flat folder (FORMAT.md section 1): link the repository files under the served names."""
    view_dir = json.loads((repo / 'config.json').read_text()).get('quantization_config', {}).get('view_dir')
    if view_dir != str(VIEW):
        raise SystemExit(f'{repo / "config.json"}: quantization_config.view_dir is {view_dir!r}, this image needs {VIEW}')
    if VIEW.exists():
        for p in VIEW.iterdir():
            p.unlink()
    VIEW.mkdir(parents=True, exist_ok=True)
    links = {f'L{i:02d}.safetensors': f'layers/L{i:02d}.safetensors' for i in range(40)}
    links.update({'mtp-experts.safetensors': 'mtp/mtp-experts.safetensors',
                  'mtp-vision.safetensors': 'common/bf16-mtp-vision.safetensors', 'ple-e4m3': 'common/ple-e4m3'})
    for name in ('model.safetensors', 'manifest.json', 'config.json', 'generation_config.json', 'chat_template.jinja',
                 'tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt'):
        links[name] = name
    for name, rel in links.items():
        (VIEW / name).symlink_to(repo / rel)
    if vision:
        for name in ('preprocessor_config.json', 'video_preprocessor_config.json'):
            (VIEW / name).symlink_to(VISION / name)
    (VIEW / 'w3rot-manifest.json').write_text('{"note": "marker only"}\n')
    return VIEW


def _read(path):
    try:
        return path.read_text().strip()
    except OSError:
        return None


def _sysfs_device(node, sysfs):
    try:
        st = node.stat()
        if stat.S_ISCHR(st.st_mode):  # follows the real device even if docker renamed the node path
            p = sysfs / 'dev' / 'char' / f'{os.major(st.st_rdev)}:{os.minor(st.st_rdev)}' / 'device'
            if p.is_dir():
                return p
    except OSError:
        pass
    return sysfs / 'class' / 'drm' / node.name / 'device'


def _describe_gpu(dev_dir, vendor, device):
    base = f'PCI {vendor.removeprefix("0x")}:{device.removeprefix("0x")}'
    info = []
    if name := _read(dev_dir / 'product_name'):
        info.append(name)
    kv = dict(line.split('=', 1) for line in (_read(dev_dir / 'uevent') or '').splitlines() if '=' in line)
    if drv := kv.get('DRIVER'):
        info.append(f'driver {drv}')
    if slot := kv.get('PCI_SLOT_NAME'):
        info.append(f'slot {slot}')
    if raw := _read(dev_dir / 'mem_info_vram_total'):
        try:
            b = int(raw)
            info.append(f'{b / 2**30:.1f} GiB VRAM' if b >= 1 << 30 else f'{b // (1 << 20)} MiB VRAM')
        except ValueError:
            pass
    return f'{base} ({", ".join(info)})' if info else base


def check_gpu(dev=None, sysfs=None):
    """Refuse to start vLLM unless every render node in the container is an R9700 (PCI 1002:7551), without starting HIP."""
    dev, sysfs = dev or DEV, sysfs or SYSFS
    dri = dev / 'dri'
    nodes = sorted(dri.glob('renderD*')) if dri.is_dir() else []
    hint = ('Render node numbers (/dev/dri/renderD*) can change after a reboot.\n'
            'Start the server again with run-qwen4-35b.sh so it picks the R9700 by PCI ID. '
            'Do not reuse a saved docker run command or a restart policy with a fixed --device.')
    if not nodes:
        if (dev / 'dxg').exists():  # WSL2 passes /dev/dxg and has no Linux PCI render nodes
            return
        print(f'No GPU render node found under {dri}; this image requires an AMD Radeon AI PRO R9700 (PCI 1002:7551).\n{hint}',
              file=sys.stderr, flush=True)
        raise SystemExit(WRONG_GPU_EXIT)
    bad = []
    for node in nodes:
        dev_dir = _sysfs_device(node, sysfs)
        vendor = (_read(dev_dir / 'vendor') or '').lower()
        device = (_read(dev_dir / 'device') or '').lower()
        if (vendor, device) == ('0x1002', '0x1586'):
            # ms1: Strix Halo iGPU stays visible for ROCr init; ROCR_VISIBLE_DEVICES pins the R9700.
            continue
        if (vendor, device) != R9700_PCI:
            what = _describe_gpu(dev_dir, vendor, device) if vendor and device else 'PCI vendor/device ID not found in sysfs'
            bad.append(f'{node} is {what}')
    if bad:
        print(f'Wrong GPU: {"; ".join(bad)}; this image requires an AMD Radeon AI PRO R9700 (PCI 1002:7551).\n{hint}',
              file=sys.stderr, flush=True)
        raise SystemExit(WRONG_GPU_EXIT)


def seed_id(root, weights):
    """Id of one weight set's shipped seed: a hash of its MANIFEST.sha256 lines (None without a manifest)."""
    manifest = Path(root) / 'MANIFEST.sha256'
    if not manifest.is_file():
        return None
    lines = [x for x in manifest.read_text().splitlines() if x.split('  ', 1)[-1].startswith(f'{weights}/')]
    return hashlib.sha256('\n'.join(lines).encode()).hexdigest()[:16] if lines else None


def runtime_cache(cache, weights, kv, default_kv, dry_run):
    """One compile-cache folder per weight set and KV format: the KV format is not part of vLLM's cache key. A new
    folder for the default KV format starts as a copy of the shipped seed (copy, then rename, so a second process sees
    nothing or all of it). A folder seeded by another image (an r1 folder after an upgrade, which would compile again
    and start with a smaller KV cache) is replaced by this image's seed; any other existing folder is not touched.
    Only this compile-cache folder changes: weights and other files in the cache folder stay. PAITON_CACHE_SEED=off
    starts a new folder empty and never replaces one."""
    folder = cache / 'runtime' / f'{weights}-{kv}'
    root = Path(os.environ.get('PAITON_CACHE_SEED', SEED))
    name = weights if kv == default_kv else folder.name  # another KV format: its own seed folder if one ships (fp8-kv3)
    seed = root / name
    use_seed = os.environ.get('PAITON_CACHE_SEED') != 'off' and seed.is_dir()
    sid = seed_id(root, name) if use_seed else None
    state = 'warm' if folder.exists() else 'empty'
    if state == 'empty' and use_seed:
        state = 'seeded'
    elif state == 'warm' and sid and _read(folder / '.paiton-seed-id') != sid:
        state = 'reseeded'
    if state in ('seeded', 'reseeded') and not dry_run:
        tag = f'{os.getpid()}.{secrets.token_hex(4)}'  # containers share PID 1 on a host-mounted cache
        tmp = folder.with_name(f'{folder.name}.seed.{tag}')
        try:
            shutil.copytree(seed, tmp, symlinks=True)
            (tmp / '.paiton-seed').write_text(f'{seed}\n')
            if sid:
                (tmp / '.paiton-seed-id').write_text(f'{sid}\n')
            if state == 'reseeded':
                old = folder.with_name(f'{folder.name}.old.{tag}')
                try:
                    folder.rename(old)
                except FileNotFoundError:
                    old = None
                try:
                    tmp.rename(folder)
                except OSError:
                    if folder.exists():  # another container finished reseeding first
                        state = 'warm'
                    else:
                        raise
                finally:
                    if old is not None:
                        shutil.rmtree(old, ignore_errors=True)
            else:
                try:
                    tmp.rename(folder)
                except OSError:
                    if folder.exists():  # another container finished seeding first
                        state = 'warm'
                    else:
                        raise
        finally:
            if tmp.exists():
                shutil.rmtree(tmp, ignore_errors=True)
    print(f'[paiton.cache] {folder}: {state}', flush=True)
    return {'XDG_CACHE_HOME': str(folder), 'VLLM_CACHE_ROOT': str(folder / 'vllm'), 'TRITON_CACHE_DIR': str(folder / 'triton'),
            'TORCHINDUCTOR_CACHE_DIR': str(folder / 'inductor'), 'AITER_ROOT_DIR': str(folder / 'aiter')}


def ple_raw_plan(repo):
    """(meta, shards) of the E4M3 n-gram export <repo>/common/ple-e4m3/shard_*.safetensors (codes [n, dim] F8_E4M3 +
    row_scale [n] F32 each), as --low-ram lays it out in two raw files (codes.e4m3, row_scale.f32). Same as Flash Next."""
    files = sorted((repo / 'common' / 'ple-e4m3').glob('shard_*.safetensors'), key=lambda q: int(q.name[6:].split('.')[0]))
    shards, rows, dim = [], 0, None
    for f in files:
        with open(f, 'rb') as fh:
            n = int.from_bytes(fh.read(8), 'little')
            h = json.loads(fh.read(n))
        c, r, base = h['codes'], h['row_scale'], 8 + n
        if c['dtype'] != 'F8_E4M3' or r['dtype'] != 'F32' or c['shape'][0] != r['shape'][0] or dim not in (None, c['shape'][1]):
            raise SystemExit(f'{f}: unexpected n-gram export layout ({c["dtype"]} {c["shape"]}, {r["dtype"]} {r["shape"]})')
        dim, rows = c['shape'][1], rows + c['shape'][0]
        shards.append((f, base + c['data_offsets'][0], c['data_offsets'][1] - c['data_offsets'][0],
                       base + r['data_offsets'][0], r['data_offsets'][1] - r['data_offsets'][0]))
    if not shards:
        raise SystemExit(f'--low-ram: no n-gram export in {repo}/common/ple-e4m3')
    return {'format': 1, 'rows_total': rows, 'dim': dim, 'shards': [[f.name, f.stat().st_size] for f, *_ in shards]}, shards


def ensure_ple_raw(repo, out):
    """--low-ram: the n-gram table as two raw files in <out> (built once, 19.7 GiB on disk; reused while meta.json
    matches). The server maps them and reads rows through the page cache instead of pinning the table in RAM."""
    meta, shards = ple_raw_plan(repo)
    size = meta['rows_total'] * (meta['dim'] + 4)
    try:
        have = json.loads((out / 'meta.json').read_text())
        ok = (have == meta and (out / 'codes.e4m3').stat().st_size == meta['rows_total'] * meta['dim']
              and (out / 'row_scale.f32').stat().st_size == meta['rows_total'] * 4)
    except (OSError, ValueError):
        ok = False
    if ok:
        return out
    out.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(out).free
    if free < size + (10 << 30):
        raise SystemExit(f'--low-ram: {out} needs {size / 2**30:.0f} GiB + 10 GiB free disk, has {free / 2**30:.0f} GiB')
    (out / 'meta.json').unlink(missing_ok=True)
    print(f'--low-ram: writing the n-gram table to {out} ({size / 2**30:.1f} GiB, once)...', flush=True)
    tag = f'{os.getpid()}.{secrets.token_hex(4)}'
    for name, pick in (('codes.e4m3', lambda sh: sh[1:3]), ('row_scale.f32', lambda sh: sh[3:5])):
        tmp = out / f'{name}.tmp.{tag}'
        try:
            with open(tmp, 'wb') as dst:
                for sh in shards:
                    off, n = pick(sh)
                    with open(sh[0], 'rb') as src:
                        src.seek(off)
                        while n:
                            chunk = src.read(min(n, 64 << 20))
                            if not chunk:
                                raise SystemExit(f'{sh[0]}: short read')
                            dst.write(chunk)
                            n -= len(chunk)
            os.replace(tmp, out / name)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    meta_tmp = out / f'meta.json.tmp.{tag}'
    try:
        meta_tmp.write_text(json.dumps(meta))
        os.replace(meta_tmp, out / 'meta.json')
    except BaseException:
        meta_tmp.unlink(missing_ok=True)
        raise
    return out


def _parse_mem_stat(text):
    return {p[0]: int(p[1]) for ln in text.splitlines() if len(p := ln.split()) == 2 and p[1].isdigit()}


def host_ram_gib(read=lambda p: Path(p).read_text()):
    """RAM this container can use, in GiB: MemAvailable, at most the cgroup v2/v1 limit minus active use; None if unknown."""
    vals = []
    try:
        vals.append(int(re.search(r'MemAvailable:\s+(\d+)', read('/proc/meminfo')).group(1)) / 2**20)
    except (OSError, AttributeError):
        pass
    cg_done = False
    try:
        v = read('/sys/fs/cgroup/memory.max').strip()
        cg_done = True
        if v != 'max':
            st = _parse_mem_stat(read('/sys/fs/cgroup/memory.stat'))
            cur = int(read('/sys/fs/cgroup/memory.current').strip())
            free_b = max(0, int(v) - cur + st.get('active_file', 0) + st.get('inactive_file', 0))
            vals.append(free_b / 2**30)
    except (OSError, ValueError, KeyError):
        pass
    if not cg_done:
        try:
            lim = int(read('/sys/fs/cgroup/memory/memory.limit_in_bytes').strip())
            if 0 < lim < (1 << 60):  # cgroup v1 unlimited sentinel is ~2^63
                use = int(read('/sys/fs/cgroup/memory/memory.usage_in_bytes').strip())
                st = _parse_mem_stat(read('/sys/fs/cgroup/memory/memory.stat'))
                cache = st.get('total_cache', st.get('cache', 0))
                vals.append(max(0, lim - use + cache) / 2**30)
        except (OSError, ValueError, KeyError):
            pass
    return min(vals) if vals else None


def storage_is_rotational(path):
    """True on a spinning disk, False on NVMe/SSD, None when the device cannot be told (network, virtual, pooled)."""
    dev = os.stat(path).st_dev
    try:
        node = (Path('/sys/dev/block') / f'{os.major(dev)}:{os.minor(dev)}').resolve(strict=True)
    except OSError:
        return None
    for folder in (node, node.parent):  # a partition's queue belongs to its disk
        try:
            return (folder / 'queue' / 'rotational').read_text().strip() == '1'
        except OSError:
            continue
    return None


def disk_tier(mode, folder, gib, allow_hdd):
    """--extend-cache disk|auto: (GiB, folder) of the file tier. A folder that cannot hold it is a refusal with
    `disk` (naming what fits) and a printed line with `auto` (None: the start goes on without the file)."""
    def no(why):
        if mode == 'disk':
            sys.exit(f'--extend-cache disk: {why}')
        print(f'Paiton Qwen4-35B-A3B: --extend-cache auto: no disk tier ({why}); idle conversations stay in memory',
              flush=True)

    probe = folder / f'.probe-{os.getpid()}'
    try:
        folder.mkdir(parents=True, exist_ok=True)
        os.close(os.open(probe, os.O_RDWR | os.O_CREAT | os.O_DIRECT, 0o600))
        probe.unlink()
    except OSError as e:
        return no(f'{folder} takes no direct I/O file ({e.strerror}); point --disk-cache-dir at a folder on NVMe/SSD')
    mounts = [ln.split()[1:3] for ln in Path('/proc/mounts').read_text().splitlines()]
    kind = max((m for m in mounts if f'{folder.resolve()}/'.startswith(m[0].rstrip('/') + '/')), key=lambda m: len(m[0]))[1]
    if kind in ('tmpfs', 'ramfs'):
        return no(f'{folder} is on {kind}, which is host RAM; point --disk-cache-dir at a folder on NVMe/SSD')
    if os.stat(folder).st_dev == os.stat('/').st_dev:
        return no(f'{folder} is on the root filesystem (in a container: inside the container, not on a volume); '
                  'mount a volume and point --disk-cache-dir at it')
    if storage_is_rotational(folder) and not allow_hdd:
        return no(f'{folder} is on a spinning disk; point --disk-cache-dir at NVMe/SSD storage or pass '
                  '--disk-cache-allow-hdd')
    free = shutil.disk_usage(folder).free / 2 ** 30
    fits = int(free * 0.9)
    if gib is not None and gib > fits:
        return no(f'--disk-cache-gib {gib} does not fit {folder} ({free:.0f} GiB free); the largest that fits is '
                  f'{fits} GiB')
    gib = gib or int(min(64, free / 4))
    if gib < 1:
        return no(f'{folder} has {free:.1f} GiB free; the disk tier needs at least 4 GiB free')
    print(f'Paiton Qwen4-35B-A3B: --extend-cache {mode}: disk tier of {gib} GiB in {folder}: K/V pages of idle '
          'conversations are written to one file there; it is removed when the server stops', flush=True)
    return gib, folder


def ram_check(low_ram, vision, have, pool=0.0):
    """A line on host RAM, or None (default start with enough RAM: r2.1's output). Too little: name the shortfall and
    point to --low-ram; never switch on its own. pool: GiB of --kv-host host pool."""
    need = RAM_GIB['low-ram' if low_ram else 'pinned'] + (VISION_RAM_GIB if vision else 0) + pool
    if have is None:
        return f'[paiton.ram] free RAM unknown; this start keeps about {need:.0f} GiB in host RAM'
    if have >= need:
        return f'[paiton.ram] {have:.1f} GiB of host RAM free; this start keeps about {need:.0f} GiB in use' if low_ram else None
    tip = '' if low_ram else (f' --low-ram keeps the n-gram table in a file instead (about '
                              f'{RAM_GIB["low-ram"] + (VISION_RAM_GIB if vision else 0) + pool:.0f} GiB in RAM; decode about 6 % slower and '
                              'long prompts about 30 % slower while table rows come from disk).')
    return (f'[paiton.ram] WARNING: {have:.1f} GiB of host RAM free, this start needs about {need:.0f} GiB: '
            f'{need - have:.1f} GiB short, so it will likely stop while it loads.{tip}')


def request(port, key, body):
    req = urllib.request.Request(f'http://127.0.0.1:{port}/v1/chat/completions', json.dumps(body).encode(),
                                 {'Content-Type': 'application/json', **({'Authorization': f'Bearer {key}'} if key else {})})
    with urllib.request.urlopen(req, timeout=600) as r:
        r.read()


def test_image(pixels):
    """A PNG data URL of about `pixels` pixels (16:9, grey bars and a grid), made with the image's Pillow."""
    import base64
    import io
    from PIL import Image, ImageDraw
    w = int((pixels * 16 / 9) ** 0.5) // 32 * 32
    h = pixels // w // 32 * 32
    img = Image.new('RGB', (w, h), (250, 250, 250))
    draw = ImageDraw.Draw(img)
    for x in range(0, w, 64):
        draw.line([(x, 0), (x, h)], fill=(200, 200, 200))
    for i, y in enumerate(range(16, h, 48)):
        draw.rectangle([16, y, 16 + (i * 97) % (w - 32), y + 24], fill=(40 + i * 13 % 200, 90, 160))
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()


def wait_health(port, proc):
    """Until vLLM answers /health (or exits)."""
    while True:
        if proc.poll() is not None:
            raise SystemExit(proc.returncode)
        try:
            urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=2)
            return
        except OSError:
            time.sleep(2)


KV_POOL_ENV = ('PAITON_FN_KV_HOST_GIB', 'PAITON_FN_KV_EXTEND_GIB', 'PAITON_FN_KV_DISK_GIB', 'PAITON_FN_KV_DISK_DIR')


def pager_env(environ):
    """The caller variable that installs the KV pager (kv_pager.install: a host pool, auto, or an extend/disk pool),
    as 'NAME=value', or None."""
    for k in KV_POOL_ENV[:3]:
        v = (environ.get(k) or '0').strip().lower()
        try:
            on = v == 'auto' and k == KV_POOL_ENV[0] or float(v) > 0
        except ValueError:
            on = True  # the pager refuses the value at start; treat it as on here
        if on:
            return f'{k}={environ[k]}'
    return None


def serve_fit(a, command, env, floor, auto=True):
    """--kv-host auto without a length: start vLLM at a.max_model_len; when the pager refuses with the largest context
    that fits (it writes it to PAITON_KV_FIT_FILE just before), start again at that size on a 16,384 grid, at least
    the card default `floor` (no host pool needed); a pool the pager cannot place ('below') starts without it at
    `floor`. At most 3 starts. Any other exit, and a stop signal, end here with vLLM's exit code. Returns the running
    process once it answers /health."""
    fd, fit = tempfile.mkstemp(prefix='paiton-kv-fit-')
    os.close(fd)
    env = dict(env, PAITON_KV_FIT_FILE=fit)
    cur, stop = [None], []

    def forward(sig, _f):  # docker stop during a load or while serving: pass it on, the waits below collect vLLM
        stop.append(sig)
        if cur[0] is not None:
            cur[0].send_signal(sig)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, forward)
    try:
        for attempt in range(3):
            Path(fit).write_text('')
            cur[0] = proc = subprocess.Popen(command, env=env)
            if stop:
                proc.send_signal(stop[0])
            try:
                wait_health(a.port, proc)
                break
            except SystemExit:
                rc = proc.wait()
                said = Path(fit).read_text().strip()
                if stop or not said:
                    raise SystemExit(rc)
                gone = False
                if said == 'below':
                    n = floor
                    gone = any(k in env for k in KV_POOL_ENV)   # --extend-cache: its pools go too, the length may stay
                    ext = any(k in env for k in KV_POOL_ENV[1:])
                    env = {k: v for k, v in env.items() if k not in KV_POOL_ENV}
                    msg = (f'host pool could not be placed on this host; serving {n:,} tokens without it'
                           + ('; idle conversations stay on the card' if ext else ''))
                else:
                    n = max(floor, min(a.max_model_len - 16384, int(said) // 16384 * 16384))
                    msg = f'{a.max_model_len:,} tokens do not fit this host: starting again with {n:,}'
                    if n == floor and 'PAITON_FN_KV_HOST_GIB' in env:  # the card holds the default length: no pool
                        gone = True
                        env = {k: v for k, v in env.items() if k != 'PAITON_FN_KV_HOST_GIB'}
                        msg += ' on the card, without --kv-host'
                if attempt == 2 or n == a.max_model_len and not gone:
                    why = ('the host pool lands below the card memory' if said == 'below' else
                           f'the largest context that fits host RAM is {int(said):,} tokens' if said.isdigit() else said)
                    print(f'[paiton.kv-host] no context fits this host after {attempt + 1} starts ({why}); '
                          'start without --kv-host or add --low-ram', flush=True)
                    raise SystemExit(rc or 1)
                print(f'[paiton.kv-host] {msg}', flush=True)
                a.max_model_len = n
                command[command.index('--max-model-len') + 1] = str(n)
    finally:
        os.unlink(fit)
    if not auto:    # --extend-cache without --kv-host auto: the context is the user's or the default, nothing to report
        return proc
    if 'PAITON_FN_KV_HOST_GIB' in env:
        print(f'[paiton.kv-host] context {a.max_model_len:,} tokens (--max-model-len; the largest that fits this host, '
              f'at most {KV_HOST_MAX:,})', flush=True)
    else:
        print(f'[paiton.kv-host] context {a.max_model_len:,} tokens (--max-model-len), no host pool', flush=True)
    return proc


def warm_up(port, key, proc, vision_pixels=0, max_model_len=None):
    """Every request count from 1 to 8, greedy and sampled, plus one prompt longer than a prefill chunk, so the first
    real requests at any count do not wait for kernels that are prepared at their first use."""
    t0 = time.time()
    base = {'model': 'qwen4', 'max_tokens': 48, 'ignore_eos': True}
    modes = ({'temperature': 0}, {'temperature': 0.7, 'top_p': 0.95, 'top_k': 20})
    for n in range(1, 9):
        for mode in modes:
            bodies = [{**base, **mode, 'messages': [{'role': 'user', 'content': f'Count from {i} to {i + 40}.'}]}
                      for i in range(n)]
            with ThreadPoolExecutor(n) as pool:
                list(pool.map(lambda b: request(port, key, b), bodies))
    for mode in modes:
        request(port, key, {**base, **mode, 'max_tokens': 16,
                            'messages': [{'role': 'user', 'content': FILLER * 160 + 'Summarise this.'}]})
    if vision_pixels:  # first image request at the cap and a small one: the tower's GEMM shapes are prepared at first use
        cap = min(vision_pixels, max(0, max_model_len - 64) * 1024) if max_model_len else vision_pixels
        sizes = [px for px in (cap, 256 * 256) if 256 * 256 <= px <= cap]
        if not sizes:
            print(f'Paiton warm-up: skipped vision warm-up (--max-model-len {max_model_len:,} is too small)', flush=True)
        elif cap < vision_pixels:
            print(f'Paiton warm-up: sized vision warm-up image to {cap:,} pixels for --max-model-len {max_model_len:,}',
                  flush=True)
        for px in sizes:
            request(port, key, {**base, **modes[0], 'max_tokens': 8, 'messages': [{'role': 'user', 'content': [
                {'type': 'image_url', 'image_url': {'url': test_image(px)}}, {'type': 'text', 'text': 'Describe this.'}]}]})
    print(f'Paiton warm-up: {time.time() - t0:.0f} s', flush=True)


def main():
    profile = json.loads((HERE / 'engine-profile.json').read_text())
    locks = json.loads((HERE / 'checkpoint.lock.json').read_text())['models']
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--weights', choices=sorted(locks), default='3bit',
                    help='weight set (default 3bit; the -lowrefusal sets refuse fewer requests; 3bit-lowrefusal keeps '
                         'the chain draft)')
    ap.add_argument('--weights-dir', type=Path, help='a downloaded copy of the weight repository (skips the download)')
    ap.add_argument('--cache', type=Path, default=Path('/models/cache'),
                    help='downloads, checksum record and compile caches (default /models/cache; mount a host folder)')
    ap.add_argument('--offline', action='store_true', help='use only what is already in --cache')
    ap.add_argument('--download-only', action='store_true', help='fetch and check the weights, then exit')
    ap.add_argument('--kv', choices=sorted(profile['kv_modes']), default=profile['kv_default'],
                    help='KV page format: fp8 (default, about twice the context capacity) or bf16 (faster per step, '
                         'about half the capacity, so a lower default --max-model-len)')
    limits = {w: int(v['--max-model-len']) for w, v in profile['per_weights'].items()}
    kv_limits = profile.get('kv_default_max_model_len', {})
    ap.add_argument('--max-model-len', type=bounded('--max-model-len', 4096, max(*limits.values(), KV_HOST_MAX)),
                    help='context limit per request (default and maximum: ' +
                         ', '.join(f'{limits[w]:,} with {w}' for w in sorted(limits)) + '; default with --kv ' +
                         '; '.join(f'{k}: ' + ', '.join(f'{v[w]:,} with {w}' for w in sorted(v)) for k, v in kv_limits.items()) + ')')
    def parse_max_num_seqs(value):
        try:
            n = int(value)
        except ValueError:
            raise argparse.ArgumentTypeError('--max-num-seqs must be an integer')
        if n < 4:
            raise argparse.ArgumentTypeError(
                '--max-num-seqs must be 4 or more for this model (vLLM cannot compile it below 4); '
                'a single request still runs normally at 4')
        high = profile['max_num_seqs_validated']
        if n > high:
            raise argparse.ArgumentTypeError(f'--max-num-seqs must be between 4 and {high:,} (validated range)')
        return n
    seats = profile['max_num_seqs_validated']
    ap.add_argument('--max-num-seqs', type=parse_max_num_seqs,  # None: the default below (fewer with prefix caching / the pager)
                    help=f'requests served at once (4 to {seats}, default {seats}' + (
                        f'; at most {SEATS_PC} with --prefix-cache, --extend-cache or --kv-host)' if seats > SEATS_PC else ')'))
    ap.add_argument('--thinking', choices=('off', 'on'), default='off',
                    help='server default for requests that do not set enable_thinking (default off)')
    ap.add_argument('--host', default='0.0.0.0', help='address the API listens on inside the container')
    ap.add_argument('--port', type=bounded('--port', 1, 65535), default=8000, help='API port (default 8000)')
    ap.add_argument('--api-key', help='require this key on API requests')
    vis = json.loads((VISION / 'vision.json').read_text())
    ap.add_argument('--vision', action='store_true',
                    help='opt-in image input (OpenAI image_url content): the vision tower is loaded and its memory comes from '
                         'the KV pool; up to %d images per request, no video; context with --vision: ' % vis['max_images_per_request'] +
                         ', '.join(f"{v['--max-model-len']:,} with {w}" for w, v in sorted(vis['per_weights'].items())))
    ap.add_argument('--vision-max-pixels', type=bounded('--vision-max-pixels', 65536, vis['max_pixels']),
                    help=f"largest image after resizing, in pixels (default and maximum {vis['max_pixels']:,} = 3840x2160); "
                         'larger images are scaled down, a lower value saves time and memory per image')
    fast_default = profile.get('fast_prefill_default', [])  # weight sets that run --fast-prefill without the flag
    pf = ap.add_mutually_exclusive_group()
    pf.add_argument('--fast-prefill', action='store_true',
                    help='lossy, default with ' + (', '.join(fast_default) or 'no') + ' weights, opt-in with the others: 8-bit activations in the prompt matrix products and prompt chunks of 8,192 tokens (2,132 with --prefix-cache) '
                         '(about 17 %% faster prompt processing from 8K tokens; answers differ slightly from the '
                         'exact path; the KV cache is about 21 %% smaller with 3-bit weights and 29 %% with 4-bit)')
    pf.add_argument('--exact-prefill', action='store_true',
                    help='the exact prompt path (16-bit activations, chunks of 2,048 tokens) where --fast-prefill is the default')
    ap.add_argument('--prefix-cache', action='store_true',
                    help='opt-in: a prompt that starts like an earlier one reuses the cached part (exact, blocks of 2,048 '
                         'tokens); the KV cache is about 11 %% smaller and prompts are cut into chunks of 2,048 tokens, so '
                         'replies can differ from a server without the flag in the last bits')
    ap.add_argument('--no-warm-up', action='store_true',
                    help='report ready without the start-up requests (the first requests at each count are then slower)')
    ap.add_argument('--low-ram', action='store_true',
                    help='opt-in for hosts with less free RAM: the 19.7 GiB n-gram table stays in a file in --cache '
                         '(written once) and is read through the page cache instead of being pinned in RAM; decode is about '
                         '6 %% slower and long prompts about 30 %% slower while table rows come from disk')
    ap.add_argument('--kv-host', metavar='auto|fp8|GiB',
                    help='opt-in long context: --max-model-len up to %s, also its default with --kv-host; the prompt runs the exact path (not '
                         'with --fast-prefill or --extend-cache in this release). auto: the 10 attention layers keep their '
                         'KV cache on the card in 3 bits (3-bit K and V, 196 bytes per token and KV head '
                         'instead of 528), about twice the KV tokens of fp8, lossy, no host RAM. fp8: fp8 KV, and KV '
                         'blocks that do not fit on the card go to pinned host RAM, sized for one request of '
                         '--max-model-len (without --max-model-len the largest context this host holds). GiB: fp8 KV '
                         'with a host pool of that size (without --max-model-len the largest context it holds)' % f'{KV_HOST_MAX:,}')
    ap.add_argument('--extend-cache', nargs='?', const='auto', choices=('auto', 'ram', 'disk'),
                    help='opt-in session hibernation (sets --prefix-cache): conversations nobody is waiting on leave the '
                         'card and the next turn resumes them as a cache hit, exact. ram: to pinned host RAM, what the '
                         'host has free up to --host-cache-gib (nothing on a host with no RAM to spare); auto (the default '
                         'when no value is given): the same. The disk tier (disk, --disk-cache-dir) is not part of '
                         'this release')
    ap.add_argument('--host-cache-gib', type=bounded('--host-cache-gib', 1, 1024), default=16,
                    help='most host RAM --extend-cache may take for idle conversations, in GiB (default %(default)s)')
    ap.add_argument('--disk-cache-dir', type=Path,
                    help='--extend-cache: folder of the disk tier, on a mounted volume (with disk the default is kv-disk in '
                         '--cache; with auto there is no disk tier unless this is given). '
                         'It holds one file with K/V pages of idle conversations, removed when the server stops')
    ap.add_argument('--disk-cache-gib', type=bounded('--disk-cache-gib', 1, 4096),
                    help='--extend-cache: size of the disk tier in GiB (default: a quarter of the free space, at most 64)')
    ap.add_argument('--disk-cache-allow-hdd', action='store_true',
                    help='let --extend-cache put its disk tier on a spinning disk (slow resumes)')
    ap.add_argument('--gpu-memory-utilization', type=float, default=None,
                    help='ms1 fork: override vLLM --gpu-memory-utilization (0.50 to 0.98; default from engine-profile.json)')
    ap.add_argument('--prefix-cache-retention-interval', type=bounded('--prefix-cache-retention-interval', 2048, 65536),
                    default=None,
                    help='ms1 fork: override --prefix-cache-retention-interval when --prefix-cache is enabled (default 8192)')
    ap.add_argument('--dry-run', action='store_true', help='print the settings and the vLLM command, start nothing')
    ap.add_argument('--tp', type=int, choices=(1, 2), default=1,
                    help='2: one server on two R9700s (pass both cards to the container); 3bit and 4bit, with its own '
                         'lossy prompt path and no other mode flag')
    a = ap.parse_args()
    if not a.api_key:
        a.api_key = os.environ.get('PAITON_API_KEY') or None
    if a.gpu_memory_utilization is not None and not (0.50 <= a.gpu_memory_utilization <= 0.98):
        ap.error('--gpu-memory-utilization must be between 0.50 and 0.98')
    kv_host_arg = a.kv_host  # as given, for the settings line
    # --kv-host auto: the 3-bit KV cache on the card (no pager); --kv-host fp8 is the r2.4 --kv-host auto (fp8 + host pool)
    a.kv3 = a.kv_host == 'auto'
    a.kv_host = None if a.kv3 else 'auto' if a.kv_host == 'fp8' else a.kv_host
    tp2 = None
    if a.tp == 2:  # tensor parallel over two cards: its own libraries, plugin files and settings (engine-profile-tp2.json)
        if not (HERE / TP2_PROFILE).is_file():
            ap.error('--tp 2: this image has no two-card files')
        tp2 = json.loads((HERE / TP2_PROFILE).read_text())
        if a.fast_prefill:
            ap.error('--tp 2 reads prompts on its own fast path: remove --fast-prefill')
        for on, flag in ((a.exact_prefill, '--exact-prefill'), (a.prefix_cache, '--prefix-cache'),
                         (a.extend_cache, '--extend-cache'), (kv_host_arg is not None, '--kv-host'),
                         (a.vision, '--vision'), (a.low_ram, '--low-ram'), (a.kv != 'fp8', f'--kv {a.kv}'),
                         (a.weights not in tp2['per_weights'], f'--weights {a.weights}')):
            if on:  # none of these is measured on two cards
                ap.error(f'--tp 2 does not run with {flag} yet: start one server per card for it')
    if a.kv3:  # gated on the card's exact prompt path only
        for on, flag in ((a.fast_prefill, '--fast-prefill'), (a.extend_cache, '--extend-cache'),
                         (a.kv != 'fp8', f'--kv {a.kv}')):
            if on:
                ap.error(f'--kv-host auto does not run with {flag} yet (no packed path for it): remove one of the two')
        if a.prefix_cache:  # as r2.4: vLLM refuses the retention interval with the 3-bit pages' scheduler block
            ap.error('--kv-host and --prefix-cache cannot be combined yet: remove one of them')
        if pager_env(os.environ):
            ap.error(f'--kv-host auto does not run with the KV pager ({pager_env(os.environ)}): unset it, or use '
                     '--kv-host fp8')
    if a.extend_cache:  # a prefix-cache hit served from host RAM
        a.prefix_cache = True
        if a.kv != 'fp8' or a.weights.startswith('4bit'):  # gated with 3-bit weights and fp8 pages only
            ap.error('--extend-cache runs with the 3-bit weights and --kv fp8 (the default) only: remove '
                     '--extend-cache, or start with --weights 3bit and without --kv bf16')
        # r2.4 ships the RAM tier only: the disk tier stays in the code behind a gate knob.
        if (a.extend_cache == 'disk' or a.disk_cache_dir or a.disk_cache_gib) and not os.environ.get('PAITON_HIB_DISK'):
            sys.exit('--extend-cache: the disk tier is not part of this release; start with --extend-cache '
                     '(idle conversations go to host RAM, up to --host-cache-gib) and without --disk-cache-dir / '
                     '--disk-cache-gib')
        if a.kv_host is not None:  # kv_pager.py already accounts for VISION_RESERVE, so --vision + --extend-cache is allowed on ms1
            ap.error('--extend-cache does not run with --kv-host in this release: remove one of the two')
    # --prefix-cache keeps the exact path unless --fast-prefill is given (its 2,132-token chunks failed the answer gate);
    # the KV pager (--kv-host, or a caller variable that installs it) always runs it (G5: --fast-prefill replies changed
    # when blocks moved to host RAM); --extend-cache installs the same pager: the same rule
    fast_flag = a.fast_prefill  # given by the caller (not the weights' default): the way back is to remove it
    pager = '--kv-host' if a.kv_host is not None else '--extend-cache' if a.extend_cache else pager_env(os.environ)
    a.fast_prefill = a.fast_prefill or (a.weights in fast_default and not a.exact_prefill and not a.prefix_cache
                                        and not pager and not a.kv3 and a.tp == 1)
    if a.kv_host is not None:  # thin alias of PAITON_FN_KV_HOST_GIB
        if a.kv_host != 'auto':
            try:
                v = float(a.kv_host)
                assert math.isfinite(v) and v >= 1  # below 1 GiB the pager rounds the pool to nothing
            except (ValueError, AssertionError):
                ap.error('--kv-host takes auto or a size in GiB of at least 1')
        if a.prefix_cache:
            ap.error('--kv-host and --prefix-cache cannot be combined yet: remove one of them')
        if a.kv != 'fp8':  # the host pool pages fp8 token rows only
            ap.error('--kv-host runs with --kv fp8 only (the default): remove --kv bf16 or --kv-host')
    if fast_flag and pager:
        ap.error(f'{pager} and --fast-prefill cannot be combined in this release: remove one of them')
    # prefix caching and the KV pager were gated at 8 requests: the 2,132-token step budget holds the drafter rows of 8
    # decoders (more starve a long prompt's prefill), and the pager's card minimum grows with each request (1M at 8)
    seat_flag = '--extend-cache' if a.extend_cache else '--prefix-cache' if a.prefix_cache else pager
    if seat_flag and a.max_num_seqs is not None and a.max_num_seqs > SEATS_PC:
        ap.error(f'--max-num-seqs runs up to {SEATS_PC} with {seat_flag} in this release (validated range): '
                 f'lower --max-num-seqs to {SEATS_PC} or less, or remove {seat_flag}')
    if a.max_num_seqs is None:
        a.max_num_seqs = min(seats, SEATS_PC) if seat_flag else seats
    if a.vision_max_pixels and not a.vision:
        ap.error('--vision-max-pixels needs --vision: add --vision or remove --vision-max-pixels')
    if a.vision and a.kv != profile['kv_default']:  # 4-bit + 16-bit pages + tower is below 131,072 tokens: not measured
        ap.error(f"--vision runs with --kv {profile['kv_default']} only (the default): remove --kv {a.kv} or --vision")
    if a.vision:  # the vision tower's memory comes from the KV pool: a smaller context limit where it does not fit
        limits[a.weights] = min(limits[a.weights], vis['per_weights'][a.weights]['--max-model-len'])
        for v in kv_limits.values():
            if a.weights in v:
                v[a.weights] = min(v[a.weights], limits[a.weights])
    card_cap = kv_limits.get(a.kv, {}).get(a.weights, limits[a.weights])
    fit_floor = None  # --kv-host fp8 / GiB without a length: the largest context this host holds, at least the card default
    if a.max_model_len is None and (a.kv_host is not None or a.kv3):  # every --kv-host: 1,046,528 unless given
        fit_floor = card_cap if a.kv_host is not None else None  # the 3-bit cache holds it on the card: nothing to fit
        a.max_model_len = KV_HOST_MAX
    elif a.max_model_len is None:  # 16-bit KV pages hold about half: their own default; an explicit value always wins
        a.max_model_len = card_cap
    elif a.max_model_len > (cap := KV_HOST_MAX if a.kv_host is not None or a.kv3 else card_cap):
        ap.error(f'--max-model-len must be between 4,096 and {cap:,} with {a.weights} weights'
                 + (f' and --kv {a.kv}' if a.kv != profile['kv_default'] else '')
                 + ' (validated range'
                 + (f'; up to {KV_HOST_MAX:,} with --kv-host' if (hint := a.kv_host is None and a.kv == 'fp8') else '')
                 + '): lower --max-model-len' + (' or add --kv-host auto' if hint else ''))

    if not a.dry_run and not a.download_only:
        check_gpu()

    spec = locks[a.weights]
    a.cache.mkdir(parents=True, exist_ok=True)
    repo = a.weights_dir.resolve() if a.weights_dir else None
    if repo is None and not a.dry_run:
        repo = fetch(spec, a.cache, a.offline)
    if repo is not None and not a.dry_run:
        verify(repo, spec, a.cache / 'verified' / f"{spec['repository'].replace('/', '--')}.json")
        if a.download_only:
            print('Weights downloaded and checked.', flush=True)
            return
    view = build_view(repo, a.vision) if repo is not None and not a.dry_run else VIEW
    # --kv-host auto: at most the tokens past the validated card range go to host RAM (the card often holds more)
    pool = (0.0 if a.kv_host is None or fit_floor is not None and a.kv_host == 'auto' else float(a.kv_host) if a.kv_host != 'auto'
            else max(0, a.max_model_len - limits[a.weights]) * KV_HOST_TOKEN_BYTES / 2**30)
    have_ram = host_ram_gib()
    if line := ram_check(a.low_ram, a.vision, have_ram, pool):
        print(line, flush=True)
    elif fit_floor is not None and not a.low_ram and have_ram is not None:
        full_pool = max(0, KV_HOST_MAX - limits[a.weights]) * KV_HOST_TOKEN_BYTES / 2**30
        if have_ram < RAM_GIB['pinned'] + (VISION_RAM_GIB if a.vision else 0) + full_pool:
            print(f'[paiton.ram] {have_ram:.1f} GiB of host RAM free; --kv-host {kv_host_arg} will fit context to this host '
                  '(add --low-ram to free ~20 GiB for a larger host KV pool)', flush=True)
    ple_raw = a.cache / 'ple-raw'
    if a.low_ram and not a.dry_run:
        ensure_ple_raw(repo, ple_raw)

    args = list(profile['arguments'])
    pw = {k: v for k, v in profile['per_weights'][a.weights].items() if k != 'env'}
    if tp2:  # flags the two-card start replaces or adds, in the profile's own order
        pw = {**tp2['arguments'], **pw, **{k: v for k, v in tp2['per_weights'][a.weights].items() if k != 'env'}}
    for flag, value in (*pw.items(),  # draft count and context are tuned per weight set
                        ('--max-model-len', a.max_model_len), ('--max-num-seqs', a.max_num_seqs)):
        if flag in args:
            args[args.index(flag) + 1] = str(value)
        else:  # a flag only this weight set uses (4-bit --max-cudagraph-capture-size)
            args += [flag, str(value)]
    pixels = a.vision_max_pixels or vis['max_pixels']
    if a.vision:
        args = [x for x in args if x not in vis['engine_args_drop']] + vis['engine_args_add']
        args += ['--mm-processor-kwargs', json.dumps({'max_pixels': pixels})]
        for flag, value in vis['per_weights'][a.weights].items():
            if flag != '--max-model-len':
                args[args.index(flag) + 1] = str(value)
    if a.fast_prefill:  # 8,192-token prompt chunks; --prefix-cache below sets its own
        for flag, value in FAST_PREFILL['set'].items():
            args[args.index(flag) + 1] = value
    if a.prefix_cache:
        args = [x for x in args if x not in PREFIX_CACHE['drop']] + PREFIX_CACHE['add']
        for flag, value in PREFIX_CACHE['set'].items():
            args[args.index(flag) + 1] = value
        if a.prefix_cache_retention_interval is not None:
            args[args.index('--prefix-cache-retention-interval') + 1] = str(a.prefix_cache_retention_interval)
    if a.gpu_memory_utilization is not None:
        args[args.index('--gpu-memory-utilization') + 1] = f'{a.gpu_memory_utilization:.2f}'
    ret = os.environ.get('PAITON_HIB_RETENTION')  # gate knob: a sparser state retention under --extend-cache
    if a.extend_cache and ret:
        args[args.index('--prefix-cache-retention-interval') + 1] = str(int(ret))
    if a.thinking == 'off':
        args += ['--default-chat-template-kwargs', json.dumps({'enable_thinking': False})]
    if a.tp == 2:
        args[args.index('--tensor-parallel-size') + 1] = '2'
    args += ['--host', a.host, '--port', str(a.port)]
    if a.api_key:
        args += ['--api-key', a.api_key]
    env = dict(profile['environment'], **profile['kv_modes'][a.kv],
               **profile['per_weights'][a.weights].get('env', {}))
    if tp2:  # the two-card libraries, plugin tree and prompt path; the all-reduce over peer memory with receive slots
        # of one prefill step, so a step's rows go in one launch
        env.update(tp2['environment'], **tp2['per_weights'][a.weights].get('env', {}))
        env.update(PAITON_TP_NATIVE_AR='1', PAITON_TP_AR_MAX_ROWS=args[args.index('--max-num-batched-tokens') + 1])
        tp2_site = env.pop('PYTHONPATH')  # joined with the image's or the caller's own after the caller's variables
    if a.fast_prefill:
        env.update(FAST_PREFILL['environment'])
    if a.prefix_cache:
        env.update(PREFIX_CACHE['environment'])
    caller_env = {k: v for k, v in os.environ.items() if IMAGE_ENV_DEFAULTS.get(k) != v}
    if a.kv != 'fp8':  # fn_mixers runs the draft tree on fp8 token QSA pages only (qsa.hip refuses it: crash in the tree graph capture)
        if caller_env.get('PAITON_Q4_TREE', '0') not in ('', '0'):
            raise SystemExit(f'{TREE_NEEDS_FP8} (PAITON_Q4_TREE={caller_env["PAITON_Q4_TREE"]} with --kv {a.kv}: '
                             'drop PAITON_Q4_TREE or use --kv fp8)')
        if [k for k in ('PAITON_Q4_TREE', 'PAITON_Q4_TREE_MAX_CTX') if env.pop(k, None) is not None]:  # pop both
            print(f'{TREE_NEEDS_FP8} (--kv {a.kv}): the chain draft runs', flush=True)
    if a.prefix_cache or pager:  # R8 faulted on prefix-cache pages (4-bit; cause under study): exact e3 rows here
        pc_flag = '--extend-cache' if a.extend_cache else '--prefix-cache' if a.prefix_cache else pager
        # the KV pager (--kv-host or its variable) runs the same exact settings as prefix caching
        r8_msg, c16_msg = (t if a.prefix_cache else t.replace('prefix caching', 'the KV host pool')
                           for t in (R8_NOT_WITH_PC, COPY16_NOT_WITH_PC))
        if caller_env.get('PAITON_FN_QSA_ROWS_FAST', '0') not in ('', '0'):
            raise SystemExit(f'{r8_msg} (PAITON_FN_QSA_ROWS_FAST={caller_env["PAITON_FN_QSA_ROWS_FAST"]} with '
                             f'{pc_flag}: drop PAITON_FN_QSA_ROWS_FAST or {pc_flag})')
        if env.pop('PAITON_FN_QSA_ROWS_FAST', '0') != '0' and 'PAITON_FN_QSA_ROWS_FAST' not in caller_env:
            print(f'{r8_msg} ({pc_flag}): prompt attention runs the exact rows', flush=True)
        # the copy window was gated without prefix caching only (80-token blocks, 16-row steps): its rows go with it
        if caller_env.get('PAITON_Q4_COPY16', '0') not in ('', '0'):
            raise SystemExit(f'{c16_msg} (PAITON_Q4_COPY16={caller_env["PAITON_Q4_COPY16"]} with {pc_flag}: '
                             f'drop PAITON_Q4_COPY16 or {pc_flag})')
        if env.pop('PAITON_Q4_COPY16', '0') != '0':
            i = args.index('--speculative-config')
            sc = json.loads(args[i + 1])
            sc['num_speculative_tokens'] = max(n for *_, n in sc['num_speculative_tokens_per_batch_size'])
            args[i + 1] = json.dumps(sc)
            if args.count('--block-size') > (1 if a.prefix_cache else 0):  # the window's 80 first; --prefix-cache's 2,048 stays
                del args[args.index('--block-size'):args.index('--block-size') + 2]
            print(f"{c16_msg} ({pc_flag}): {sc['num_speculative_tokens']} drafts per step", flush=True)
    overrides = [f'{k}={v} (default {env[k]})' for k, v in sorted(caller_env.items()) if k in env and env[k] != v]
    if overrides:
        print('[paiton.env] caller override: ' + ', '.join(overrides), flush=True)
    env.update(caller_env)
    if tp2:  # the two-card plugin tree in front: the image sets PYTHONPATH itself, which would replace it
        env['PYTHONPATH'] = os.pathsep.join([tp2_site, *(d for d in env.get('PYTHONPATH', '').split(os.pathsep)
                                                         if d and d != tp2_site)])
    # Explicit CLI flags, runtime cache paths, and offline flags always win over inherited env.
    # a set that runs another set's command (low-refusal) shares its compile cache: the seed embeds its folder path
    env.update(runtime_cache(a.cache, profile.get('cache_as', {}).get(a.weights, a.weights),
                             f'{a.kv}-kv3' if a.kv3 else f'{a.kv}-tp2' if tp2 else a.kv, profile['kv_default'],
                             a.dry_run))
    if a.kv3:  # read by flashnext/qsa_native.py: QSA KV spec of 196-byte slots and paged fmt 4 in fn_mixers
        env.update(PAITON_FN_QSA_KV_OVERRIDE='kv3c')
    if a.vision:  # the plugin that keeps the vision tower native, and the pixel cap in every server process
        env.update(vis['environment'], PAITON_FN_VISION_MAX_PIXELS=str(pixels),
                   VLLM_PLUGINS=','.join([env['VLLM_PLUGINS'], *vis['plugins']]))
    if a.low_ram:
        env.update(PAITON_FN_PLE_HOST='filebacked', PAITON_FN_PLE_FILE_DIR=str(ple_raw))
    if a.kv_host is not None:
        env.update(PAITON_FN_KV_HOST_GIB=a.kv_host)
    disk = None
    if a.extend_cache and a.weights.startswith('4bit'):  # the host pool is 3-bit only so far: no stop
        print('Paiton Qwen4-35B-A3B: --extend-cache keeps the cache on the card with the 4-bit weights (the host pool '
              'runs with the 3-bit weights only)', flush=True)
    elif a.extend_cache:
        if a.extend_cache != 'disk':
            env.update(PAITON_FN_KV_EXTEND_GIB=str(a.host_cache_gib))
        # The file is opt-in: once the RAM tier is full every block that leaves the card is written.
        if a.extend_cache == 'disk' or a.extend_cache == 'auto' and a.disk_cache_dir:
            disk = disk_tier(a.extend_cache, a.disk_cache_dir or a.cache / 'kv-disk', a.disk_cache_gib,
                             a.disk_cache_allow_hdd)
        if disk:
            env.update(PAITON_FN_KV_DISK_GIB=str(disk[0]), PAITON_FN_KV_DISK_DIR=str(disk[1]))
    env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    command = ['vllm', 'serve', str(view), *args]
    settings = {'weights': a.weights, 'kv': a.kv, 'max_model_len': a.max_model_len,
                'max_num_seqs': a.max_num_seqs, 'thinking_default': a.thinking, 'drafter': 'Paiton-Q4-35B-Draft',
                **({'low_ram': True} if a.low_ram else {}),
                **({'tp': 2} if a.tp == 2 else {}),
                **({'kv_host': kv_host_arg} if kv_host_arg is not None else {}),
                **({'kv_cache': 'kv3'} if a.kv3 else {}),
                'vision': {'max_pixels': pixels, 'max_images_per_request': vis['max_images_per_request']} if a.vision else False,
                **({'fast_prefill': 'on (lossy)', 'hc_q8_up': int(env['PAITON_HC_Q8_UP'])} if a.fast_prefill else {}),
                **({'prefix_cache': 'on'} if a.prefix_cache else {}),
                **({'extend_cache': a.extend_cache} if a.extend_cache else {}),
                **({'host_cache_gib': a.host_cache_gib} if 'PAITON_FN_KV_EXTEND_GIB' in env else {}),
                **({'disk_cache_gib': disk[0], 'disk_cache_dir': str(disk[1])} if disk else {})}
    print('Paiton Qwen4-35B-A3B release settings: ' + json.dumps(settings), flush=True)
    chunk = int(args[args.index('--max-num-batched-tokens') + 1])  # --prefix-cache sets its own (2,132)
    if a.fast_prefill and a.prefix_cache:
        pf_line = (f'fast: 8-bit activations in the prompt matrix products, prompt chunks capped at {chunk:,} tokens '
                   'by --prefix-cache, lossy (not recommended with --prefix-cache; remove --fast-prefill for the exact path)')
    elif a.fast_prefill:
        pf_line = (f'fast: 8-bit activations in the prompt matrix products, prompt chunks of {chunk:,} tokens, lossy '
                   '(smaller KV cache); ' + ('remove --fast-prefill for' if fast_flag and a.weights not in fast_default
                                             else 'replace --fast-prefill with --exact-prefill for' if fast_flag
                                             else '--exact-prefill switches to') + ' the exact path')
    elif a.prefix_cache:
        pf_line = f'exact: prompt chunks of {chunk:,} tokens (exact default with --prefix-cache)'
    elif pager:
        pf_line = f'exact: prompt chunks of {chunk:,} tokens ({pager} runs the exact path in this release)'
    elif a.kv3:
        pf_line = f'exact: prompt chunks of {chunk:,} tokens (--kv-host auto runs the exact path)'
    elif tp2:
        pf_line = (f'two cards: 8-bit activations in the prompt matrix products and on the exchange between the cards, '
                   f'prompt chunks of {chunk:,} tokens, lossy')
    else:
        pf_line = f'exact: prompt chunks of {chunk:,} tokens; --fast-prefill switches to the faster, lossy path'
    print('Paiton Qwen4-35B-A3B: prefill ' + pf_line, flush=True)
    if a.prefix_cache:
        print('Paiton Qwen4-35B-A3B: --prefix-cache is on: exact cache hits in blocks of 2,048 tokens; the KV cache is '
              'about 11 % smaller, and a long prompt next to running requests gets its first token a little later '
              '(up to 1.32x of its time alone, 1.28x without the flag)', flush=True)
    if a.kv3:
        print('Paiton Qwen4-35B-A3B: --kv-host auto (lossy): 3-bit KV cache on the card, no host pool, '
              'PAITON_FN_QSA_KV_OVERRIDE=kv3c', flush=True)
    if a.dry_run:
        print(shlex.join(command))
        return
    READY.unlink(missing_ok=True)
    auto = fit_floor is not None
    if not auto and (any(k in env for k in KV_POOL_ENV[1:]) or a.kv_host is not None and a.max_model_len <= card_cap):
        fit_floor = a.max_model_len     # --extend-cache, or --kv-host with a length the card holds: a pool the pager
                                        # cannot place ('below') starts again without it at the same length
    if fit_floor is None:
        proc = subprocess.Popen(command, env=env)
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda s, _f: proc.send_signal(s))
        wait_health(a.port, proc)  # ready only once the server answers, with or without the warm-up
    else:
        proc = serve_fit(a, command, env, fit_floor, auto)
    if not a.no_warm_up:
        warm_up(a.port, a.api_key, proc, pixels if a.vision else 0, a.max_model_len)
    READY.write_text(str(a.port))
    print(f'Paiton Qwen4-35B-A3B: ready on port {a.port}', flush=True)
    return proc.wait()


if __name__ == '__main__':
    sys.exit(main())
