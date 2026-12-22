#!/usr/bin/env python3
"""
hybrid_llm - run huge MoE models (built for Amazon Ergo, 1.1T / 55B active) on one
consumer GPU by stacking every low-VRAM technique that works together today.

Engine: llama.cpp (needs a build with Ergo support, PR #33485, Dec 2 2026).
Standard library only, so it runs on a plain Windows Python install.

Technique stack (paper -> what this program does):
  KTransformers (SOSP'25)   Routed MoE experts are computed on the CPU from system RAM;
                            attention, shared experts and dense layers run on the GPU.
                            -> --cpu-moe plus planner-placed tensors on the GPU.
  ATSInfer (2026), rebuilt  Static placement at *tensor* granularity: every tensor in the
                            GGUF gets a score (bytes touched per token / bytes stored) and
                            VRAM is filled greedily by score. -> generated -ot rules.
                            The paper's dynamic half (load-aware transfers) maps onto
                            llama.cpp's MoE GPU cache below.
  PowerInfer (SOSP'24)      Keep the "hot" part on the GPU: leftover VRAM becomes an LRU
                            cache of the most-used experts. -> --moe-cache-mib
  LoomKV / KV compression   8-bit KV cache (Ergo already uses sliding-window attention on
                            3 of every 4 layers, which keeps KV small). -> -ctk/-ctv q8_0
  LLM-in-a-flash / PIPO     Weights that do not fit in RAM are memory-mapped and streamed
                            from the SSD on demand; RAM acts as the page cache.
                            -> --load-mode mmap, --no-warmup, model on your fastest disk.
  Quantization (QTIP etc.)  Uses the 4-bit MXFP4 experts Amazon released. No 2-bit Ergo
                            GGUF exists yet; pass --quant when one appears.

Commands:  doctor | install-llama | plan | download | link | bench-disk | serve | bench | chat
Run "hybrid <command> --help" for options.
"""
from __future__ import annotations

import argparse
import ctypes
import io
import json
import math
import os
import platform
import random
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

IS_WIN = os.name == "nt"
GiB = 1024 ** 3
MiB = 1024 ** 2

DEFAULT_REPO = "OpenUncensored/Ergo-Uncensored"
DEFAULT_QUANT = "MXFP4"
DEFAULT_DISKS = ["E:", "J:"] if IS_WIN else []
STATE_DIR = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".local" / "share")) / "hybrid-llm"
STATE_FILE = STATE_DIR / "plan.json"
LLAMA_DIR = STATE_DIR / "llama.cpp"
LOG_DIR = STATE_DIR / "logs"
UA = "hybrid-llm/1.0"

ROUTED_RE = re.compile(r"\.ffn_(up|down|gate|gate_up)_(ch|)exps")  # same regex llama.cpp uses for --cpu-moe


# --------------------------------------------------------------------------- utilities

def say(msg: str = "") -> None:
    print(msg, flush=True)


def die(msg: str, code: int = 1) -> None:
    print(f"\nERROR: {msg}", file=sys.stderr, flush=True)
    sys.exit(code)


def gb(n: float) -> str:
    return f"{n / GiB:,.1f} GB"


def load_state() -> dict:
    if STATE_FILE.exists():
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    return {}


def save_state(state: dict) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def http(url: str, headers: dict | None = None, timeout: int = 60):
    h = {"User-Agent": UA}
    token = os.environ.get("HF_TOKEN")
    if token and "huggingface.co" in url:
        h["Authorization"] = f"Bearer {token}"
    h.update(headers or {})
    return urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=timeout)


def http_json(url: str):
    with http(url) as r:
        return json.loads(r.read().decode("utf-8"))


def hf_error_hint(e: Exception) -> str:
    if isinstance(e, urllib.error.HTTPError) and e.code in (401, 403):
        return ("Hugging Face refused access. Open the model page, accept the Amazon Ergo license, "
                "create a read token at huggingface.co/settings/tokens and run:  set HF_TOKEN=hf_xxx")
    return str(e)


# --------------------------------------------------------------------------- GGUF header parsing

class NeedMore(Exception):
    pass


class Reader:
    def __init__(self, buf: bytes):
        self.b, self.p = buf, 0

    def take(self, n: int) -> bytes:
        if self.p + n > len(self.b):
            raise NeedMore()
        out = self.b[self.p:self.p + n]
        self.p += n
        return out

    def u32(self): return struct.unpack("<I", self.take(4))[0]
    def u64(self): return struct.unpack("<Q", self.take(8))[0]
    def s(self): return self.take(self.u64()).decode("utf-8", "replace")


_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def _value(r: Reader, t: int, keep: bool):
    if t in _SCALAR:
        fmt = _SCALAR[t]
        return struct.unpack(fmt, r.take(struct.calcsize(fmt)))[0]
    if t == 8:
        return r.s()
    if t == 9:
        it, n = r.u32(), r.u64()
        if it in _SCALAR and not keep:          # skip big numeric arrays fast
            r.take(struct.calcsize(_SCALAR[it]) * n)
            return None
        if it == 8 and not keep:                # skip tokenizer string arrays
            for _ in range(n):
                r.take(r.u64())
            return None
        return [_value(r, it, True) for _ in range(n)]
    raise ValueError(f"unknown GGUF value type {t}")


def parse_gguf_header(buf: bytes, file_size: int) -> dict:
    """Parse metadata + tensor table. Raises NeedMore if buf is too short."""
    r = Reader(buf)
    if r.take(4) != b"GGUF":
        raise ValueError("not a GGUF file")
    version = r.u32()
    if version < 2:
        raise ValueError(f"GGUF v{version} is too old")
    n_tensors, n_kv = r.u64(), r.u64()
    meta = {}
    for _ in range(n_kv):
        key = r.s()
        t = r.u32()
        keep = not key.startswith("tokenizer.")
        meta[key] = _value(r, t, keep)
    tensors = []
    for _ in range(n_tensors):
        name = r.s()
        nd = r.u32()
        dims = [r.u64() for _ in range(nd)]
        ttype = r.u32()
        off = r.u64()
        tensors.append({"name": name, "dims": dims, "type": ttype, "offset": off})
    align = int(meta.get("general.alignment", 32) or 32)
    data_start = (r.p + align - 1) // align * align
    data_size = max(0, file_size - data_start)
    order = sorted(range(len(tensors)), key=lambda i: tensors[i]["offset"])
    for k, i in enumerate(order):
        nxt = tensors[order[k + 1]]["offset"] if k + 1 < len(order) else data_size
        tensors[i]["bytes"] = max(0, nxt - tensors[i]["offset"])
    return {"meta": meta, "tensors": tensors, "data_start": data_start}


def read_remote_header(url: str, file_size: int) -> dict:
    size = 8 * MiB
    while True:
        end = min(size, file_size) - 1
        with http(url, {"Range": f"bytes=0-{end}"}, timeout=120) as resp:
            buf = resp.read()
        try:
            return parse_gguf_header(buf, file_size)
        except NeedMore:
            if size >= file_size or size >= 1024 * MiB:
                raise ValueError("GGUF header larger than 1 GB - giving up")
            size *= 4


def read_local_header(path: Path) -> dict:
    file_size = path.stat().st_size
    size = 8 * MiB
    with open(path, "rb") as f:
        while True:
            f.seek(0)
            buf = f.read(min(size, file_size))
            try:
                return parse_gguf_header(buf, file_size)
            except NeedMore:
                if size >= file_size:
                    raise ValueError(f"{path} looks truncated")
                size *= 4


# --------------------------------------------------------------------------- hardware detection

def detect_gpu() -> dict | None:
    exe = shutil.which("nvidia-smi")
    if not exe and IS_WIN:
        cand = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe"
        exe = str(cand) if cand.exists() else None
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "--query-gpu=name,memory.total,memory.used,driver_version",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
        name, total, used, drv = [x.strip() for x in out.strip().splitlines()[0].split(",")]
        return {"name": name, "total": int(total) * MiB, "used": int(used) * MiB, "driver": drv}
    except Exception:
        return None


def detect_ram() -> int:
    if IS_WIN:
        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MS()
        m.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return int(m.ullTotalPhys)
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) * 1024
    return 0


def detect_physical_cores() -> int:
    logical = os.cpu_count() or 4
    try:
        if IS_WIN:
            out = subprocess.run(["powershell", "-NoProfile", "-Command",
                                  "(Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfCores -Sum).Sum"],
                                 capture_output=True, text=True, timeout=30).stdout.strip()
            return int(out)
        out = subprocess.run(["lscpu", "-p=CORE,SOCKET"], capture_output=True, text=True, timeout=10).stdout
        return len({l for l in out.splitlines() if l and not l.startswith("#")}) or logical
    except Exception:
        return max(1, logical // 2)


def detect_cpu_name() -> str:
    if IS_WIN:
        try:
            return subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                                  capture_output=True, text=True, timeout=30).stdout.strip()
        except Exception:
            pass
    return platform.processor() or "unknown"


def disk_root(d: str) -> str:
    d = d.strip()
    if IS_WIN and re.fullmatch(r"[A-Za-z]:?", d):
        return d[0].upper() + ":\\"
    return d


def disk_free(d: str) -> int | None:
    try:
        return shutil.disk_usage(disk_root(d)).free
    except Exception:
        return None


def disk_write_speed(d: str, size: int = 2 * GiB) -> float | None:
    """Sequential write with fsync, bytes/s. Cheap proxy for 'is this an NVMe SSD'."""
    path = Path(disk_root(d)) / f".hybrid_speedtest_{os.getpid()}.bin"
    chunk = os.urandom(16 * MiB)
    try:
        t0 = time.perf_counter()
        with open(path, "wb", buffering=0) as f:
            written = 0
            while written < size:
                f.write(chunk)
                written += len(chunk)
            os.fsync(f.fileno())
        return size / (time.perf_counter() - t0)
    except Exception:
        return None
    finally:
        try:
            path.unlink()
        except Exception:
            pass


# --------------------------------------------------------------------------- llama.cpp install / discovery

def find_llama_server() -> Path | None:
    names = ["llama-server.exe", "llama.exe"] if IS_WIN else ["llama-server", "llama"]
    if LLAMA_DIR.exists():
        for n in names:
            hits = sorted(LLAMA_DIR.rglob(n))
            if hits:
                return hits[0]
    for n in names:
        p = shutil.which(n)
        if p:
            return Path(p)
    return None


def server_cmd(exe: Path) -> list[str]:
    # the unified "llama" binary uses a "serve" subcommand; llama-server does not
    return [str(exe), "serve"] if exe.stem.lower() == "llama" else [str(exe)]


def llama_help(exe: Path) -> str:
    try:
        r = subprocess.run(server_cmd(exe) + ["--help"], capture_output=True, text=True, timeout=60,
                           encoding="utf-8", errors="replace")
        return r.stdout + r.stderr
    except Exception:
        return ""


def cmd_install_llama(args) -> None:
    say("Looking up the latest llama.cpp release on GitHub...")
    try:
        rel = http_json("https://api.github.com/repos/ggml-org/llama.cpp/releases/latest")
    except Exception as e:
        die(f"could not reach GitHub: {e}")
    tag, published = rel.get("tag_name"), rel.get("published_at", "")
    say(f"  latest: {tag} ({published[:10]})")
    if published[:10] < "2026-12-02":
        say("  WARNING: this release predates Ergo support (Dec 2, 2026). It will not load Ergo.")
    assets = rel.get("assets", [])
    if IS_WIN:
        def pick(pred):
            c = [a for a in assets if pred(a["name"].lower())]
            c.sort(key=lambda a: a["name"], reverse=True)   # newest CUDA version first
            return c[0] if c else None
        main = pick(lambda n: n.startswith("llama-") and "win" in n and "cuda" in n and "x64" in n and n.endswith(".zip"))
        rt = pick(lambda n: n.startswith("cudart") and "win" in n and "x64" in n and n.endswith(".zip"))
        if main is None:
            die("no Windows CUDA build found in the release; install manually: winget install llama.cpp")
        wanted = [main] + ([rt] if rt else [])
    else:
        main = next((a for a in assets if "ubuntu" in a["name"].lower() and "x64" in a["name"].lower()
                     and a["name"].endswith(".zip")), None)
        if main is None:
            die("no Linux build in this release; build from source with -DGGML_CUDA=ON")
        wanted = [main]
    dest = LLAMA_DIR / tag
    dest.mkdir(parents=True, exist_ok=True)
    for a in wanted:
        say(f"  downloading {a['name']} ({a['size'] / MiB:,.0f} MB)")
        with http(a["browser_download_url"], timeout=600) as r:
            data = r.read()
        zipfile.ZipFile(io.BytesIO(data)).extractall(dest)
    exe = find_llama_server()
    if not exe:
        die("downloaded, but no llama-server binary was found")
    help_text = llama_help(exe)
    say(f"  installed: {exe}")
    for flag in ("--moe-cache-mib", "--cpu-moe", "--override-tensor", "--load-mode"):
        say(f"  {flag:18s} {'yes' if flag in help_text else 'MISSING'}")


# --------------------------------------------------------------------------- Hugging Face file discovery

def hf_gguf_files(repo: str, quant: str) -> list[dict]:
    try:
        items = http_json(f"https://huggingface.co/api/models/{repo}/tree/main?recursive=true")
    except Exception as e:
        die(hf_error_hint(e))
    files = []
    for it in items:
        p = it.get("path", "")
        if it.get("type") == "file" and p.lower().endswith(".gguf") and quant.lower() in p.lower():
            size = (it.get("lfs") or {}).get("size") or it.get("size") or 0
            files.append({"path": p, "size": int(size)})
    files.sort(key=lambda f: f["path"])
    # drop mmproj / draft files that may share the quant tag
    files = [f for f in files if "mmproj" not in f["path"].lower()]
    if not files:
        die(f"no .gguf files matching '{quant}' in {repo}")
    return files


def hf_url(repo: str, path: str) -> str:
    return f"https://huggingface.co/{repo}/resolve/main/{urllib.request.quote(path)}"


# --------------------------------------------------------------------------- the planner (ATSInfer-style)

def classify(name: str, meta: dict, arch: str) -> tuple[str, float]:
    """Return (kind, access probability per decoded token)."""
    if ROUTED_RE.search(name):
        n_exp = meta.get(f"{arch}.expert_count") or 256
        n_used = meta.get(f"{arch}.expert_used_count") or 8
        return "routed", float(n_used) / float(n_exp)
    if name.startswith("token_embd"):
        return "embedding", 0.0           # a lookup: one row per token, llama.cpp keeps it on CPU anyway
    if "_shexp" in name:
        return "shared_expert", 1.0
    if ".ffn_" in name and "gate_inp" not in name and "exp_probs" not in name:
        return "dense_ffn", 1.0
    if name.startswith("output"):
        return "output", 1.0
    return "attention/norm", 1.0


def kv_bytes(meta: dict, arch: str, ctx: int, kv_type_bytes: float) -> int:
    n_layer = int(meta.get(f"{arch}.block_count") or 0)
    n_kv = meta.get(f"{arch}.attention.head_count_kv")
    if isinstance(n_kv, list):
        n_kv = max(n_kv) if n_kv else None
    hk = meta.get(f"{arch}.attention.key_length")
    hv = meta.get(f"{arch}.attention.value_length") or hk
    if not (n_layer and n_kv and hk):
        return 3 * GiB                    # unknown layout: reserve generously
    swa = meta.get(f"{arch}.attention.sliding_window")
    pattern = meta.get(f"{arch}.attention.sliding_window_pattern")
    if isinstance(pattern, list):
        n_swa_layers = sum(1 for x in pattern if x)
    elif swa:
        p = int(pattern or 4)
        n_swa_layers = n_layer - n_layer // p
    else:
        n_swa_layers = 0
    per_tok = int(n_kv) * (int(hk) + int(hv)) * kv_type_bytes
    full = (n_layer - n_swa_layers) * ctx * per_tok
    local = n_swa_layers * min(ctx, int(swa or ctx)) * per_tok
    return int((full + local) * 1.1)


def compress_rules(names: list[str]) -> list[str]:
    """Turn a list of tensor names into a few anchored regexes (grouped by layer)."""
    by_suffix = defaultdict(list)
    singles = []
    for n in names:
        m = re.match(r"blk\.(\d+)\.(.+)$", n)
        if m:
            by_suffix[m.group(2)].append(int(m.group(1)))
        else:
            singles.append(n)
    rules = [f"^{re.escape(n)}$" for n in singles]
    for suffix, layers in sorted(by_suffix.items()):
        layers = sorted(set(layers))
        rules.append(rf"^blk\.(?:{'|'.join(map(str, layers))})\.{re.escape(suffix)}$")
    return rules


def make_plan(tensors: list[dict], meta: dict, hw: dict, ctx: int, reserve: int,
              moe_cache_ok: bool, disk_bw: float) -> dict:
    arch = meta.get("general.architecture", "unknown")
    for t in tensors:
        t["kind"], t["prob"] = classify(t["name"], meta, arch)

    gpu = hw.get("gpu") or {}
    free_vram = max(0, gpu.get("total", 0) - gpu.get("used", 0))
    kv = kv_bytes(meta, arch, ctx, 1.0625)        # q8_0 = 8.5 bits
    budget = free_vram - kv - reserve
    plan_gpu, plan_cpu = [], []
    used = 0
    # Greedy by "bytes read per token per byte stored", ties broken by layer order.
    # Routed experts are never pinned whole: one layer of Ergo experts is ~10 GB but only
    # 8/256 of it is touched per token, so leftover VRAM is worth more as an expert cache.
    def layer_of(t):
        m = re.match(r"blk\.(\d+)\.", t["name"])
        return int(m.group(1)) if m else -1
    candidates = sorted((t for t in tensors if t["kind"] not in ("routed", "embedding")),
                        key=lambda t: (-t["prob"], layer_of(t)))
    for t in candidates:
        if used + t["bytes"] <= budget:
            plan_gpu.append(t)
            used += t["bytes"]
        else:
            plan_cpu.append(t)
    routed = [t for t in tensors if t["kind"] == "routed"]
    embed = [t for t in tensors if t["kind"] == "embedding"]
    leftover = max(0, budget - used)
    moe_cache_mib = int(leftover * 0.9 / MiB) if (moe_cache_ok and routed) else 0
    if not moe_cache_ok and routed and leftover > 0:
        # fallback: pin whole routed tensors (early layers first) if the cache flag is missing
        for t in sorted(routed, key=layer_of):
            if t["bytes"] <= leftover:
                plan_gpu.append(t)
                leftover -= t["bytes"]

    total = sum(t["bytes"] for t in tensors)
    routed_total = sum(t["bytes"] for t in routed)
    routed_cpu = sum(t["bytes"] for t in routed if t not in plan_gpu)
    hot_cpu = sum(t["bytes"] for t in plan_cpu)              # used every token, lives in RAM
    ram = hw.get("ram", 0)
    page_cache = max(0, ram - 8 * GiB - hot_cpu)             # leave 8 GB for Windows + apps

    # ---- rough speed model (labelled as such everywhere it is shown)
    prob = (routed[0]["prob"] if routed else 0.0)
    routed_per_tok = routed_cpu * prob
    gpu_hit = min(0.6, (moe_cache_mib * MiB) / routed_cpu * 4) if routed_cpu else 0.0  # hot experts repeat
    ram_hit = min(0.9, page_cache / routed_cpu * 2) if routed_cpu else 1.0
    from_ssd = routed_per_tok * (1 - gpu_hit) * (1 - ram_hit)
    from_ram = routed_per_tok * (1 - gpu_hit) * ram_hit + hot_cpu
    ram_bw = 60e9
    t_tok = from_ssd / max(disk_bw, 1e8) + from_ram / ram_bw + 0.02
    est = {"tok_s": 1 / t_tok, "ssd_gb_per_token": from_ssd / GiB, "ram_gb_per_token": from_ram / GiB}

    cpu_rules = compress_rules([t["name"] for t in plan_cpu])
    return {
        "arch": arch,
        "n_layer": meta.get(f"{arch}.block_count"),
        "experts": f"{meta.get(f'{arch}.expert_used_count')}/{meta.get(f'{arch}.expert_count')}",
        "total_bytes": total, "routed_bytes": routed_total,
        "gpu_bytes": sum(t["bytes"] for t in plan_gpu), "cpu_hot_bytes": hot_cpu,
        "embed_bytes": sum(t["bytes"] for t in embed),
        "kv_bytes": kv, "free_vram": free_vram, "reserve": reserve,
        "moe_cache_mib": moe_cache_mib, "cpu_rules": cpu_rules,
        "gpu_routed_rules": compress_rules([t["name"] for t in routed if t in plan_gpu]),
        "page_cache_bytes": page_cache, "estimate": est,
    }


def print_plan(p: dict) -> None:
    say(f"\n  model arch         {p['arch']}  ({p['n_layer']} layers, {p['experts']} experts active)")
    say(f"  total weights      {gb(p['total_bytes'])}   (routed experts {gb(p['routed_bytes'])})")
    say(f"  GPU (pinned)       {gb(p['gpu_bytes'])}  of {gb(p['free_vram'])} free VRAM")
    say(f"  GPU KV cache       {gb(p['kv_bytes'])}  (q8_0)")
    say(f"  GPU expert cache   {p['moe_cache_mib']:,} MiB  (hot experts, LRU)")
    say(f"  RAM, every token   {gb(p['cpu_hot_bytes'])}  (tensors that did not fit on the GPU)")
    say(f"  RAM page cache     {gb(p['page_cache_bytes'])}  (keeps recently used experts off the SSD)")
    e = p["estimate"]
    say(f"  ROUGH estimate     ~{e['tok_s']:.2f} tokens/s  "
        f"(~{e['ssd_gb_per_token']:.1f} GB/token from SSD, ~{e['ram_gb_per_token']:.1f} GB/token from RAM)")
    say("                     real speed depends on expert reuse; measure with: hybrid bench")


# --------------------------------------------------------------------------- disk selection

def choose_layout(files: list[dict], disks: list[str], subdir: str, test_speed: bool) -> dict:
    need = sum(f["size"] for f in files)
    info = []
    for d in disks:
        free = disk_free(d)
        if free is None:
            say(f"  {d} not found, skipping")
            continue
        speed = disk_write_speed(d) if test_speed else None
        info.append({"disk": d, "free": free, "speed": speed})
        s = f"{speed / 1e9:.2f} GB/s write" if speed else "speed not tested"
        say(f"  {d}  free {gb(free)}  {s}")
    if not info:
        die("none of the target disks exist")
    margin = 5 * GiB
    fits = [i for i in info if i["free"] - margin >= need]
    rank = lambda i: (i["speed"] or 0, i["free"])
    placement = {}
    if fits:
        best = max(fits, key=rank)
        for f in files:
            placement[f["path"]] = best["disk"]
        primary = best["disk"]
        say(f"  -> all {len(files)} file(s) on {primary} ({gb(need)})")
    else:
        if sum(i["free"] - margin for i in info) < need:
            die(f"needs {gb(need)}, but {', '.join(i['disk'] for i in info)} only have "
                f"{gb(sum(i['free'] for i in info))} free together")
        order = sorted(info, key=rank, reverse=True)
        left = {i["disk"]: i["free"] - margin for i in order}
        for f in files:                                 # first shard on the fastest disk
            d = next((x["disk"] for x in order if left[x["disk"]] >= f["size"]), None)
            if d is None:
                die("files do not pack onto the disks (one shard is larger than any disk's free space)")
            placement[f["path"]] = d
            left[d] -= f["size"]
        primary = placement[files[0]["path"]]
        say(f"  -> split across disks; shards on other disks get linked into {primary}")
    slow = [i for i in info if i["speed"] and i["speed"] < 0.4e9 and i["disk"] in placement.values()]
    for i in slow:
        say(f"  WARNING: {i['disk']} writes at {i['speed'] / 1e9:.2f} GB/s - probably a hard drive or "
            f"SATA SSD. Streaming experts from it will be very slow.")
    return {
        "primary_dir": str(Path(disk_root(primary)) / subdir),
        "files": [{"path": f["path"], "size": f["size"],
                   "dir": str(Path(disk_root(placement[f["path"]])) / subdir)} for f in files],
    }


def lmstudio_model_dirs() -> list[Path]:
    """LM Studio's download folder(s): its settings file, then the default location."""
    out = []
    home = Path.home() / ".lmstudio"
    for cfg in (home / "settings.json", Path(os.environ.get("APPDATA", "")) / "LM Studio" / "settings.json"):
        try:
            data = json.loads(cfg.read_text(encoding="utf-8"))
            for k, v in data.items():
                if "folder" in k.lower() and isinstance(v, str) and Path(v).exists():
                    out.append(Path(v))
        except Exception:
            pass
    out.append(home / "models")
    return [p for p in dict.fromkeys(out) if p.exists()]


def find_local_copy(files: list[dict], where: str) -> Path | None:
    first = Path(files[0]["path"]).name
    roots = lmstudio_model_dirs() if where == "lmstudio" else [Path(where)]
    for root in roots:
        direct = root / first
        if direct.exists():
            return root
        for hit in root.rglob(first):
            return hit.parent
    return None


# --------------------------------------------------------------------------- commands

def cmd_doctor(args) -> None:
    gpu = detect_gpu()
    say(f"OS            {platform.platform()}")
    say(f"Python        {sys.version.split()[0]}")
    say(f"CPU           {detect_cpu_name()}  ({detect_physical_cores()} physical cores)")
    say(f"RAM           {gb(detect_ram())}")
    if gpu:
        say(f"GPU           {gpu['name']}  {gb(gpu['total'])} total, {gb(gpu['used'])} in use, driver {gpu['driver']}")
    else:
        say("GPU           NVIDIA GPU not found (nvidia-smi missing)")
    for d in (args.disks or DEFAULT_DISKS):
        f = disk_free(d)
        say(f"Disk {d:8s} {gb(f) + ' free' if f is not None else 'not found'}")
    exe = find_llama_server()
    if exe:
        h = llama_help(exe)
        say(f"llama.cpp     {exe}")
        say(f"  MoE GPU cache (--moe-cache-mib): {'yes' if '--moe-cache-mib' in h else 'no - run: hybrid install-llama'}")
    else:
        say("llama.cpp     not installed - run: hybrid install-llama")


def cmd_plan(args) -> None:
    say(f"Reading the file list for {args.repo} ({args.quant})...")
    files = hf_gguf_files(args.repo, args.quant)
    need = sum(f["size"] for f in files)
    say(f"  {len(files)} file(s), {gb(need)}")

    say("Reading tensor tables straight from the GGUF headers (no full download needed)...")
    tensors, meta = [], {}
    for i, f in enumerate(files):
        try:
            h = read_remote_header(hf_url(args.repo, f["path"]), f["size"])
        except Exception as e:
            die(hf_error_hint(e))
        if i == 0:
            meta = h["meta"]
        tensors += h["tensors"]
    say(f"  {len(tensors)} tensors, architecture '{meta.get('general.architecture')}'")

    if args.local_dir:
        local = find_local_copy(files, args.local_dir)
        if local is None:
            die(f"could not find {Path(files[0]['path']).name} under {args.local_dir}")
        say(f"Using the existing copy in {local} (e.g. LM Studio's download) - nothing to download.")
        layout = {"primary_dir": str(local),
                  "files": [{"path": f["path"], "size": f["size"], "dir": str(local)} for f in files]}
    else:
        say("Checking the target disks...")
        layout = choose_layout(files, args.disks or DEFAULT_DISKS, args.subdir, not args.no_disk_test)

    hw = {"gpu": detect_gpu(), "ram": detect_ram(), "cores": detect_physical_cores()}
    if not hw["gpu"]:
        die("no NVIDIA GPU detected (nvidia-smi not found)")
    exe = find_llama_server()
    moe_cache_ok = bool(exe) and "--moe-cache-mib" in llama_help(exe)
    if not exe:
        say("  (llama.cpp not installed yet; assuming a current build with --moe-cache-mib)")
        moe_cache_ok = True
    disk_bw = args.disk_read_gbps * 1e9
    p = make_plan(tensors, meta, hw, args.ctx, int(args.reserve_gb * GiB), moe_cache_ok, disk_bw)
    print_plan(p)

    state = {"repo": args.repo, "quant": args.quant, "ctx": args.ctx, "reserve_gb": args.reserve_gb,
             "layout": layout, "plan": p, "hw": {"gpu": hw["gpu"], "ram": hw["ram"], "cores": hw["cores"]},
             "tensors": [{k: t[k] for k in ("name", "bytes")} for t in tensors], "meta_keys": {
                 k: v for k, v in meta.items() if isinstance(v, (int, float, str)) and not k.startswith("tokenizer.")}}
    save_state(state)
    say(f"\nPlan saved to {STATE_FILE}\nNext: hybrid download")


def download_one(url: str, dest: Path, size: int) -> None:
    part = dest.with_suffix(dest.suffix + ".part")
    have = part.stat().st_size if part.exists() else 0
    if dest.exists() and dest.stat().st_size == size:
        say(f"  {dest.name}: already complete")
        return
    if have > size:
        part.unlink()
        have = 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    tries = 0
    while have < size:
        try:
            with http(url, {"Range": f"bytes={have}-"}, timeout=120) as r, open(part, "ab") as out:
                t0, last, start = time.time(), 0.0, have
                while True:
                    chunk = r.read(8 * MiB)
                    if not chunk:
                        break
                    out.write(chunk)
                    have += len(chunk)
                    now = time.time()
                    if now - last > 2:
                        rate = (have - start) / max(now - t0, 1e-6)
                        eta = (size - have) / max(rate, 1)
                        print(f"\r  {dest.name}: {have / size * 100:5.1f}%  {rate / MiB:6.1f} MB/s  "
                              f"ETA {eta / 3600:4.1f} h   ", end="", flush=True)
                        last = now
            tries = 0
        except Exception as e:
            tries += 1
            if tries > 20:
                die(f"download keeps failing: {hf_error_hint(e)}")
            say(f"\n  connection dropped ({e}); resuming in {min(60, 5 * tries)} s...")
            time.sleep(min(60, 5 * tries))
            have = part.stat().st_size if part.exists() else 0
    print()
    os.replace(part, dest)


def link_shards(state: dict) -> list[str]:
    """Shards stored on another disk get a symlink in the primary folder. Returns failures."""
    primary = Path(state["layout"]["primary_dir"])
    primary.mkdir(parents=True, exist_ok=True)
    failed = []
    for f in state["layout"]["files"]:
        real = Path(f["dir"]) / Path(f["path"]).name
        link = primary / Path(f["path"]).name
        if Path(f["dir"]) == primary or link.exists():
            continue
        try:
            os.symlink(real, link)
        except OSError:
            failed.append(f"{link} -> {real}")
    return failed


def cmd_download(args) -> None:
    st = load_state()
    if not st:
        die("no plan yet - run: hybrid plan")
    files = st["layout"]["files"]
    say(f"Downloading {len(files)} file(s), {gb(sum(f['size'] for f in files))} total. "
        f"Safe to stop and re-run; it resumes.")
    for f in files:
        dest = Path(f["dir"]) / Path(f["path"]).name
        download_one(hf_url(st["repo"], f["path"]), dest, f["size"])
    failed = link_shards(st)
    if failed:
        say("\nShards are split across disks, and Windows refused to create the links.\n"
            "Turn on Settings > System > For developers > Developer Mode (or run this window as\n"
            "administrator) and then run:  hybrid link")
    else:
        say("\nDone. Next: hybrid serve")


def cmd_link(args) -> None:
    st = load_state()
    failed = link_shards(st)
    if failed:
        die("could not create links (needs Developer Mode or an administrator window):\n  " + "\n  ".join(failed))
    say("Links in place.")


def first_shard(st: dict) -> Path:
    return Path(st["layout"]["primary_dir"]) / Path(st["layout"]["files"][0]["path"]).name


def cmd_bench_disk(args) -> None:
    st = load_state()
    paths = [Path(f["dir"]) / Path(f["path"]).name for f in st["layout"]["files"]]
    paths = [p for p in paths if p.exists()]
    if not paths:
        die("model files not downloaded yet")
    chunk, n = 32 * MiB, args.samples
    total, t0 = 0, time.perf_counter()
    for _ in range(n):
        p = random.choice(paths)
        size = p.stat().st_size
        off = random.randrange(0, max(1, size - chunk))
        with open(p, "rb", buffering=0) as f:
            f.seek(off)
            total += len(f.read(chunk))
    bw = total / (time.perf_counter() - t0)
    say(f"Random 32 MB reads across the model files: {bw / 1e9:.2f} GB/s "
        f"(an expert-sized read pattern; repeat runs may be inflated by the page cache)")
    st.setdefault("measured", {})["disk_read"] = bw
    save_state(st)


def build_command(st: dict, exe: Path, port: int, overrides: dict) -> list[str]:
    p = st["plan"]
    cores = st["hw"].get("cores") or max(1, (os.cpu_count() or 8) // 2)
    cmd = server_cmd(exe) + [
        "-m", str(first_shard(st)),
        "--host", "127.0.0.1", "--port", str(port),
        "-c", str(overrides.get("ctx", st["ctx"])),
        "-ngl", "999",                      # everything on GPU by default ...
        "--cpu-moe",                        # ... except routed experts (KTransformers split)
        "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",   # compressed KV cache
        "-t", str(cores), "-tb", str(cores),
        "--load-mode", "mmap",              # stream from SSD, RAM is the page cache
        "--no-warmup",                      # warmup would touch all 600+ GB
        "--parallel", "1", "--jinja",
    ]
    rules = list(p["cpu_rules"])            # ATSInfer-style placement: tensors that did not fit
    if rules:
        cmd += ["-ot", ",".join(f"{r}=CPU" for r in rules)]
    cache = overrides.get("moe_cache_mib", p["moe_cache_mib"])
    if cache > 0 and not overrides.get("no_moe_cache"):
        cmd += ["--moe-cache-mib", str(cache)]
    if overrides.get("draft"):
        cmd += ["-md", overrides["draft"], "--draft-max", "4", "--draft-min", "1"]
    return cmd


def health(port: int) -> int | None:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code
    except Exception:
        return None


def cmd_serve(args) -> None:
    st = load_state()
    if not st:
        die("no plan yet - run: hybrid plan")
    shard = first_shard(st)
    if not shard.exists():
        die(f"{shard} not found - run: hybrid download")
    for f in st["layout"]["files"]:
        p = Path(st["layout"]["primary_dir"]) / Path(f["path"]).name
        have = p.stat().st_size if p.exists() else 0
        if have != f["size"]:
            die(f"{p.name} is {gb(have)} of {gb(f['size'])} - still downloading? Try again when it finishes.")
    exe = find_llama_server()
    if not exe:
        die("llama.cpp not installed - run: hybrid install-llama")
    help_text = llama_help(exe)
    overrides = {"ctx": args.ctx or st["ctx"], "draft": args.draft, "no_moe_cache": args.no_moe_cache}
    if "--moe-cache-mib" not in help_text:
        say("This llama.cpp build has no --moe-cache-mib; running without the GPU expert cache.")
        overrides["no_moe_cache"] = True
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    reserve = st["reserve_gb"] * GiB

    for attempt in range(1, 7):
        cmd = build_command(st, exe, args.port, overrides)
        log = LOG_DIR / f"server-{time.strftime('%Y%m%d-%H%M%S')}.log"
        say(f"\n[attempt {attempt}] starting llama.cpp (log: {log})")
        say("  " + " ".join(f'"{c}"' if " " in c else c for c in cmd))
        tail: list[str] = []
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                encoding="utf-8", errors="replace")

        def pump():
            with open(log, "w", encoding="utf-8") as lf:
                for line in proc.stdout:
                    lf.write(line)
                    lf.flush()
                    tail.append(line)
                    del tail[:-200]
                    if args.verbose:
                        print("  | " + line, end="")
        th = threading.Thread(target=pump, daemon=True)
        th.start()
        t0 = time.time()
        while proc.poll() is None and health(args.port) != 200:
            if time.time() - t0 > args.load_timeout:
                proc.terminate()
                die(f"server did not become ready in {args.load_timeout} s; see {log}")
            time.sleep(3)
        if proc.poll() is None:
            say(f"\nReady: OpenAI-compatible API at http://127.0.0.1:{args.port}/v1  "
                f"(web UI at http://127.0.0.1:{args.port})")
            say("First answers are slow while the RAM page cache and GPU expert cache warm up.")
            say("Press Ctrl+C to stop.")
            try:
                proc.wait()
            except KeyboardInterrupt:
                proc.terminate()
            return
        th.join(timeout=5)
        text = "".join(tail).lower()
        # ---- automatic fallbacks
        if "unknown model architecture" in text:
            die("this llama.cpp build cannot load the model architecture - run: hybrid install-llama")
        m = re.search(r"(?:invalid|unknown) argument:?\s*(--?[\w-]+)", text)
        if m:
            bad = m.group(1)
            say(f"  llama.cpp rejected {bad}; retrying without it")
            if bad == "--moe-cache-mib":
                overrides["no_moe_cache"] = True
                continue
            die(f"unsupported flag {bad}; update llama.cpp (hybrid install-llama). Log: {log}")
        if any(s in text for s in ("out of memory", "cudamalloc failed", "failed to allocate",
                                   "unable to allocate", "cuda error")):
            reserve += 1.5 * GiB
            say(f"  GPU ran out of memory; replanning with {reserve / GiB:.1f} GB extra headroom")
            hw = dict(st["hw"])
            hw["gpu"] = detect_gpu() or hw["gpu"]
            tensors = [dict(t) for t in st["tensors"]]
            meta = st["meta_keys"]
            st["plan"] = make_plan(tensors, meta, hw, overrides["ctx"], int(reserve),
                                   not overrides.get("no_moe_cache"), 3e9)
            continue
        say("".join(tail[-40:]))
        die(f"llama.cpp exited (code {proc.returncode}). Full log: {log}")
    die("gave up after 6 attempts")


def chat_request(port: int, messages: list, max_tokens: int, stream_cb=None) -> dict:
    body = json.dumps({"messages": messages, "max_tokens": max_tokens, "stream": True,
                       "stream_options": {"include_usage": True}}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0, first, text, usage = time.time(), None, [], {}
    with urllib.request.urlopen(req, timeout=24 * 3600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            usage = obj.get("usage") or usage
            for ch in obj.get("choices", []):
                piece = (ch.get("delta") or {}).get("content") or ""
                if piece:
                    first = first or time.time()
                    text.append(piece)
                    if stream_cb:
                        stream_cb(piece)
    end = time.time()
    return {"text": "".join(text), "ttft": (first or end) - t0, "total": end - t0,
            "tokens": usage.get("completion_tokens") or len(text)}


def cmd_bench(args) -> None:
    if health(args.port) != 200:
        die(f"no server on port {args.port} - start one with: hybrid serve")
    say(f"Generating {args.tokens} tokens...")
    r = chat_request(args.port, [{"role": "user", "content": "Write a Python function that merges two "
                                  "sorted lists, then explain its complexity."}], args.tokens,
                     lambda s: print(s, end="", flush=True))
    gen_time = max(1e-6, r["total"] - r["ttft"])
    say(f"\n\ntime to first token {r['ttft']:.1f} s   decode {r['tokens'] / gen_time:.2f} tokens/s")


def cmd_chat(args) -> None:
    if health(args.port) != 200:
        die(f"no server on port {args.port} - start one with: hybrid serve")
    msgs = []
    say("Chat with the model (empty line to quit).")
    while True:
        try:
            q = input("\nyou> ").strip()
        except EOFError:
            break
        if not q:
            break
        msgs.append({"role": "user", "content": q})
        print("model> ", end="", flush=True)
        r = chat_request(args.port, msgs, args.max_tokens, lambda s: print(s, end="", flush=True))
        msgs.append({"role": "assistant", "content": r["text"]})
        print(f"\n  [{r['tokens']} tokens, {r['tokens'] / max(1e-6, r['total'] - r['ttft']):.2f} tok/s]")


def main() -> None:
    ap = argparse.ArgumentParser(prog="hybrid", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("doctor", help="show GPU, RAM, CPU, disks and llama.cpp status")
    s.add_argument("--disks", nargs="+")
    s.set_defaults(fn=cmd_doctor)

    s = sub.add_parser("install-llama", help="download the latest llama.cpp CUDA build")
    s.set_defaults(fn=cmd_install_llama)

    s = sub.add_parser("plan", help="read the model's tensor table and plan GPU/RAM/SSD placement")
    s.add_argument("--repo", default=DEFAULT_REPO)
    s.add_argument("--quant", default=DEFAULT_QUANT, help="substring of the GGUF file names, e.g. MXFP4, Q2_K")
    s.add_argument("--disks", nargs="+", help=f"candidate disks (default: {' '.join(DEFAULT_DISKS)})")
    s.add_argument("--subdir", default="models\\Ergo" if IS_WIN else "models/Ergo")
    s.add_argument("--ctx", type=int, default=16384, help="context length (default 16384)")
    s.add_argument("--reserve-gb", type=float, default=1.5, help="VRAM kept free for compute buffers")
    s.add_argument("--disk-read-gbps", type=float, default=3.0, help="for the speed estimate only")
    s.add_argument("--no-disk-test", action="store_true", help="skip the 2 GB write test per disk")
    s.add_argument("--local-dir", help="use files already on disk: a folder, or 'lmstudio' to search "
                                       "LM Studio's download folder")
    s.set_defaults(fn=cmd_plan)

    s = sub.add_parser("download", help="download the model to the planned disk(s); resumable")
    s.set_defaults(fn=cmd_download)

    s = sub.add_parser("link", help="re-create links for shards split across disks")
    s.set_defaults(fn=cmd_link)

    s = sub.add_parser("bench-disk", help="measure random read speed over the model files")
    s.add_argument("--samples", type=int, default=64)
    s.set_defaults(fn=cmd_bench_disk)

    s = sub.add_parser("serve", help="start llama.cpp with the full technique stack (auto-retries)")
    s.add_argument("--port", type=int, default=8080)
    s.add_argument("--ctx", type=int)
    s.add_argument("--draft", help="path to a draft GGUF for speculative decoding (e.g. Ergo-dspark)")
    s.add_argument("--no-moe-cache", action="store_true")
    s.add_argument("--load-timeout", type=int, default=3600)
    s.add_argument("--verbose", action="store_true", help="echo llama.cpp output")
    s.set_defaults(fn=cmd_serve)

    s = sub.add_parser("bench", help="measure time-to-first-token and decode speed")
    s.add_argument("--port", type=int, default=8080)
    s.add_argument("--tokens", type=int, default=64)
    s.set_defaults(fn=cmd_bench)

    s = sub.add_parser("chat", help="simple terminal chat against the running server")
    s.add_argument("--port", type=int, default=8080)
    s.add_argument("--max-tokens", type=int, default=1024)
    s.set_defaults(fn=cmd_chat)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
