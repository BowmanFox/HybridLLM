#!/usr/bin/env python3
"""
hybrid_llm v2.1 - run huge MoE models (built for Amazon Ergo, 1.1T / 55B active) on one
consumer GPU by stacking every low-VRAM technique that works with stock llama.cpp.

Engine: llama.cpp (needs a build with Ergo support, PR #33485, Dec 2 2026).
Standard library only, so it runs on a plain Windows Python install.

Ergo, measured from the real GGUF headers: 64 layers (1 dense + 63 MoE), 256 experts x 34 MiB
per layer, 8 active -> ~17 GiB of expert weights per token; ~39 GiB of BF16 attention and
shared-expert weights touched on every token. Decode is bound by SSD reads, so every method
below either reads fewer bytes per token or turns SSD reads into RAM/VRAM reads.

Technique stack (paper -> what this program does)               [E] = experimental
  KTransformers (SOSP'25), Fiddler (2402.07033)
        routed experts computed on the CPU from RAM; attention + shared experts on the GPU
  ATSInfer (2026)                    tensor-level VRAM placement by bytes-per-token  (plan)
  QuantMoE-Bench (2406.08155)        8-bit attention/shared/dense weights, experts untouched
                                     -> halves the every-token bytes            (requant)
  LLM in a flash (2312.11514)        mmap streaming, no repack copies, many parallel reads;
                                     bench-disk measures the fault-sized read pattern
  MoE-Infinity (2401.14361), FlashMoE (2601.17063), 2511.05814, 2609.29032
        frequency (LFU) hot-expert set measured with llama-imatrix, locked in RAM with
        VirtualLock/mlock so LRU churn can't evict it                  (profile + pin)
  PowerInfer / Eliseev&Mazur (2312.17238)   GPU expert cache (--moe-cache-mib), with the
        cache-vs-CPU split for misses tuned empirically (2609.29032: small LRU can thrash)
  TurboQuant (2504.19874), PolarQuant (2502.02617), QJL (2406.03482)
        random-rotation KV quantization: llama.cpp rotates quantized K/V with a Hadamard
        transform, so --kv turbo (4-bit) is the rotation + scalar-quantizer stage of
        TurboQuant/PolarQuant. Native TurboQuant/PolarQuant cache types are used
        automatically if your llama.cpp build lists one (--kv native).
  AdapMoE (2408.10284), 2610.28369, 2609.04575 [E]
        fewer active experts (--experts 6 or 4); optional weight-scale fix   (serve)
  REAP (2510.13999) [E]              one-shot expert pruning by mean activation strength,
                                     never by frequency alone                    (prune)
  LLMA / prompt lookup (2304.04487), MoESD (2505.19645) [E]
        n-gram or draft-model speculative decoding, short drafts only    (serve --spec)
  Prompt Cache (2311.04934)          --cache-reuse + host prompt cache: chat turns don't
                                     re-read 500 GB of experts for the shared prefix
  MoE-Lightning (2411.11217)         large prefill micro-batches: one pass over the experts
                                     serves 2048-4096 prompt tokens instead of 512
  Autotuning                         tune: measures thread layout, miss policy, speculation

Models that only ship safetensors (finetunes such as OpenUncensored/Ergo-Uncensored) are downloaded from
Hugging Face and converted to GGUF here with llama.cpp's own converter: plan -> download -> convert.

Commands: doctor | install-llama | plan | download | convert | compare | link | bench-disk | requant |
          profile | prune | serve | bench | tune | quality | chat
Run "hybrid <command> --help" for options.
"""
from __future__ import annotations

import argparse
import array
import concurrent.futures as cf
import ctypes
import errno
import functools
import io
import json
import math
import mmap
import os
import platform
import random
import re
import shutil
import signal
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

IS_WIN = os.name == "nt"
GiB = 1024 ** 3
MiB = 1024 ** 2

DEFAULT_REPO = "OpenUncensored/Ergo-Uncensored"
DEFAULT_QUANT = "MXFP4"
DEFAULT_DISKS = ["J:", "E:"] if IS_WIN else []          # searched first; edit for your PC
# State lives next to this script, not in %LOCALAPPDATA%: packaged (MSIX) apps such as the Claude desktop app
# get their AppData writes silently redirected to a private folder other terminals can't see.
STATE_DIR = Path(os.environ.get("HYBRID_HOME") or Path(__file__).resolve().parent / "state")
STATE_FILE = STATE_DIR / "plan.json"
SOURCES_FILE = STATE_DIR / "sources.json"               # per safetensors repo: its last plan (survives a swapped plan.json)
LLAMA_DIR = STATE_DIR / "llama.cpp"
LOG_DIR = STATE_DIR / "logs"
CONVERT_DIR = STATE_DIR / "convert"                     # llama.cpp's converter + its Python environment
UA = "hybrid-llm/2.1"
# Files of a safetensors repo the GGUF converter has no use for.
# Python files are never fetched: llama.cpp's converter can run code that sits next to a model (trust_remote_code).
SRC_SKIP_RE = re.compile(r"(^|/)\.gitattributes$|\.(pdf|png|jpe?g|gif|pt|bin|onnx|msgpack|h5|py[cdw]?)$", re.I)
PLAIN_NAME_RE = re.compile(r"\w[\w.+=@, ()\[\]-]*")     # repo file names: no folders, drive letters or leading '-'
DEVICE_NAME_RE = re.compile(r"(con|prn|aux|nul|com\d|lpt\d)(\.|$)", re.I)
CONVERT_RECORD = "hybrid-convert.json"                  # the note 'hybrid convert' leaves next to the GGUF it built
CONVERT_DONE = "DONE.json"                              # in the staging folder: converted and checked, not moved yet

ROUTED_RE = re.compile(r"\.ffn_(up|down|gate|gate_up)_(ch|)exps")  # same regex llama.cpp uses for --cpu-moe
EXPERT_SLICED_RE = re.compile(r"_exps\.|ffn_gate_inp\.|exp_probs_b\.|ffn_post_exp_norm\.")
LAYER_RE = re.compile(r"blk\.(\d+)\.")

# ggml type id -> (name, elements per block, bytes per block)
GGML_TYPES = {
    0: ("f32", 1, 4), 1: ("f16", 1, 2), 2: ("q4_0", 32, 18), 3: ("q4_1", 32, 20), 6: ("q5_0", 32, 22),
    7: ("q5_1", 32, 24), 8: ("q8_0", 32, 34), 9: ("q8_1", 32, 36), 10: ("q2_k", 256, 84),
    11: ("q3_k", 256, 110), 12: ("q4_k", 256, 144), 13: ("q5_k", 256, 176), 14: ("q6_k", 256, 210),
    15: ("q8_k", 256, 292), 16: ("iq2_xxs", 256, 66), 17: ("iq2_xs", 256, 74), 18: ("iq3_xxs", 256, 98),
    19: ("iq1_s", 256, 50), 20: ("iq4_nl", 32, 18), 21: ("iq3_s", 256, 110), 22: ("iq2_s", 256, 82),
    23: ("iq4_xs", 256, 136), 24: ("i8", 1, 1), 25: ("i16", 1, 2), 26: ("i32", 1, 4), 27: ("i64", 1, 8),
    28: ("f64", 1, 8), 29: ("iq1_m", 256, 56), 30: ("bf16", 1, 2), 34: ("tq1_0", 256, 54),
    35: ("tq2_0", 256, 66), 39: ("mxfp4", 32, 17),
}

# KV cache presets: name -> (K type, V type). "turbo" = rotation + 4-bit scalar quantizer.
KV_PRESETS = {"f16": ("f16", "f16"), "q8": ("q8_0", "q8_0"), "turbo5": ("q5_0", "q5_0"),
              "turbo": ("q4_0", "q4_0")}
KV_BYTES = {"f32": 4, "f16": 2, "bf16": 2, "f8_e4m3": 1, "q8_0": 34 / 32, "q5_1": 24 / 32, "q5_0": 22 / 32,
            "q4_1": 20 / 32, "q4_0": 18 / 32, "iq4_nl": 18 / 32}
NATIVE_KV_RE = re.compile(r"\b(turbo[234]|tbq[34]_0|tq3_0|q4_t|polar\w*)\b", re.I)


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
    tmp = STATE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1), encoding="utf-8")
    os.replace(tmp, STATE_FILE)
    remember_source(state)


def load_sources() -> dict:
    """repo (lower case) -> the last saved plan of that safetensors repo; see remember_source."""
    try:
        d = json.loads(SOURCES_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {k: v for k, v in d.items() if isinstance(v, dict) and v.get("dir") and v.get("out_dir")
            and str(v.get("repo", "")).lower() == k} if isinstance(d, dict) else {}


def remember_source(state: dict) -> None:
    """Keep the 'source' of a safetensors plan (folders, commit, file hashes, converted GGUF) and the requantized /
    pruned copy it runs from in sources.json. plan.json forgets all of that as soon as another model is planned
    or an older plan.json is copied over it; the files on disk are still there."""
    src = state.get("source")
    if not isinstance(src, dict) or not src.get("repo") or not src.get("dir") or not src.get("out_dir"):
        return
    entry = dict(src)
    lay = state.get("layout")
    if lay and not same_path(lay["primary_dir"], src["out_dir"]):
        entry["copy"] = lay
    known = load_sources()
    key = str(src["repo"]).lower()
    if known.get(key) == entry:
        return
    known[key] = entry
    try:
        tmp = SOURCES_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(known, indent=1), encoding="utf-8")
        os.replace(tmp, SOURCES_FILE)
    except OSError:
        pass


def saved_source(prev: dict, repo: str) -> dict:
    """The last plan of this safetensors repo: from plan.json when it is the planned model, else from sources.json."""
    src = prev.get("source") or {}
    if str(src.get("repo", "")).lower() == repo.lower():
        return src
    return load_sources().get(repo.lower()) or {}


def need_state(fields=("plan", "tensors", "shards")) -> dict:
    st = load_state()
    if not st:
        die("no plan yet - run: hybrid plan")
    if any(f not in st for f in fields):
        if st.get("source"):                 # safetensors repo: there is no GGUF until 'convert' has run
            if converted_files(st["source"]):
                die(f"the GGUF in {st['source']['out_dir']} is built, but its GPU/RAM/SSD plan was not finished.\n"
                    "Run: hybrid convert   (it only plans now; nothing is converted again)")
            die(f"{st['source']['repo']} ships safetensors, and the GGUF has not been built yet.\n"
                "Run: hybrid download   then: hybrid convert")
        die("the saved plan is from hybrid_llm v1 - run: hybrid plan  (again, it's quick)")
    return st


class _KeepTokenHome(urllib.request.HTTPRedirectHandler):
    """Hugging Face answers weight downloads with a redirect to a CDN host, and urllib copies every header
    onto the redirected request. The access token is for huggingface.co only, so drop it when the host changes
    (the CDN link is signed and needs none)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlsplit(newurl).hostname != urllib.parse.urlsplit(req.full_url).hostname:
            for store in (new.headers, new.unredirected_hdrs):
                for key in [k for k in store if k.lower() == "authorization"]:
                    del store[key]
        return new


_OPENER = urllib.request.build_opener(_KeepTokenHome())


def http(url: str, headers: dict | None = None, timeout: int = 60):
    h = {"User-Agent": UA}
    token = os.environ.get("HF_TOKEN")
    host = urllib.parse.urlsplit(url).hostname or ""
    if token and (host == "huggingface.co" or host.endswith(".huggingface.co")):
        h["Authorization"] = f"Bearer {token}"
    h.update(headers or {})
    return _OPENER.open(urllib.request.Request(url, headers=h), timeout=timeout)


def http_json(url: str):
    with http(url) as r:
        return json.loads(r.read().decode("utf-8"))


def hf_error_hint(e: Exception) -> str:
    if isinstance(e, urllib.error.HTTPError) and e.code in (401, 403):
        return ("Hugging Face refused access. Open the model page, accept the Amazon Ergo license, "
                "create a read token at huggingface.co/settings/tokens and run:  set HF_TOKEN=hf_xxx")
    return str(e)


def layer_of(name: str) -> int:
    m = LAYER_RE.match(name)
    return int(m.group(1)) if m else -1


# --------------------------------------------------------------------------- GGUF reading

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
    def s(self): return bytes(self.take(self.u64())).decode("utf-8", "replace")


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


def tensor_nbytes(dims: list[int], ttype: int) -> int | None:
    info = GGML_TYPES.get(ttype)
    if not info:
        return None
    n = 1
    for d in dims:
        n *= d
    return n // info[1] * info[2]


def parse_gguf_header(buf, file_size: int) -> dict:
    """Parse metadata + tensor table. Raises NeedMore if buf is too short."""
    r = Reader(memoryview(buf))
    if bytes(r.take(4)) != b"GGUF":
        raise ValueError("not a GGUF file")
    version = r.u32()
    if version < 2:
        raise ValueError(f"GGUF v{version} is too old")
    n_tensors, n_kv = r.u64(), r.u64()
    meta, kv = {}, []
    for _ in range(n_kv):
        start = r.p
        key = r.s()
        t = r.u32()
        meta[key] = _value(r, t, not key.startswith("tokenizer."))
        kv.append((key, t, start, r.p))
    kv_end = r.p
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
        t = tensors[i]
        t["bytes"] = max(0, nxt - t["offset"])                  # padded span
        t["nbytes"] = tensor_nbytes(t["dims"], t["type"]) or t["bytes"]
    return {"meta": meta, "tensors": tensors, "data_start": data_start, "version": version,
            "align": align, "kv": kv, "kv_end": kv_end, "header_end": r.p}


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


def read_local_header(path: Path, file_size: int | None = None, raw: bool = False) -> dict:
    have = path.stat().st_size
    file_size = file_size or have
    size = 8 * MiB
    with open(path, "rb") as f:
        while True:
            f.seek(0)
            buf = f.read(min(size, have))
            try:
                h = parse_gguf_header(buf, file_size)
                if raw:
                    h["raw"] = bytes(buf[:h["header_end"]])
                return h
            except NeedMore:
                if size >= have:
                    raise ValueError(f"{path} looks truncated")
                size *= 4


def read_f32_tensor(path: Path, h: dict, t: dict) -> array.array:
    a = array.array("f")
    with open(path, "rb") as f:
        f.seek(h["data_start"] + t["offset"])
        a.frombytes(f.read(t["nbytes"]))
    if sys.byteorder != "little":
        a.byteswap()
    return a


# --------------------------------------------------------------------------- GGUF writing (prune)

def gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def prune_shard(src: Path, dst: Path, keep: dict[int, list[int]], n_expert: int, arch: str,
                progress=None) -> None:
    """Copy one GGUF shard, keeping only the listed experts per layer (REAP-style pruning).
    Each expert is a contiguous slice along the outermost dimension, so this is pure byte copying."""
    h = read_local_header(src, raw=True)
    raw = h["raw"]
    n_keep = len(next(iter(keep.values())))
    out = bytearray(b"GGUF")
    out += struct.pack("<I", h["version"]) + struct.pack("<QQ", len(h["tensors"]), len(h["kv"]))
    for key, t, start, end in h["kv"]:
        if key == f"{arch}.expert_count" and t in _SCALAR:
            out += gguf_str(key) + struct.pack("<I", t) + struct.pack(_SCALAR[t], n_keep)
        else:
            out += raw[start:end]
    align = h["align"]
    plan, off = [], 0
    for t in h["tensors"]:
        lay = layer_of(t["name"])
        sliced = (lay in keep and t["dims"] and t["dims"][-1] == n_expert
                  and EXPERT_SLICED_RE.search(t["name"]) is not None)
        dims = list(t["dims"])
        nbytes = t["nbytes"]
        if sliced:
            if nbytes % n_expert:
                raise ValueError(f"{t['name']}: size not divisible by expert count")
            dims[-1] = n_keep
            nbytes = nbytes // n_expert * n_keep
        off = (off + align - 1) // align * align
        out += gguf_str(t["name"]) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        out += struct.pack("<IQ", t["type"], off)
        plan.append((t, sliced, off, nbytes))
        off += nbytes
    pad = (-len(out)) % align
    out += b"\0" * pad
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    chunk = 64 * MiB
    with open(src, "rb") as fi, open(tmp, "wb") as fo:
        fo.write(out)
        base = len(out)
        for t, sliced, noff, nbytes in plan:
            fo.write(b"\0" * (base + noff - fo.tell()))
            src_off = h["data_start"] + t["offset"]
            if sliced:
                per = t["nbytes"] // n_expert
                ranges = [(src_off + e * per, per) for e in keep[layer_of(t["name"])]]
            else:
                ranges = [(src_off, t["nbytes"])]
            for a, n in ranges:
                fi.seek(a)
                while n > 0:
                    b = fi.read(min(chunk, n))
                    if not b:
                        raise IOError(f"{src} ended early")
                    fo.write(b)
                    n -= len(b)
                    if progress:
                        progress(len(b))
    os.replace(tmp, dst)


# --------------------------------------------------------------------------- hardware detection

def detect_gpu() -> dict | None:
    exe = nvidia_smi()
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "--query-gpu=name,memory.total,memory.used,driver_version",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
        name, total, used, drv = [x.strip() for x in out.strip().splitlines()[0].split(",")]
        gpu = {"name": name, "total": int(total) * MiB, "used": int(used) * MiB, "driver": drv, "source": "nvidia-smi"}
    except Exception:
        return None
    # On Windows nvidia-smi counts desktop apps' shared allocations as "used"; CUDA's own free
    # number (what llama.cpp can actually allocate) is often several GB higher.
    exe = find_llama_server()
    if exe:
        try:
            r = subprocess.run(server_cmd(exe) + ["--list-devices"], capture_output=True, text=True, timeout=60,
                               encoding="utf-8", errors="replace")
            m = re.search(r"CUDA0:.*?\((\d+) MiB, (\d+) MiB free\)", r.stdout + r.stderr)
            if m:
                gpu["used"] = max(0, gpu["total"] - int(m.group(2)) * MiB)
                gpu["source"] = "cuda"
        except Exception:
            pass
    return gpu


def nvidia_smi() -> str | None:
    exe = shutil.which("nvidia-smi")
    if not exe and IS_WIN:
        cand = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe"
        exe = str(cand) if cand.exists() else None
    return exe


def gpu_apps() -> list[str]:
    exe = nvidia_smi()
    if not exe:
        return []
    try:
        out = subprocess.run([exe, "--query-compute-apps=process_name,used_memory", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20).stdout
    except Exception:
        return []
    names = []
    for line in out.splitlines():
        name = Path(line.rsplit(",", 1)[0].strip()).stem
        if name and name not in names:
            names.append(name)
    return names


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


@functools.lru_cache(maxsize=1)
def cpu_topology() -> dict:
    """Physical cores grouped by efficiency class (Intel P-cores vs E-cores), without PowerShell."""
    cores: list[tuple[int, list[int]]] = []
    try:
        if IS_WIN:
            k32 = ctypes.windll.kernel32
            size = ctypes.c_ulong(0)
            k32.GetLogicalProcessorInformationEx(0, None, ctypes.byref(size))   # 0 = RelationProcessorCore
            buf = ctypes.create_string_buffer(size.value)
            if not k32.GetLogicalProcessorInformationEx(0, buf, ctypes.byref(size)):
                raise OSError("GetLogicalProcessorInformationEx failed")
            raw, off = buf.raw, 0
            while off < size.value:
                _rel, sz = struct.unpack_from("<II", raw, off)
                eff = raw[off + 9]
                mask, group = struct.unpack_from("<QH", raw, off + 32)
                cores.append((eff, [group * 64 + i for i in range(64) if mask >> i & 1]))
                off += sz
        else:
            seen = {}
            for cpu in sorted(Path("/sys/devices/system/cpu").glob("cpu[0-9]*")):
                n = int(cpu.name[3:])
                try:
                    cid = (cpu / "topology/core_id").read_text().strip() + "/" + \
                          (cpu / "topology/physical_package_id").read_text().strip()
                    cap = int((cpu / "cpu_capacity").read_text()) if (cpu / "cpu_capacity").exists() else \
                        int((cpu / "cpufreq/cpuinfo_max_freq").read_text())
                except Exception:
                    cid, cap = str(n), 0
                seen.setdefault(cid, [cap, []])[1].append(n)
            caps = sorted({c for c, _ in seen.values()})
            cores = [(caps.index(c), cpus) for c, cpus in seen.values()]
    except Exception:
        pass
    if not cores:
        n = os.cpu_count() or 8
        cores = [(0, [i]) for i in range(max(1, n // 2))]
    top = max(e for e, _ in cores)
    p = [c for e, c in cores if e == top]
    p_logical = sorted(x for c in p for x in c)
    return {"physical": len(cores), "logical": sum(len(c) for _, c in cores),
            "p_cores": len(p), "e_cores": len(cores) - len(p), "p_logical": p_logical,
            "p_mask": hex(sum(1 << i for i in p_logical)), "hybrid": len(p) != len(cores)}


def detect_cpu_name() -> str:
    if IS_WIN:
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        except Exception:
            pass
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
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


def disk_kinds() -> dict:
    """Drive letter -> 'NVMe' / 'SATA' / ... (one PowerShell call, Windows only)."""
    if not IS_WIN:
        return {}
    ps = ("Get-Partition | ? DriveLetter | % { $d = Get-PhysicalDisk -DeviceNumber $_.DiskNumber; "
          "\"$($_.DriveLetter)|$($d.BusType)|$($d.MediaType)|$($d.FriendlyName)\" }")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True,
                             timeout=60).stdout
        res = {}
        for line in out.splitlines():
            parts = line.strip().split("|")
            if len(parts) == 4:
                res[parts[0].upper() + ":"] = f"{parts[1]} {parts[2]} ({parts[3]})"
        return res
    except Exception:
        return {}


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
    return find_tool("server")


def find_tool(tool: str) -> Path | None:
    """llama-<tool>[.exe], or the unified 'llama' binary (used as 'llama <tool>')."""
    ext = ".exe" if IS_WIN else ""
    names = [f"llama-{tool}{ext}", f"llama{ext}"]
    if LLAMA_DIR.exists():
        for n in names:
            hits = sorted(LLAMA_DIR.rglob(n), key=lambda p: p.stat().st_mtime, reverse=True)
            if hits:
                return hits[0]
    for n in names:
        p = shutil.which(n)
        if p:
            return Path(p)
    return None


def tool_cmd(exe: Path, tool: str) -> list[str]:
    if exe.stem.lower() == "llama":
        return [str(exe), "serve" if tool == "server" else tool]
    return [str(exe)]


def server_cmd(exe: Path) -> list[str]:
    return tool_cmd(exe, "server")


@functools.lru_cache(maxsize=16)
def _help(cmd: tuple, mtime: float) -> str:
    try:
        r = subprocess.run(list(cmd) + ["--help"], capture_output=True, text=True, timeout=60,
                           encoding="utf-8", errors="replace")
        return r.stdout + r.stderr
    except Exception:
        return ""


def llama_help(exe: Path, tool: str = "server") -> str:
    return _help(tuple(tool_cmd(exe, tool)), exe.stat().st_mtime)


def cmd_install_llama(args) -> None:
    say("Looking up the newest llama.cpp build on GitHub...")
    # Builds are published as hourly pre-releases (bNNNNN); /releases/latest is a stable tag
    # without binaries, so walk the release list for the newest one that has our build.
    def cuda_ver(name: str) -> tuple:
        m = re.search(r"cuda-(\d+)\.(\d+)", name)
        return (int(m.group(1)), int(m.group(2))) if m else (0, 0)

    def pick_assets(assets: list[dict]) -> list[dict] | None:
        names = {a["name"].lower(): a for a in assets}
        if IS_WIN:
            mains = sorted((n for n in names if n.startswith("llama-") and "-bin-win-cuda-" in n
                            and n.endswith("-x64.zip")), key=cuda_ver, reverse=True)
            if args.cuda:
                mains = [n for n in mains if f"cuda-{args.cuda}" in n]
            if not mains:
                return None
            main = mains[0]
            rt = next((n for n in names if n.startswith("cudart") and "win" in n and n.endswith("-x64.zip")
                       and cuda_ver(n) == cuda_ver(main)), None)
            return [names[main]] + ([names[rt]] if rt else [])
        main = next((n for n in names if "ubuntu" in n and "x64" in n and n.endswith(".zip")
                     and ("cuda" in n or "vulkan" not in n)), None)
        return [names[main]] if main else None

    rel = wanted = None
    try:
        for page in (1, 2, 3):
            for r in http_json(f"https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=30&page={page}"):
                if not r.get("draft") and (w := pick_assets(r.get("assets", []))):
                    rel, wanted = r, w
                    break
            if rel:
                break
    except Exception as e:
        die(f"could not reach GitHub: {e}")
    if not rel:
        die("no release with a Windows CUDA x64 build in the last 90 releases; install manually: winget install llama.cpp")
    tag, published = rel.get("tag_name"), rel.get("published_at", "")
    say(f"  newest build: {tag} ({published[:16].replace('T', ' ')} UTC)")
    if published[:10] < "2026-12-02":
        say("  WARNING: this build predates Ergo support (Dec 2, 2026). It will not load Ergo.")
    for old in LLAMA_DIR.glob("*") if LLAMA_DIR.exists() else []:
        if old.is_dir() and old.name != tag:
            say(f"  (older build left in {old}; delete it to save space)")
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
    report_features(exe)


def report_features(exe: Path) -> None:
    h = llama_help(exe)
    say(f"  llama.cpp: {exe}")
    for flag in ("--cpu-moe", "--override-tensor", "--moe-cache-mib", "--moe-cache-cpu-share", "--load-mode",
                 "--no-repack", "--spec-type", "--cache-reuse", "--cache-ram", "--override-kv", "--prio"):
        say(f"    {flag:22s} {'yes' if flag in h else 'MISSING'}")
    native = sorted(set(m.lower() for m in NATIVE_KV_RE.findall(h)))
    say(f"    native TurboQuant/PolarQuant KV types: {', '.join(native) if native else 'none (uses rotated q4_0)'}")
    for tool in ("imatrix", "quantize", "perplexity"):
        t = find_tool(tool)
        say(f"    llama-{tool:16s} {'yes' if t else 'MISSING'}")


# --------------------------------------------------------------------------- Hugging Face / local file discovery

def hf_repo_commit(repo: str) -> str:
    """The commit 'main' points at right now, so a multi-hour download and its checksums stay on one version."""
    try:
        return http_json(f"https://huggingface.co/api/models/{repo}").get("sha") or "main"
    except Exception as e:
        die(f"could not reach {repo}: {hf_error_hint(e)}")


def hf_repo_files(repo: str, rev: str = "main") -> list[dict]:
    """Every file in the repo: path, size and (for the big LFS files) sha256."""
    try:
        items = http_json(f"https://huggingface.co/api/models/{repo}/tree/{rev}?recursive=true")
    except Exception as e:
        die(f"could not list {repo}: {hf_error_hint(e)}")
    files = []
    for it in items:
        if it.get("type") != "file" or not it.get("path"):
            continue
        lfs = it.get("lfs") or {}
        files.append({"path": it["path"], "size": int(lfs.get("size") or it.get("size") or 0),
                      "sha256": lfs.get("oid"), "oid": it.get("oid")})
    files.sort(key=lambda f: f["path"])
    return files


def pick_gguf(listing: list[dict], quant: str) -> list[dict]:
    return [{"path": f["path"], "size": f["size"]} for f in listing
            if f["path"].lower().endswith(".gguf") and quant.lower() in f["path"].lower()
            and "mmproj" not in f["path"].lower()]


def hf_gguf_files(repo: str, quant: str) -> list[dict]:
    files = pick_gguf(hf_repo_files(repo), quant)
    if not files:
        die(f"no .gguf files matching '{quant}' in {repo}")
    return files


def repo_name(repo: str) -> str:
    """'ggml-org/Ergo-GGUF' -> 'Ergo', 'OpenUncensored/Ergo-Uncensored' -> 'Ergo-Uncensored'."""
    name = repo.rstrip("/").split("/")[-1]
    return re.sub(r"[-_.]gguf$", "", name, flags=re.I) or name


def hf_url(repo: str, path: str, rev: str = "main") -> str:
    return f"https://huggingface.co/{repo}/resolve/{rev}/{urllib.parse.quote(path)}"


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
        if (root / first).exists():
            return root
        for hit in root.rglob(first):
            return hit.parent
        for hit in root.rglob(f"*{first}.part"):       # LM Studio still downloading
            return hit.parent
    return None


def local_file(folder: Path, name: str) -> Path | None:
    """The finished file, or a partial download whose header is already on disk."""
    p = folder / name
    if p.exists():
        return p
    parts = sorted(folder.glob(f"*{name}.part"))
    return parts[0] if parts and parts[0].stat().st_size > 1 * MiB else None


def read_headers(files: list[dict], repo: str | None, folder: Path | None) -> list[dict]:
    """Read every shard's header in parallel: local copy (even partial) first, else HTTP Range."""
    def one(f):
        lp = local_file(folder, Path(f["path"]).name) if folder else None
        if lp:
            return read_local_header(lp, f["size"])
        if not repo:
            raise FileNotFoundError(f["path"])
        return read_remote_header(hf_url(repo, f["path"]), f["size"])
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        return list(ex.map(one, files))


def flatten_headers(headers: list[dict], files: list[dict]) -> tuple[dict, list[dict], list[dict]]:
    meta = headers[0]["meta"]
    tensors, shards = [], []
    for i, (h, f) in enumerate(zip(headers, files)):
        shards.append({"name": Path(f["path"]).name, "data_start": h["data_start"]})
        for t in h["tensors"]:
            tensors.append({"name": t["name"], "dims": t["dims"], "type": t["type"], "offset": t["offset"],
                            "bytes": t["bytes"], "nbytes": t["nbytes"], "shard": i})
    return meta, tensors, shards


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


def kv_bytes(meta: dict, arch: str, ctx: int, k_bytes: float, v_bytes: float | None = None) -> int:
    v_bytes = k_bytes if v_bytes is None else v_bytes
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
    per_tok = int(n_kv) * (int(hk) * k_bytes + int(hv) * v_bytes)
    full = (n_layer - n_swa_layers) * ctx * per_tok
    local = n_swa_layers * min(ctx, int(swa or ctx)) * per_tok
    return int((full + local) * 1.1)


def resolve_kv(preset: str, ctx: int, help_text: str = "") -> tuple[str, str, str]:
    """Return (K type, V type, description). 'auto' = q8 up to 32k context, rotated 4-bit beyond."""
    if preset == "native":
        found = NATIVE_KV_RE.findall(help_text or "")
        if found:
            t = found[0].lower()
            return t, t, f"native {t} (TurboQuant/PolarQuant-family cache type in this build)"
        preset = "turbo"
    if preset == "auto":
        preset = "q8" if ctx <= 32768 else "turbo"
    if preset not in KV_PRESETS:
        die(f"unknown --kv {preset}; choose from auto, native, {', '.join(KV_PRESETS)}")
    k, v = KV_PRESETS[preset]
    desc = {"turbo": "rotated 4-bit (TurboQuant/PolarQuant stage 1: Hadamard rotation + scalar quantizer)",
            "turbo5": "rotated 5-bit (TurboQuant-style)", "q8": "8-bit", "f16": "16-bit"}[preset]
    return k, v, desc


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


def ub_compute_bytes(meta: dict, arch: str, ub: int) -> int:
    """Rough CUDA compute-buffer size for a prefill micro-batch."""
    n_embd = int(meta.get(f"{arch}.embedding_length") or 8192)
    n_ff_exp = int(meta.get(f"{arch}.expert_feed_forward_length") or 4096)
    n_used = int(meta.get(f"{arch}.expert_used_count") or 8)
    return int(ub * n_embd * 4 * 12 + ub * n_ff_exp * n_used * 4 * 2 + 256 * MiB)


def make_plan(tensors: list[dict], meta: dict, hw: dict, ctx: int, reserve: int, opts: dict) -> dict:
    """opts: moe_cache_ok, disk_bw, kv (k,v types), ub, n_used, pin_bytes, profile, cache_ram_mib."""
    arch = meta.get("general.architecture", "unknown")
    for t in tensors:
        t["kind"], t["prob"] = classify(t["name"], meta, arch)
    sz = lambda t: t.get("nbytes") or t["bytes"]

    gpu = hw.get("gpu") or {}
    free_vram = max(0, gpu.get("total", 0) - gpu.get("used", 0))
    ktype, vtype = opts.get("kv", ("q8_0", "q8_0"))
    kv = kv_bytes(meta, arch, ctx, KV_BYTES.get(ktype, 1.0625), KV_BYTES.get(vtype, 1.0625))
    compute = ub_compute_bytes(meta, arch, opts.get("ub", 512))
    budget = free_vram - kv - reserve - compute
    plan_gpu, plan_cpu = [], []
    used = 0
    # Greedy by "bytes read per token per byte stored", ties broken by layer order.
    # Routed experts are never pinned whole: one layer of Ergo experts is ~8.5 GB but only
    # 8/256 of it is touched per token, so leftover VRAM is worth more as an expert cache.
    # Tiny tensors (norms, scales, router) always go to the GPU: they cost nothing and splitting
    # a layer over CPU and GPU costs a sync per split.
    candidates = sorted((t for t in tensors if t["kind"] not in ("routed", "embedding")),
                        key=lambda t: (sz(t) >= 16 * MiB, -t["prob"], layer_of(t["name"])))
    for t in candidates:
        if used + sz(t) <= budget:
            plan_gpu.append(t)
            used += sz(t)
        else:
            plan_cpu.append(t)
    routed = [t for t in tensors if t["kind"] == "routed"]
    embed = [t for t in tensors if t["kind"] == "embedding"]
    leftover = max(0, budget - used)
    moe_cache_mib = int(leftover * 0.9 / MiB) if (opts.get("moe_cache_ok", True) and routed) else 0
    gpu_routed = []
    if not opts.get("moe_cache_ok", True) and routed and leftover > 0:
        for t in sorted(routed, key=lambda t: layer_of(t["name"])):
            if sz(t) <= leftover:
                gpu_routed.append(t)
                leftover -= sz(t)

    n_exp = int(meta.get(f"{arch}.expert_count") or 256)
    n_used_meta = int(meta.get(f"{arch}.expert_used_count") or 8)
    n_used = int(opts.get("n_used") or n_used_meta)
    total = sum(sz(t) for t in tensors)
    routed_total = sum(sz(t) for t in routed)
    routed_cpu = sum(sz(t) for t in routed if t not in gpu_routed)
    hot_cpu = sum(sz(t) for t in plan_cpu)                   # read every token, lives in RAM
    ram = hw.get("ram", 0)
    cache_ram = opts.get("cache_ram_mib", 2048) * MiB
    free_ram = max(0, ram - 10 * GiB - hot_cpu - cache_ram - 2 * GiB)   # Windows + apps + llama buffers
    pin = min(opts.get("pin_bytes", 0), int(free_ram * 0.85), routed_cpu)
    page_cache = max(0, free_ram - pin)

    # ---- speed model (rough, labelled as such everywhere it is shown)
    routed_per_tok = routed_cpu / n_exp * n_used
    prof = opts.get("profile")
    if prof and pin:
        pin_hit = predicted_pin_hit(prof, pin, per_expert_bytes(tensors, n_exp))
    else:
        pin_hit = min(0.9, 1.5 * pin / routed_cpu) if routed_cpu else 0.0
    # the unpinned page cache is LRU against a cyclic 63-layer scan: assume it does only half as well
    lru_hit = min(0.5, 0.5 * page_cache / routed_cpu) if routed_cpu else 0.0
    ram_hit = pin_hit + (1 - pin_hit) * lru_hit
    from_ssd = routed_per_tok * (1 - ram_hit)
    from_ram = routed_per_tok * ram_hit + hot_cpu
    ram_bw, gpu_bw = 60e9, 600e9
    disk_bw = max(opts.get("disk_bw", 3e9), 1e8)
    t_tok = from_ssd / disk_bw + from_ram / ram_bw + used / gpu_bw + 0.03
    est = {"tok_s": 1 / t_tok, "ssd_gb_per_token": from_ssd / GiB, "ram_gb_per_token": from_ram / GiB,
           "ram_hit": ram_hit, "pin_hit": pin_hit, "disk_bw": disk_bw}

    return {
        "arch": arch, "n_layer": meta.get(f"{arch}.block_count"),
        "experts": f"{n_used}/{n_exp}" + (f" (model default {n_used_meta})" if n_used != n_used_meta else ""),
        "total_bytes": total, "routed_bytes": routed_total,
        "gpu_bytes": used + sum(sz(t) for t in gpu_routed), "cpu_hot_bytes": hot_cpu,
        "embed_bytes": sum(sz(t) for t in embed), "kv_bytes": kv, "kv_types": [ktype, vtype],
        "compute_bytes": compute, "free_vram": free_vram, "reserve": reserve,
        "moe_cache_mib": moe_cache_mib, "cpu_rules": compress_rules([t["name"] for t in plan_cpu]),
        "gpu_routed_rules": compress_rules([t["name"] for t in gpu_routed]),
        "page_cache_bytes": page_cache, "pin_bytes": pin, "estimate": est, "profiled": bool(prof),
        "bf16_hot_bytes": sum(sz(t) for t in tensors if t["kind"] not in ("routed", "embedding")
                              and GGML_TYPES.get(t["type"], ("",))[0] in ("bf16", "f16", "f32") and sz(t) > 64 * MiB),
    }


def print_plan(p: dict) -> None:
    say(f"\n  model arch         {p['arch']}  ({p['n_layer']} layers, {p['experts']} experts active)")
    say(f"  total weights      {gb(p['total_bytes'])}   (routed experts {gb(p['routed_bytes'])})")
    say(f"  GPU (pinned)       {gb(p['gpu_bytes'])}  of {gb(p['free_vram'])} free VRAM")
    say(f"  GPU KV cache       {gb(p['kv_bytes'])}  ({'/'.join(p['kv_types'])})   compute buffer ~{gb(p['compute_bytes'])}")
    say(f"  GPU expert cache   {p['moe_cache_mib']:,} MiB")
    say(f"  RAM, every token   {gb(p['cpu_hot_bytes'])}  (tensors that did not fit on the GPU)")
    say(f"  RAM, hot experts   {gb(p['pin_bytes'])}  locked in RAM by serve"
        + ("" if p.get("profiled") else "  (needs: hybrid profile; estimate assumes it)"))
    say(f"  RAM page cache     {gb(p['page_cache_bytes'])}  (LRU for everything else)")
    e = p["estimate"]
    say(f"  ROUGH estimate     ~{e['tok_s']:.2f} tokens/s  (~{e['ssd_gb_per_token']:.1f} GB/token from SSD at "
        f"{e['disk_bw'] / 1e9:.1f} GB/s, ~{e['ram_gb_per_token']:.1f} GB/token from RAM, "
        f"expert RAM hit rate ~{e['ram_hit'] * 100:.0f}%)")
    say("                     measure the real number with: hybrid bench   (or let hybrid tune find the best setup)")
    if p.get("bf16_hot_bytes", 0) > 4 * GiB:
        say(f"\n  TIP: {gb(p['bf16_hot_bytes'])} of every-token weights are 16-bit. 'hybrid requant' rewrites them "
            f"to 8-bit\n       (experts untouched): ~half the every-token bytes, more VRAM and RAM for caching.")


# --------------------------------------------------------------------------- expert profile / pinning

def per_expert_bytes(tensors: list[dict], n_exp: int) -> dict[int, int]:
    """layer -> bytes of one expert across that layer's routed tensors (up + down [+ gate])."""
    out = defaultdict(int)
    for t in tensors:
        if ROUTED_RE.search(t["name"]):
            out[layer_of(t["name"])] += (t.get("nbytes") or t["bytes"]) // n_exp
    return dict(out)


def hot_order(profile: dict) -> list[tuple[int, int, float]]:
    """(layer, expert, count) sorted hottest first - a static LFU ranking."""
    items = []
    for lay, counts in profile["counts"].items():
        for e, c in enumerate(counts):
            items.append((int(lay), e, c))
    items.sort(key=lambda x: -x[2])
    return items


def predicted_pin_hit(profile: dict, budget: int, pe_bytes: dict[int, int]) -> float:
    total = sum(sum(c) for c in profile["counts"].values()) or 1
    got, used = 0.0, 0
    for lay, e, c in hot_order(profile):
        b = pe_bytes.get(lay, 0)
        if used + b > budget:
            continue
        used += b
        got += c
    return got / total


def pin_ranges(st: dict, budget: int) -> tuple[list[tuple[str, int, int]], float, int]:
    """File byte ranges of the hottest experts that fit in budget, merged where adjacent."""
    prof = st["profile"]
    n_exp = int(st["meta_keys"].get(f"{st['plan']['arch']}.expert_count") or 256)
    folder = Path(st["layout"]["primary_dir"])
    by_layer = defaultdict(list)
    for t in st["tensors"]:
        if ROUTED_RE.search(t["name"]):
            by_layer[layer_of(t["name"])].append(t)
    pe = per_expert_bytes(st["tensors"], n_exp)
    total = sum(sum(c) for c in prof["counts"].values()) or 1
    chosen, used, got = [], 0, 0.0
    for lay, e, c in hot_order(prof):
        b = pe.get(lay, 0)
        if not b or used + b > budget:
            continue
        used += b
        got += c
        for t in by_layer[lay]:
            sh = st["shards"][t["shard"]]
            per = (t.get("nbytes") or t["bytes"]) // n_exp
            chosen.append((str(folder / sh["name"]), sh["data_start"] + t["offset"] + e * per, per))
    chosen.sort()
    merged = []
    for p, off, n in chosen:
        if merged and merged[-1][0] == p and merged[-1][1] + merged[-1][2] == off:
            merged[-1] = (p, merged[-1][1], merged[-1][2] + n)
        else:
            merged.append((p, off, n))
    return merged, got / total, used


class ExpertPinner:
    """Locks the hottest experts' file pages in RAM (VirtualLock / mlock).
    The pages are the OS file cache, shared with llama.cpp's mmap of the same file, so a locked
    expert is a RAM hit for llama.cpp and can never be evicted by the cold-expert stream."""

    def __init__(self, ranges: list[tuple[str, int, int]]):
        self.ranges = ranges
        self.maps, self.files, self.views = [], [], []
        self.locked = 0
        self.mode = "off"
        self.error = ""
        self.done = threading.Event()

    def start(self) -> None:
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        total = sum(n for _, _, n in self.ranges)
        gran = mmap.ALLOCATIONGRANULARITY
        try:
            locker = self._locker(total)
            self.mode = "locked" if locker else "warm"
            files: dict[str, object] = {}
            jobs = []
            for path, off, n in self.ranges:
                a = off - off % gran
                if path not in files:
                    files[path] = open(path, "rb")
                    self.files.append(files[path])
                m = mmap.mmap(files[path].fileno(), n + (off - a), access=mmap.ACCESS_COPY, offset=a)
                self.maps.append(m)
                view = ctypes.c_char.from_buffer(m)
                self.views.append(view)
                jobs.append((m, off - a, ctypes.addressof(view) + (off - a), n))
            lock_ok = [True]

            def one(job):                      # page faults in parallel: SSDs need queue depth
                m, start, addr, n = job
                if locker and lock_ok[0] and locker(addr, n):
                    return n
                lock_ok[0] = False
                self._touch(m, start, n)
                return n
            with cf.ThreadPoolExecutor(8) as ex:
                for n in ex.map(one, jobs):
                    self.locked += n
            if not lock_ok[0]:
                self.mode = "warm"
                self.error = self.error or f"VirtualLock/mlock refused (error {ctypes.get_last_error() if IS_WIN else ''}); keeping pages warm instead"
            if self.mode == "warm":
                threading.Thread(target=self._rewarm, daemon=True).start()
        except Exception as e:
            self.error = str(e)
        finally:
            self.done.set()

    def _touch(self, m, start: int, n: int) -> None:
        for p in range(start, start + n, 4096):
            m[p]

    def _rewarm(self) -> None:
        while True:                                     # keeps pages hot when locking was refused
            time.sleep(30)
            for (_, off, n), m in zip(self.ranges, self.maps):
                self._touch(m, off % mmap.ALLOCATIONGRANULARITY, n)

    def _locker(self, total: int):
        if IS_WIN:
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            k32.SetProcessWorkingSetSize.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
            k32.VirtualLock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            proc = k32.GetCurrentProcess()
            if not k32.SetProcessWorkingSetSize(proc, total + 512 * MiB, total + 1024 * MiB):
                self.error = f"SetProcessWorkingSetSize refused (error {ctypes.GetLastError()})"
                return None
            return lambda addr, n: bool(k32.VirtualLock(ctypes.c_void_p(addr), ctypes.c_size_t(n)))
        try:
            libc = ctypes.CDLL(None, use_errno=True)
            libc.mlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            return lambda addr, n: libc.mlock(ctypes.c_void_p(addr), ctypes.c_size_t(n)) == 0
        except Exception:
            return None


def pin_budget(st: dict, requested_gb: float | None) -> int:
    p = st["plan"]
    auto = p.get("pin_bytes", 0) or max(0, int((st["hw"]["ram"] - 10 * GiB - p["cpu_hot_bytes"]
                                                  - 2048 * MiB - 2 * GiB) * 0.85))
    if requested_gb is None:
        return auto
    return int(requested_gb * GiB)


# --------------------------------------------------------------------------- disk selection

def probe_disks(disks: list[str], test_speed: bool) -> list[dict]:
    kinds = disk_kinds()
    info = []
    for d in disks:
        free = disk_free(d)
        if free is None:
            say(f"  {d} not found, skipping")
            continue
        speed = disk_write_speed(d) if test_speed else None
        kind = kinds.get(d.upper().rstrip("\\"), "")
        info.append({"disk": d, "free": free, "speed": speed, "nvme": "nvme" in kind.lower()})
        s = f"{speed / 1e9:.2f} GB/s write" if speed else "speed not tested"
        say(f"  {d}  free {gb(free)}  {s}  {kind}")
    if not info:
        die("none of the target disks exist")
    return info


def folder_bytes(folder: Path) -> int:
    """Bytes already in a folder (finished and partial downloads alike)."""
    try:
        return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())
    except OSError:
        return 0


def path_free(p: Path) -> int:
    """Free space on the disk a (possibly not yet existing) folder lives on."""
    q = p
    while not q.exists() and q.parent != q:
        q = q.parent
    try:
        return shutil.disk_usage(q).free
    except OSError:
        return 0


def abs_dir(p) -> Path:
    """Folders are stored absolute: later commands are run from other working directories."""
    return Path(os.path.abspath(os.path.expanduser(str(p))))


def same_path(a, b) -> bool:
    return os.path.normcase(str(abs_dir(a))) == os.path.normcase(str(abs_dir(b)))


def folders_overlap(a, b) -> bool:
    a, b = (os.path.normcase(str(abs_dir(x))).rstrip("\\/") + os.sep for x in (a, b))
    return a.startswith(b) or b.startswith(a)


def source_have(folder: Path, files: list[dict]) -> int:
    """Bytes of a safetensors download that are already in its folder (finished and partial files)."""
    n = 0
    for f in files:
        for p in (folder / f["path"], folder / (f["path"] + ".part")):
            try:
                n += min(p.stat().st_size, f["size"])
            except OSError:
                pass
    try:
        n += sum(p.stat().st_size for p in (folder / ".cache" / "huggingface" / "download").glob("*.incomplete"))
    except OSError:
        pass
    return n


def same_disk(a: Path, b: Path) -> bool:
    if IS_WIN:
        return abs_dir(a).drive.upper() == abs_dir(b).drive.upper()
    def dev(p: Path):
        while not p.exists() and p.parent != p:
            p = p.parent
        return p.stat().st_dev
    try:
        return dev(a) == dev(b)
    except OSError:
        return False


def choose_convert_layout(src_need: int, out_need: int, disks: list[str], repo: str, test_speed: bool,
                          src_dir: Path | None, out_dir: Path | None, files: list[dict]) -> tuple[Path, Path]:
    """Where the downloaded safetensors and the converted GGUF go.
    The GGUF is what llama.cpp streams on every token, so it gets the fastest NVMe disk. The safetensors are
    read once, front to back, during conversion: a slow disk is fine, and keeping them off the GGUF's disk
    leaves that disk's free space alone. Only what a run really reuses counts as room: the part of the
    download that is already there, and an abandoned staging folder (it is cleared before converting)."""
    margin = 5 * GiB
    name = repo_name(repo)
    info = probe_disks(disks, test_speed) if (src_dir is None or out_dir is None) else []
    rank = lambda i: (i["nvme"], i["speed"] or 0, i["free"])
    src_have = lambda d: source_have(Path(d), files)
    out_have = lambda d: folder_bytes(Path(d) / ".converting")
    if out_dir is None:
        cand = lambda i: default_out_dir(i["disk"], repo)
        fits = [i for i in info if i["free"] + out_have(cand(i)) - margin >= out_need]
        if not fits:
            die(f"the converted GGUF needs {gb(out_need)}, and none of {', '.join(i['disk'] for i in info)} has that "
                f"much free. Free some space, or name a folder with --out-dir.")
        out_dir = cand(max(fits, key=rank))
    if src_dir is None:
        cand = lambda i: Path(disk_root(i["disk"])) / "models" / (name + "-safetensors")
        def room(i) -> int:
            free = i["free"] + src_have(cand(i)) - margin
            if same_disk(cand(i), out_dir):
                free -= max(0, out_need - out_have(out_dir))
            return free
        fits = [i for i in info if room(i) >= src_need]
        if not fits:
            die(f"the safetensors download needs {gb(src_need)} on top of {gb(out_need)} for the GGUF, and "
                f"{', '.join(i['disk'] for i in info)} do not have room for both. Add a disk with --disks, or name "
                f"a folder with --source-dir.")
        # off the GGUF's disk first; among those, the one with the most room
        src_dir = cand(max(fits, key=lambda i: (not same_disk(cand(i), out_dir), room(i))))
    if folders_overlap(src_dir, out_dir):
        die(f"the safetensors folder ({src_dir}) and the GGUF folder ({out_dir}) must be two separate folders, "
            f"neither inside the other. Name another one with --out-dir (or --source-dir).")
    for label, folder, need, have in (("safetensors", src_dir, src_need, src_have(src_dir)),
                                      ("GGUF", out_dir, out_need, out_have(out_dir))):
        free = path_free(folder) + have - margin
        if free < need:
            die(f"{folder} has room for {gb(max(free, 0))} of {label} (keeping 5 GB free); it needs {gb(need)}")
    if same_disk(src_dir, out_dir):
        both = path_free(out_dir) + src_have(src_dir) + out_have(out_dir) - margin
        if both < src_need + out_need:
            die(f"{src_dir} and {out_dir} are on one disk, which has room for {gb(max(both, 0))} "
                f"(keeping 5 GB free); together they need {gb(src_need + out_need)}")
    return src_dir, out_dir


def choose_layout(files: list[dict], disks: list[str], subdir: str, test_speed: bool) -> dict:
    need = sum(f["size"] for f in files)
    info = probe_disks(disks, test_speed)
    margin = 5 * GiB
    fits = [i for i in info if i["free"] - margin >= need]
    rank = lambda i: (i["nvme"], i["speed"] or 0, i["free"])     # NVMe first: SATA QLC random reads are ~10x slower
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
        for f in files:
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


# --------------------------------------------------------------------------- commands: setup

def lmstudio_partial_downloads() -> list[tuple[Path, int]]:
    out = []
    for root in lmstudio_model_dirs():
        for p in root.rglob("*.part"):
            out.append((p, p.stat().st_size))
    return out


def cmd_doctor(args) -> None:
    gpu = detect_gpu()
    topo = cpu_topology()
    say(f"OS            {platform.platform()}")
    say(f"Python        {sys.version.split()[0]}")
    cores = f"{topo['physical']} cores / {topo['logical']} threads"
    if topo["hybrid"]:
        cores += f"  ({topo['p_cores']} P-cores = CPUs {topo['p_logical'][0]}-{topo['p_logical'][-1]}, {topo['e_cores']} E-cores)"
    say(f"CPU           {detect_cpu_name()}  {cores}")
    say(f"RAM           {gb(detect_ram())}")
    if gpu:
        say(f"GPU           {gpu['name']}  {gb(gpu['total'])} total, {gb(gpu['used'])} in use, driver {gpu['driver']}")
        apps = gpu_apps()
        if gpu["used"] > 1.5 * GiB:
            shown = ", ".join(apps[:10]) + (f" and {len(apps) - 10} more" if len(apps) > 10 else "")
            say(f"  NOTE: {gb(gpu['used'])} of VRAM is already taken" + (f" ({len(apps)} apps: {shown})" if apps else "") +
                ".\n        Close the heavy ones (Blender, Unity, Docker, browsers, Steam, Overwolf) before 'hybrid plan' -"
                "\n        every GB freed is more model on the GPU.")
    else:
        say("GPU           NVIDIA GPU not found (nvidia-smi missing)")
    kinds = disk_kinds()
    for d in (args.disks or DEFAULT_DISKS):
        f = disk_free(d)
        kind = kinds.get(d.upper().rstrip("\\"), "")
        say(f"Disk {d:8s} {gb(f) + ' free' if f is not None else 'not found'}  {kind}")
        if "SATA" in kind or "HDD" in kind:
            say(f"  NOTE: {d} is not NVMe - don't stream the model from it.")
    parts = lmstudio_partial_downloads()
    if parts:
        drive = parts[0][0].drive or "/"
        have = sum(s for _, s in parts)
        free = disk_free(drive) or 0
        say(f"LM Studio     downloading {len(parts)} part file(s) on {drive}, {gb(have)} so far, {gb(free)} free there")
        try:
            files = pick_gguf(hf_repo_files(DEFAULT_REPO), DEFAULT_QUANT)
            need = sum(f["size"] for f in files) - have
            if files and need > free:
                say(f"  WARNING: {gb(need)} still to download but only {gb(free)} free on {drive} - it will fail.\n"
                    f"  Move LM Studio's models folder to a bigger NVMe drive (My Models > folder) and restart the download,\n"
                    f"  or stop it and use: hybrid plan  (picks E:/J:) + hybrid download")
        except SystemExit:
            pass
    exe = find_llama_server()
    if exe:
        report_features(exe)
    else:
        say("llama.cpp     not installed - run: hybrid install-llama")
    hf = find_hf_cli()
    say(f"Hugging Face  {'hf CLI: ' + hf if hf else 'hf CLI not installed; the built-in downloader is used (pip install -U huggingface_hub for the faster one)'}")
    ready = (CONVERT_DIR / "venv" / "hybrid-ready.json").exists() and venv_python(CONVERT_DIR / "venv").exists()
    say(f"Converter     {'Python environment ready in ' + str(CONVERT_DIR) if ready else 'not set up yet (hybrid convert builds it on first use: about 0.8 GB, a few minutes)'}")
    try:
        st = load_state()
        src = st.get("source")
    except (OSError, ValueError, AttributeError) as e:  # doctor must still report when the plan file is damaged
        st, src = {}, None
        say(f"Plan          {STATE_FILE} cannot be read ({e}).\n"
            f"  Delete that file (or put a good copy in its place), then run: hybrid plan")
    if src:
        try:
            total = sum(f["size"] for f in src["files"])
            left = sum(f["size"] for f in source_missing(src))
            built = converted_files(src)
            copy = active_copy(st, src["repo"])         # the plan may run from a requantized / pruned copy
            if copy:
                gguf = (f"requantized / pruned copy in use: {len(copy[1])} file(s), "
                        f"{gb(sum(f['size'] for f in copy[1]))} in {copy[0]}"
                        + (f"\n              (as converted: {len(built)} file(s), "
                           f"{gb(sum(o['size'] for o in built))} in {src['out_dir']})" if built else ""))
            elif built:
                gguf = f"built: {len(built)} file(s), {gb(sum(o['size'] for o in built))} in {src['out_dir']}"
            else:
                gguf = f"not built yet -> {src['out_dir']}  (hybrid download, then hybrid convert)"
            say(f"Model         {src['repo']} (safetensors, commit {str(src.get('revision'))[:8]})\n"
                f"  safetensors {gb(total - left)} of {gb(total)} in {src['dir']}"
                + ("  (no longer needed: the GGUF is built)" if left and (built or copy) else "") + "\n"
                f"  GGUF        {gguf}")
        except (KeyError, TypeError, AttributeError) as e:
            say(f"Model         the plan in {STATE_FILE} is incomplete ({type(e).__name__}: {e}); run: hybrid plan")


def plan_from_state(st: dict, hw: dict | None = None, **over) -> dict:
    """Re-run the planner from saved state (used after requant/prune/profile and on OOM retries)."""
    hw = hw or dict(st["hw"])
    o = dict(st.get("plan_opts", {}))
    o.update(over)
    if st.get("profile"):
        o["profile"] = st["profile"]
    o["kv"] = tuple(o.get("kv", ("q8_0", "q8_0")))
    return make_plan([dict(t) for t in st["tensors"]], st["meta_keys"], hw, o.get("ctx", st["ctx"]),
                     int(o.get("reserve", st["reserve_gb"] * GiB)), o)


def converted_files(source: dict) -> list[dict]:
    """The GGUF shards 'hybrid convert' wrote for a safetensors repo, if all of them are still there."""
    outs = source.get("outputs") or []
    folder = Path(source["out_dir"])
    try:
        if outs and all((folder / o["path"]).stat().st_size == o["size"] for o in outs):
            return [{"path": o["path"], "size": o["size"]} for o in outs]
    except OSError:
        pass
    return []


def plain_file_name(name: str) -> bool:
    """A repo file name that is safe to join to a folder and to put on a command line."""
    return (bool(PLAIN_NAME_RE.fullmatch(name)) and not name.endswith((".", " "))
            and not DEVICE_NAME_RE.match(name))


def read_convert_record(out_dir: Path, repo: str) -> dict:
    """The note 'hybrid convert' left in a folder, if it is about this repo. plan.json alone would forget a
    finished conversion as soon as another model is planned; the note stays with the files."""
    try:
        rec = json.loads((Path(out_dir) / CONVERT_RECORD).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(rec, dict) or str(rec.get("repo", "")).lower() != repo.lower():
        return {}
    outs = rec.get("outputs") or []
    if not all(isinstance(o, dict) and isinstance(o.get("size"), int) and plain_file_name(str(o.get("path", "")))
               and str(o["path"]).lower().endswith(".gguf") for o in outs):
        return {}
    rec["out_dir"] = str(out_dir)
    return rec


def convert_record(out_dir: Path, repo: str) -> dict:
    """Like read_convert_record, but only when every GGUF file it lists is still there in full."""
    rec = read_convert_record(out_dir, repo)
    return rec if rec and converted_files(rec) else {}


def write_convert_record(src: dict) -> None:
    rec = {k: src.get(k) for k in ("kind", "repo", "revision", "name", "dir", "files", "out_need", "outputs",
                                   "converter")}
    try:
        (Path(src["out_dir"]) / CONVERT_RECORD).write_text(json.dumps(rec, indent=1), encoding="utf-8")
    except OSError as e:
        say(f"  NOTE: could not write {CONVERT_RECORD} next to the GGUF ({e}); only plan.json knows about it.")


def foreign_gguf(out_dir: Path, repo: str, mine=()) -> list[str]:
    """GGUF files in a folder that 'hybrid convert' did not write there for this repo."""
    try:
        names = sorted(p.name for p in Path(out_dir).glob("*.gguf"))
    except OSError:
        return []
    own = set(mine) | {o["path"] for o in read_convert_record(out_dir, repo).get("outputs") or []}
    return [n for n in names if n not in own]


def default_out_dir(disk: str, repo: str) -> Path:
    """<disk>\\models\\<name>; <owner>-<name> when that folder already holds another model's GGUF
    (Amazon-FMR/Ergo and ggml-org/Ergo-GGUF would both be 'Ergo', with the same file names)."""
    base = Path(disk_root(disk)) / "models"
    plain = base / repo_name(repo)
    return base / repo.strip("/").replace("/", "-") if foreign_gguf(plain, repo) else plain


def remember_built(prev: dict, source: dict | None = None) -> dict:
    """repo -> folder of every GGUF built here, carried through every plan (lower-case repo names)."""
    built = dict(prev.get("built") or {})
    for src in (prev.get("source"), source):
        if src and src.get("outputs"):
            built[str(src["repo"]).lower()] = src["out_dir"]
    return built


def active_copy(prev: dict, repo: str):
    """The requantized / pruned copy the saved plan runs from, if it belongs to this safetensors repo."""
    src = saved_source(prev, repo)
    # the planned model's copy is its layout; for a repo that is not the planned one it was noted in sources.json
    lay = prev.get("layout") if src and src is prev.get("source") else src.get("copy")
    if not lay or not src or same_path(lay["primary_dir"], src["out_dir"]):
        return None
    try:
        if all((Path(f["dir"]) / Path(f["path"]).name).stat().st_size == f["size"] for f in lay["files"]):
            return Path(lay["primary_dir"]), [{"path": f["path"], "size": f["size"]} for f in lay["files"]]
    except OSError:
        pass
    return None


def need_ascii_source(src_dir: Path, files: list[dict], advice: str) -> None:
    if IS_WIN and not str(src_dir).isascii() and any(f["path"] == "tokenizer.model" for f in files):
        die(f"the safetensors folder {src_dir} has a non-English character in its path. The converter's tokenizer "
            f"reader (sentencepiece) cannot open files there on Windows. {advice}")


def plan_source(args, listing: list[dict], prev: dict, rev: str, have_copy: bool = False) -> dict:
    """A repo with safetensors and no GGUF: decide where the download and the converted GGUF go, unless the
    GGUF has been built already."""
    is_gguf = lambda f: f["path"].lower().endswith(".gguf")
    files = [f for f in listing if "/" not in f["path"] and not SRC_SKIP_RE.search(f["path"]) and not is_gguf(f)]
    ggufs = [f["path"] for f in listing if is_gguf(f) and "mmproj" not in f["path"].lower()]
    if ggufs:                                   # they are not input for the converter
        say(f"  NOTE: this repo has {len(ggufs)} GGUF file(s), none with '{args.quant}' in the name: "
            + ", ".join(repr(n) for n in ggufs[:5]) + (", ..." if len(ggufs) > 5 else "")
            + f"\n  To use one of them instead of converting: hybrid plan --repo {args.repo} --quant <part of its name>")
    odd = [f["path"] for f in files if not plain_file_name(f["path"])]
    if odd:
        say(f"  NOTE: skipping {len(odd)} file(s) whose names are not plain file names: "
            + ", ".join(repr(n) for n in odd[:5]) + (", ..." if len(odd) > 5 else ""))
        files = [f for f in files if plain_file_name(f["path"])]
    weights = [f for f in files if f["path"].lower().endswith(".safetensors")]
    if not any(f["path"] == "config.json" for f in files):
        die(f"{args.repo} has safetensors but no config.json; llama.cpp's converter needs a transformers-style repo")
    src_need = sum(f["size"] for f in files)
    out_need = sum(f["size"] for f in weights) + 1 * GiB        # the same weights in another container
    name = repo_name(args.repo)
    say(f"  no {'matching ' if ggufs else ''}GGUF in this repo: {len(weights)} safetensors shard(s), {gb(src_need)}.\n"
        f"  llama.cpp only loads GGUF, so the files get downloaded and converted here "
        f"(hybrid download, then hybrid convert).")
    repo_l = args.repo.lower()
    old = saved_source(prev, args.repo)                         # also when another model was planned in between
    given = args.source_dir or (args.local_dir if args.local_dir and args.local_dir != "lmstudio" else None)
    pinned = {} if args.disks else old                          # --disks: choose the folders afresh
    src_dir = abs_dir(given) if given else (abs_dir(pinned["dir"]) if pinned else None)
    out_dir = abs_dir(args.out_dir) if args.out_dir else (abs_dir(pinned["out_dir"]) if pinned else None)

    def known(d) -> dict:                                       # a finished conversion of this repo in folder d
        if old and same_path(old["out_dir"], d) and converted_files(old):
            return old
        return convert_record(Path(d), args.repo)
    cands = [old.get("out_dir"), (prev.get("built") or {}).get(repo_l)]
    for d in args.disks or DEFAULT_DISKS:
        cands += [Path(disk_root(d)) / "models" / name, Path(disk_root(d)) / "models" / args.repo.replace("/", "-")]
    found = next((abs_dir(d) for d in cands if d and known(d)), None)
    if out_dir is None:
        out_dir = found
    built = known(out_dir) if out_dir is not None else {}
    if built:
        # Nothing is left to download or write, so no disk probing and no free-space checks.
        if args.disks and not args.out_dir:
            say(f"  (--disks ignored: the GGUF is already built in {out_dir})")
        src_dir = src_dir or abs_dir(built.get("dir") or f"{out_dir}-safetensors")
    elif have_copy and src_dir is not None and out_dir is not None:
        pass                                                    # the plan runs from a requantized / pruned copy
    else:
        if found and args.out_dir:
            say(f"  NOTE: a finished GGUF of this repo is in {found}; --out-dir names another folder, so this plans "
                f"a new download and conversion. (To use the finished one: hybrid plan --out-dir {found})")
        if src_dir is None or out_dir is None:
            say("Checking the target disks...")
        src_dir, out_dir = choose_convert_layout(src_need, out_need, args.disks or DEFAULT_DISKS, args.repo,
                                                 not args.no_disk_test, src_dir, out_dir, files)
        need_ascii_source(src_dir, files, "Pick another folder with --source-dir.")
        mine = [o["path"] for o in old.get("outputs") or []] if old and same_path(old["out_dir"], out_dir) else []
        foreign = foreign_gguf(out_dir, args.repo, mine)
        if foreign:
            die(f"{out_dir} already holds GGUF files that 'hybrid convert' did not write there ({foreign[0]}"
                f"{', ...' if len(foreign) > 1 else ''}); converting into it would overwrite or mix with them.\n"
                f"Name another folder for the new GGUF: hybrid plan --repo {args.repo} --out-dir <folder>")
    say(f"  safetensors -> {src_dir}\n  GGUF        -> {out_dir}")
    source = {"kind": "safetensors", "repo": args.repo, "revision": rev, "name": name, "dir": str(src_dir),
              "out_dir": str(out_dir), "files": files, "out_need": out_need}
    if built:
        source["outputs"] = built["outputs"]
        source["converter"] = built.get("converter")
        if built.get("revision") not in (None, rev):
            say(f"  NOTE: {args.repo} has changed on Hugging Face since the GGUF here was built "
                f"({str(built['revision'])[:8]} -> {rev[:8]}).\n"
                f"  To rebuild from the new version, delete the {len(built['outputs'])} .gguf file(s) of this model "
                f"in {out_dir} ({built['outputs'][0]['path']} ...) and run 'hybrid plan' again.")
            source["revision"] = built["revision"]
            source["files"] = built.get("files") or files
    elif old and same_path(old.get("dir", ""), src_dir):
        # Files fetched from an older commit can have the same size and other contents: fetch those again.
        sig = lambda f: f.get("sha256") or f.get("oid")
        stale = set(old.get("stale") or [])
        if old.get("revision") not in (None, rev):
            was = {f["path"]: sig(f) for f in old.get("files") or []}
            stale |= {f["path"] for f in files if not sig(f) or sig(f) != was.get(f["path"])}
        names = {f["path"] for f in files}
        stale = sorted(n for n in stale if n in names
                       and ((src_dir / n).is_file() or (src_dir / (n + ".part")).is_file()))
        if stale:
            source["stale"] = stale
            size = gb(sum(f["size"] for f in files if f["path"] in stale))
            if old.get("revision") not in (None, rev):
                say(f"  NOTE: {args.repo} changed on Hugging Face since these files were downloaded "
                    f"({str(old.get('revision'))[:8]} -> {rev[:8]}): {len(stale)} file(s) ({size}) get "
                    f"downloaded again.")
            else:                                               # an earlier plan already recorded the new commit
                say(f"  NOTE: {len(stale)} file(s) ({size}) in {src_dir} are from an older version of {args.repo}; "
                    f"'hybrid download' fetches them again.")
    return source


def plan_args(args) -> dict:
    return {"ctx": args.ctx, "kv": args.kv, "ub": args.ub, "reserve_gb": args.reserve_gb,
            "disk_read_gbps": args.disk_read_gbps}


def finish_plan(repo: str, quant: str, pa: dict, files: list[dict], layout: dict, folder: Path,
                header_repo: str | None, source: dict | None = None) -> dict:
    """Read the GGUF tensor tables, place them on GPU/RAM/SSD and save the plan."""
    say("Reading tensor tables from the GGUF headers (local copy if present, else HTTP; in parallel)...")
    try:
        headers = read_headers(files, header_repo, folder)
    except Exception as e:
        die(hf_error_hint(e))
    meta, tensors, shards = flatten_headers(headers, files)
    say(f"  {len(tensors)} tensors, architecture '{meta.get('general.architecture')}'")

    hw = {"gpu": detect_gpu(), "ram": detect_ram(), "cores": cpu_topology()["physical"], "topo": cpu_topology()}
    if not hw["gpu"]:
        die("no NVIDIA GPU detected (nvidia-smi not found)")
    if hw["gpu"]["used"] > 1.5 * GiB:
        say(f"  NOTE: {gb(hw['gpu']['used'])} of VRAM is in use by other apps; the plan only uses what's free.")
    exe = find_llama_server()
    help_text = llama_help(exe) if exe else ""
    moe_cache_ok = "--moe-cache-mib" in help_text if exe else True
    if not exe:
        say("  (llama.cpp not installed yet; assuming a current build)")
    prev = load_state()
    disk_bw = (prev.get("measured", {}).get("disk_read_fault") or pa["disk_read_gbps"] * 1e9)
    k, v, _ = resolve_kv(pa["kv"], pa["ctx"], help_text)
    opts = {"moe_cache_ok": moe_cache_ok, "disk_bw": disk_bw, "kv": (k, v), "ub": pa["ub"], "ctx": pa["ctx"],
            "cache_ram_mib": 2048, "pin_bytes": 1 << 62}
    p = make_plan(tensors, meta, hw, pa["ctx"], int(pa["reserve_gb"] * GiB), opts)
    print_plan(p)

    state = {"repo": repo, "quant": quant, "ctx": pa["ctx"], "reserve_gb": pa["reserve_gb"], "plan_args": pa,
             "layout": layout, "plan": p, "hw": hw, "tensors": tensors, "shards": shards,
             "plan_opts": {k2: v2 for k2, v2 in opts.items() if k2 != "profile"},
             "meta_keys": {k2: v2 for k2, v2 in meta.items()
                           if isinstance(v2, (int, float, str)) and not k2.startswith("tokenizer.")},
             "measured": prev.get("measured", {}), "tuned": prev.get("tuned", {}),
             "built": remember_built(prev, source)}
    if source:
        state["source"] = source
    save_state(state)
    return state


def cmd_plan(args) -> None:
    t_start = time.time()
    prev = load_state()
    say(f"Reading the file list for {args.repo} ({args.quant})...")
    rev = hf_repo_commit(args.repo)
    listing = hf_repo_files(args.repo, rev)
    files = pick_gguf(listing, args.quant)
    subdir = args.subdir or str(Path("models") / repo_name(args.repo))
    source = None
    if args.local_dir and args.local_dir != "lmstudio":
        args.local_dir = str(abs_dir(args.local_dir))

    if not files:
        if not any(f["path"].lower().endswith(".safetensors") for f in listing):
            die(f"{args.repo} has no .gguf files matching '{args.quant}' and no .safetensors files")
        copy = active_copy(prev, args.repo)
        if copy and args.out_dir:
            src0, want = saved_source(prev, args.repo), abs_dir(args.out_dir)
            if same_path(want, copy[0]) or (same_path(want, src0["out_dir"]) and not converted_files(src0)
                                            and not convert_record(want, args.repo)):
                if not same_path(want, copy[0]):
                    say(f"  NOTE: there is no converted GGUF in {want} any more; the plan stays on the requantized / "
                        f"pruned copy in {copy[0]}.\n"
                        f"  (To build it again: hybrid download --force, then hybrid convert --force)")
                args.out_dir = None
            else:
                copy = None                             # the GGUF as converted, or a new conversion elsewhere
        if copy and args.disks:
            say(f"  (--disks ignored: the plan runs from the requantized / pruned copy in {copy[0]}; "
                f"for a new conversion name its folder with --out-dir)")
            args.disks = None
        source = plan_source(args, listing, prev, rev, have_copy=bool(copy))
        files = converted_files(source)
        if copy:
            folder, files = copy
            say(f"Using the requantized / pruned copy the plan already runs from: {folder}"
                + (f"\n  (for the GGUF as converted: hybrid plan --out-dir {source['out_dir']})"
                   if converted_files(source) else ""))
        elif not files:
            # Nothing to place on GPU/RAM/SSD until the GGUF exists: 'convert' finishes the plan.
            save_state({"repo": args.repo, "quant": args.quant, "ctx": args.ctx, "reserve_gb": args.reserve_gb,
                        "plan_args": plan_args(args), "source": source,
                        "measured": prev.get("measured", {}), "tuned": prev.get("tuned", {}),
                        "built": remember_built(prev)})
            say(f"\nPlan saved to {STATE_FILE}  ({time.time() - t_start:.1f} s)")
            missing = source_missing(source)
            if missing:
                say(f"Next: hybrid download   ({gb(sum(f['size'] for f in missing))} to go), then: hybrid convert")
            else:
                say("The safetensors are already complete. Next: hybrid convert")
            return
        else:
            folder = Path(source["out_dir"])
            say(f"Using the GGUF that 'hybrid convert' built in {folder}.")
        layout = {"primary_dir": str(folder),
                  "files": [{"path": f["path"], "size": f["size"], "dir": str(folder)} for f in files]}
        header_repo, local = None, True
    else:
        need = sum(f["size"] for f in files)
        say(f"  {len(files)} file(s), {gb(need)}")
        header_repo, local = args.repo, bool(args.local_dir)
        if args.local_dir:
            folder = find_local_copy(files, args.local_dir)
            if folder is None:
                die(f"could not find {Path(files[0]['path']).name} under {args.local_dir}")
            say(f"Using the existing copy in {folder} - nothing to download.")
            layout = {"primary_dir": str(folder),
                      "files": [{"path": f["path"], "size": f["size"], "dir": str(folder)} for f in files]}
            if any(not (folder / Path(f["path"]).name).exists() for f in files):
                say("  (still downloading - headers are read from the partial files)")
        else:
            say("Checking the target disks...")
            layout = choose_layout(files, args.disks or DEFAULT_DISKS, subdir, not args.no_disk_test)
            folder = Path(layout["primary_dir"])

    finish_plan(args.repo, args.quant, plan_args(args), files, layout, folder, header_repo, source)
    say(f"\nPlan saved to {STATE_FILE}  ({time.time() - t_start:.1f} s)")
    say("Next: hybrid bench-disk, then hybrid requant (optional) / hybrid serve" if local else "Next: hybrid download")


def find_hf_cli() -> str | None:
    """The Hugging Face CLI ('hf'), if installed: resumable, parallel, checksummed downloads."""
    names = ["hf.exe", "hf"] if IS_WIN else ["hf"]
    for n in names:
        p = shutil.which(n)
        if p:
            return p
    for n in names:                                   # pip --user / uv tool installs are often not on PATH
        cand = Path.home() / ".local" / "bin" / n
        if cand.exists():
            return str(cand)
    return None


def source_missing(src: dict) -> list[dict]:
    """Source files that are not on disk in full yet."""
    folder = Path(src["dir"])
    stale = set(src.get("stale") or [])         # same name, older commit: counts as missing
    out = []
    for f in src["files"]:
        try:
            if f["path"] not in stale and (folder / f["path"]).stat().st_size == f["size"]:
                continue
        except OSError:
            pass
        out.append(f)
    return out


def sha256_file(path: Path, progress=None) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb", buffering=0) as f:
        while True:
            b = f.read(16 * MiB)
            if not b:
                break
            h.update(b)
            if progress:
                progress(len(b))
            if STOP.is_set():
                raise Stopped()
    return h.hexdigest()


def verify_source(src: dict) -> None:
    """Every downloaded file against the hash Hugging Face lists for it: sha256 for the weight (LFS) files, the
    git blob hash for the small ones (config, chat template, tokenizer settings)."""
    import hashlib
    folder = Path(src["dir"])
    todo = [f for f in src["files"] if f.get("sha256")]
    small = [f for f in src["files"] if not f.get("sha256") and f.get("oid")]
    unlisted = [f["path"] for f in src["files"] if not f.get("sha256") and not f.get("oid")]
    total = sum(f["size"] for f in todo)
    say(f"Checking sha256 of {len(todo)} weight file(s), {gb(total)} (reads everything once)"
        + (f", and the git hash of {len(small)} small file(s)" if small else "") + "...")
    done, t0, last, lock = [0], time.time(), [0.0], threading.Lock()

    def progress(n: int) -> None:
        with lock:
            done[0] += n
            if time.time() - last[0] > 2:
                last[0] = time.time()
                rate = done[0] / max(time.time() - t0, 1e-6)
                print(f"\r  {done[0] / total * 100:5.1f}%  {rate / MiB:6.0f} MB/s  "
                      f"ETA {(total - done[0]) / max(rate, 1) / 60:4.0f} min ", end="", flush=True)

    def one(f):
        return f, sha256_file(folder / f["path"], progress)
    bad = []
    with cf.ThreadPoolExecutor(max_workers=2) as ex:
        for f, digest in map_stoppable(ex, one, todo):
            if digest != f["sha256"]:
                bad.append(f["path"])
    print()
    for f in small:                                     # not LFS: the listing's 'oid' is the git blob hash
        try:
            data = (folder / f["path"]).read_bytes()
        except OSError:
            data = None
        if data is None or hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() != f["oid"]:
            bad.append(f["path"])
    if unlisted:
        say(f"  NOTE: {len(unlisted)} small file(s) have no hash in this plan and were not checked "
            f"({', '.join(unlisted[:4])}{', ...' if len(unlisted) > 4 else ''}). Run 'hybrid plan' once, then "
            f"'hybrid download --verify' again.")
    if bad:
        die("these files do not match Hugging Face's checksum - delete them and run 'hybrid download' again:\n  "
            + "\n  ".join(bad))
    say("  all checksums match.")


def download_source(st: dict, args) -> None:
    """Download a safetensors repo: with the Hugging Face CLI when it is installed, else the built-in downloader."""
    src = st["source"]
    folder = Path(src["dir"])
    for f in src["files"]:                      # a plan saved by an older version may list anything
        if not plain_file_name(f["path"]) or abs_dir(folder / f["path"]).parent != abs_dir(folder):
            die(f"the plan lists a file name that does not stay inside {folder}: {f['path']!r}. Run: hybrid plan")
    todo = source_missing(src)
    copy = active_copy(st, src["repo"])
    if todo and (converted_files(src) or copy) and not args.force:
        say(f"The GGUF is already built in {copy[0] if copy else src['out_dir']}; the safetensors are not needed "
            f"any more.\n(To download them again anyway: hybrid download --force)")
        return
    if src.get("stale"):
        say(f"  removing {len(src['stale'])} file(s) that were downloaded from an older version of the repo")
        for n in src["stale"]:
            for p in (folder / n, folder / (n + ".part")):      # .part: the built-in downloader would resume it
                try:
                    p.unlink()
                except OSError:
                    pass
        src["stale"] = [n for n in src["stale"] if (folder / n).exists() or (folder / (n + ".part")).exists()]
        if src["stale"]:
            die(f"could not delete {folder / src['stale'][0]} (open in another program?)")
        save_state(st)
    if not todo:
        say(f"All {len(src['files'])} file(s) of {src['repo']} are already in {folder}.")
    else:
        need = sum(f["size"] for f in todo)
        rev = src.get("revision") or "main"
        hf = None if args.builtin else find_hf_cli()
        folder.mkdir(parents=True, exist_ok=True)
        stale = sorted((folder / ".cache" / "huggingface" / "download").glob("*.incomplete"))
        if hf and stale:
            # 'hf download' never reuses a partial file from an earlier run; after a hard kill they only take space.
            say(f"  removing {len(stale)} abandoned partial file(s) from an earlier run "
                f"({gb(sum(p.stat().st_size for p in stale))})")
            for p in stale:
                try:
                    p.unlink()
                except OSError:
                    pass
        free = path_free(folder) + sum(p.stat().st_size for f in todo for p in [folder / (f["path"] + ".part")]
                                       if p.exists())
        say(f"Downloading {len(todo)} file(s), {gb(need)}, from huggingface.co/{src['repo']} "
            f"(commit {rev[:8]}) to {folder}")
        if free < need:
            die(f"{folder} has {gb(max(free, 0))} of room for this download, which needs {gb(need)}")
        if hf:
            workers = args.parallel or 4
            say(f"  using the Hugging Face CLI, {workers} files at a time. Safe to stop and re-run: finished files\n"
                f"  are kept, files in flight start over (for byte-level resume: hybrid download --builtin).")
            run_hf_download(hf, src["repo"], rev, folder, todo, workers)
        else:
            if not args.builtin:
                say("  (Hugging Face CLI 'hf' not found; using the built-in downloader. "
                    "To get the CLI: pip install -U huggingface_hub)")
            workers = args.parallel or 8
            say(f"  built-in downloader, {workers} files at a time. Safe to stop and re-run; it resumes mid-file.")
            download_many([(hf_url(src["repo"], f["path"], rev), folder / f["path"], f["size"]) for f in todo],
                          workers)
        left = source_missing(src)
        if left:
            die(f"{len(left)} file(s) are still incomplete (first: {left[0]['path']}). Run 'hybrid download' again; "
                f"it resumes.")
        listed = {f["path"] for f in src["files"]}
        for f in todo:                          # a partial file of the built-in downloader that hf fetched in full
            if f["path"] + ".part" not in listed:
                try:
                    (folder / (f["path"] + ".part")).unlink()
                except OSError:
                    pass
    if args.verify:
        verify_source(src)
    say("\nDone. Next: hybrid convert" if not converted_files(src) else "\nDone.")


STOP = threading.Event()                         # set on Ctrl+C: downloads in flight stop at the next chunk


class Stopped(Exception):
    pass


class Fatal(Exception):
    """A download error that trying again cannot fix. download_many reports the first one and stops the rest."""


def map_stoppable(ex, fn, items):
    """ex.map() for the main thread, with short waits: on Windows a blocking wait is deaf to Ctrl+C and Ctrl+Break
    until it ends. Workers that loop check STOP so they end at their next block."""
    STOP.clear()
    futs = [ex.submit(fn, i) for i in items]
    try:
        for f in futs:
            while True:
                try:
                    yield f.result(timeout=0.5)
                    break
                except cf.TimeoutError:
                    if f.done():                        # the worker's own TimeoutError, not our short wait
                        raise
    finally:
        if not all(f.done() for f in futs):             # interrupted: stop what is running, drop what is queued
            STOP.set()
            for f in futs:
                f.cancel()


def download_many(jobs: list[tuple[str, Path, int]], workers: int) -> None:
    """The built-in downloader over several files. Ctrl+C also stops the files in flight (they resume later)."""
    STOP.clear()
    ex = cf.ThreadPoolExecutor(max_workers=max(1, workers))
    futs = [ex.submit(download_one, *j) for j in jobs]
    try:
        left = set(futs)
        while left:                             # short waits: a blocking wait is deaf to Ctrl+C on Windows
            done, left = cf.wait(left, timeout=0.5, return_when=cf.FIRST_EXCEPTION)
            for f in done:
                if f.exception() is not None:   # stop now, not when this file's turn in the list comes
                    raise f.exception()
    except BaseException as e:
        STOP.set()
        ex.shutdown(wait=False, cancel_futures=True)
        # The workers stop at their next chunk. On a slow or silent connection that chunk can take until the socket
        # times out (2 minutes), so they are not waited for: a .part file is a plain prefix and needs no cleanup.
        stuck = cf.wait([f for f in futs if not f.cancelled()], timeout=3).not_done
        if isinstance(e, (KeyboardInterrupt, Stopped)):
            msg, code = "stopped. Run 'hybrid download' again; it resumes mid-file.", 130
        elif isinstance(e, (Fatal, OSError)):
            msg, code = str(e), 1
        else:
            raise
        print()
        if stuck:
            print(f"\nERROR: {msg}", file=sys.stderr, flush=True)
            sys.stdout.flush()
            os._exit(code)
        die(msg, code)
    ex.shutdown(wait=True)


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
    if size == 0:                                # nothing to fetch, and no .part file to rename
        dest.write_bytes(b"")
        return
    tries = 0
    while have < size:
        try:
            with http(url, {"Range": f"bytes={have}-"}, timeout=120) as r, open(part, "ab") as out:
                t0, last, start = time.time(), 0.0, have
                while True:
                    if STOP.is_set():
                        raise Stopped()
                    chunk = r.read(1 * MiB)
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
        except Stopped:
            raise
        except Exception as e:
            tries += 1
            code = e.code if isinstance(e, urllib.error.HTTPError) else None
            if code in (401, 403) or getattr(e, "errno", None) == errno.ENOSPC:
                raise Fatal(f"download of {dest.name} failed: {hf_error_hint(e)}")
            if code in (404, 410, 416):
                raise Fatal(f"download of {dest.name} failed: {e}. The repo is not as planned any more. "
                            f"Run: hybrid plan")
            if tries > 20:
                raise Fatal(f"download of {dest.name} keeps failing: {hf_error_hint(e)}")
            if STOP.is_set():
                raise Stopped()
            say(f"\n  connection dropped ({e}); resuming in {min(60, 5 * tries)} s...")
            if STOP.wait(min(60, 5 * tries)):
                raise Stopped()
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


def run_hf_download(hf: str, repo: str, rev: str, folder: Path, files: list[dict], workers: int) -> None:
    """'hf download' keeps every finished file and restarts the ones that were in flight (it has no byte-level
    resume), so a non-zero exit is simply retried: a dropped connection on a multi-hour download is normal.
    The caller re-checks every file's size afterwards; exit code 0 alone is not proof."""
    names = [f["path"].replace("[", "[[]") for f in files]      # hf matches the names as fnmatch patterns
    if len(names) == 1:
        # hf treats a lone file name as a single-file download, which reports success from a stale local copy
        # when the Hub is unreachable; a second, already complete name keeps it on the checked snapshot path.
        names.append("config.json")
    cmd = [hf, "download", repo, *names, "--revision", rev, "--local-dir", str(folder),
           "--max-workers", str(max(1, workers)), "--format", "human"]
    say(f"  {Path(hf).name} download {repo} <{len(files)} files> --revision {rev[:8]} --local-dir {folder} "
        f"--max-workers {max(1, workers)}")
    env = dict(os.environ, HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DOWNLOAD_TIMEOUT="60")
    for attempt in range(1, 9):
        r = subprocess.Popen(cmd, env=env)
        try:
            while True:
                try:
                    r.wait(timeout=0.5)         # short waits: a blocking wait is deaf to Ctrl+C on Windows
                    break
                except subprocess.TimeoutExpired:
                    pass
        except KeyboardInterrupt:
            try:
                r.wait(timeout=5)               # hf got the same Ctrl+C; give it a moment to stop by itself
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                kill_tree(r)                    # without Xet transfers hf first finishes every file in flight
            die("stopped. Run 'hybrid download' again to continue; finished files are kept.", 130)
        if r.returncode == 0:
            return
        if r.returncode == 2:
            die("this 'hf' does not accept the options used here (needs huggingface_hub 1.0 or newer). "
                "Update it with 'hf update', or use: hybrid download --builtin")
        wait = min(300, 20 * attempt)
        say(f"\n  hf download stopped (exit {r.returncode}); retry {attempt} of 8 in {wait} s...")
        time.sleep(wait)
    die("hf download keeps failing. Check the connection and run 'hybrid download' again, "
        "or use the built-in downloader, which resumes mid-file: hybrid download --builtin")


def cmd_download(args) -> None:
    if load_state().get("source"):
        download_source(load_state(), args)
        return
    st = need_state(("layout",))
    files = st["layout"]["files"]
    args.parallel = args.parallel or 2
    say(f"Downloading {len(files)} file(s), {gb(sum(f['size'] for f in files))} total, "
        f"{args.parallel} at a time. Safe to stop and re-run; it resumes.")
    download_many([(hf_url(st["repo"], f["path"]), Path(f["dir"]) / Path(f["path"]).name, f["size"])
                   for f in files], args.parallel)
    failed = link_shards(st)
    if failed:
        say("\nShards are split across disks, and Windows refused to create the links.\n"
            "Turn on Settings > System > For developers > Developer Mode (or run this window as\n"
            "administrator) and then run:  hybrid link")
    else:
        say("\nDone. Next: hybrid bench-disk, then hybrid requant (optional) / hybrid serve")


def cmd_link(args) -> None:
    st = need_state(("layout",))
    failed = link_shards(st)
    if failed:
        die("could not create links (needs Developer Mode or an administrator window):\n  " + "\n  ".join(failed))
    say("Links in place.")


def model_paths(st: dict) -> list[Path]:
    return [Path(st["layout"]["primary_dir"]) / Path(f["path"]).name for f in st["layout"]["files"]]


def first_shard(st: dict) -> Path:
    return model_paths(st)[0]


def check_complete(st: dict) -> None:
    for f, p in zip(st["layout"]["files"], model_paths(st)):
        have = p.stat().st_size if p.exists() else 0
        if have != f["size"]:
            die(f"{p.name} is {gb(have)} of {gb(f['size'])} - still downloading? Try again when it finishes.")


def cmd_bench_disk(args) -> None:
    """Two read patterns over the model files:
       large 32 MB reads (best case) and 64 KB reads from many threads at once - the pattern
       llama.cpp's mmap page faults produce (LLM in a flash: small reads need deep queues)."""
    st = need_state(("layout",))
    paths = [p for p in model_paths(st) if p.exists()] or \
            [p for f in st["layout"]["files"] for p in [Path(f["dir"]) / Path(f["path"]).name] if p.exists()]
    if not paths:
        die("model files not downloaded yet")
    sizes = {p: p.stat().st_size for p in paths}

    def run(block: int, threads: int, total: int) -> float:
        per = total // threads
        def worker(_):
            got = 0
            fs = {p: open(p, "rb", buffering=0) for p in paths}
            try:
                while got < per and not STOP.is_set():
                    p = random.choice(paths)
                    f = fs[p]
                    f.seek(random.randrange(0, max(1, sizes[p] - block)) // 4096 * 4096)
                    got += len(f.read(block))
            finally:
                for f in fs.values():
                    f.close()
            return got
        t0 = time.perf_counter()
        with cf.ThreadPoolExecutor(threads) as ex:
            n = sum(map_stoppable(ex, worker, range(threads)))
        return n / (time.perf_counter() - t0)

    big = run(32 * MiB, 4, args.mb * MiB)
    say(f"  32 MB reads, 4 threads      : {big / 1e9:5.2f} GB/s   (best case: whole-expert reads)")
    fault = run(64 * 1024, args.threads, args.mb * MiB // 4)
    say(f"  64 KB reads, {args.threads:2d} threads    : {fault / 1e9:5.2f} GB/s   (what mmap page faults look like)")
    say("  Repeat runs can be inflated by the page cache; the first run is the honest one.")
    st.setdefault("measured", {}).update({"disk_read": big, "disk_read_fault": fault})
    st.setdefault("plan_opts", {})["disk_bw"] = fault
    if "tensors" in st:
        st["plan"] = plan_from_state(st)
        say(f"  updated estimate: ~{st['plan']['estimate']['tok_s']:.2f} tokens/s")
    save_state(st)


# --------------------------------------------------------------------------- commands: model rewriting

def replan_from_folder(st: dict, folder: Path, files: list[Path]) -> None:
    """Point the state at a new set of local GGUF shards and re-plan."""
    fl = [{"path": p.name, "size": p.stat().st_size} for p in files]
    headers = read_headers(fl, None, folder)
    meta, tensors, shards = flatten_headers(headers, fl)
    st["layout"] = {"primary_dir": str(folder), "files": [dict(f, dir=str(folder)) for f in fl]}
    st["tensors"], st["shards"] = tensors, shards
    st["meta_keys"] = {k: v for k, v in meta.items() if isinstance(v, (int, float, str)) and not k.startswith("tokenizer.")}
    st["plan"] = plan_from_state(st)
    save_state(st)
    print_plan(st["plan"])


def cmd_requant(args) -> None:
    """QuantMoE-Bench-style mixed precision: 8-bit (or 6-bit) attention / shared expert / dense
    weights, routed experts copied byte-for-byte (same type -> llama-quantize doesn't touch them)."""
    st = need_state()
    check_complete(st)
    q = find_tool("quantize")
    if not q:
        die("llama-quantize not found - run: hybrid install-llama")
    h = llama_help(q, "quantize")
    if h and "--tensor-type" not in h:
        die("this llama-quantize has no --tensor-type option; update llama.cpp (hybrid install-llama)")
    exp_types = sorted({GGML_TYPES.get(t["type"], ("?",))[0] for t in st["tensors"] if ROUTED_RE.search(t["name"])})
    if len(exp_types) != 1 or exp_types[0] == "?":
        die(f"unexpected expert tensor types {exp_types}")
    out_dir = Path(args.out or (Path(st["layout"]["primary_dir"]).parent / (Path(st["layout"]["primary_dir"]).name + f"-{args.type}dense")))
    need = sum(f["size"] for f in st["layout"]["files"]) - st["plan"].get("bf16_hot_bytes", 0) // 2
    free = disk_free(str(out_dir.drive or out_dir.anchor)) or 0
    say(f"Writing a copy with {args.type} dense weights to {out_dir} (~{gb(need)}, {gb(free)} free there)")
    if free < need + 5 * GiB:
        die(f"not enough space on {out_dir.drive}; pick another drive with --out")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / (Path(st["layout"]["files"][0]["path"]).name.split("-00001-of-")[0] + f"-{args.type}dense.gguf")
    cmd = tool_cmd(q, "quantize") + [
        "--allow-requantize", "--keep-split",
        "--tensor-type", f"_exps={exp_types[0]}",             # experts: same type -> copied as-is
        "--tensor-type", "ffn_post_exp_norm=f32",            # per-expert norms stay exact
        "--tensor-type", "ffn_gate_inp=f32",                 # router stays exact
        "--token-embedding-type", args.type, "--output-tensor-type", args.type,
        str(first_shard(st)), str(out), args.type.upper(), str(cpu_topology()["physical"]),
    ]
    say("  " + " ".join(cmd))
    if args.dry_run:
        return
    t0 = time.time()
    src_dir = first_shard(st).parent
    r = subprocess.run(cmd)
    if r.returncode != 0:
        die(f"llama-quantize failed (exit {r.returncode})")
    produced = sorted(p for p in out_dir.glob("*.gguf"))
    if not produced:
        die("llama-quantize finished but wrote no .gguf files")
    say(f"Done in {(time.time() - t0) / 60:.0f} min. Switching the plan to the new files:")
    replan_from_folder(st, out_dir, produced)
    say(f"\nThe original files are untouched in {src_dir}; delete them yourself once this works.")


# --------------------------------------------------------------------------- safetensors -> GGUF (convert)

# llama.cpp's convert_hf_to_gguf.py and what it imports. Fetched for the same tag as the installed binaries, so
# the converter and the loader agree on the architecture.
CONVERTER_FILES_RE = re.compile(r"^(convert_hf_to_gguf\.py|conversion/.+\.py|gguf-py/gguf/[^/]+\.py)$")
# Tested end to end with llama.cpp b12939 on Python 3.10 and 3.14 (Windows). llama.cpp's own requirements file
# pins protobuf < 5, which cannot load the sentencepiece model reader the Ergo converter imports.
CONVERTER_PKGS = ["torch==2.11.0", "numpy~=2.2.6; python_version < '3.14'", "numpy~=2.5.4; python_version >= '3.14'",
                  "transformers==4.57.6", "sentencepiece==0.2.3", "protobuf==7.37.0", "pyyaml>=5.1", "tqdm>=4.27",
                  "requests>=2.25"]
TORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"
CONVERT_OK_LINE = "Model successfully exported"


def llama_tag() -> str | None:
    """Release tag (bNNNNN) of the installed llama.cpp: its folder name, else what the binary reports."""
    exe = find_llama_server()
    if not exe:
        return None
    for part in reversed(exe.parts):
        if re.fullmatch(r"b\d{3,6}", part):
            return part
    try:
        r = subprocess.run(server_cmd(exe) + ["--version"], capture_output=True, text=True, timeout=60,
                           encoding="utf-8", errors="replace")
        m = re.search(r"(?:version|build)\D{0,3}(\d{3,6})\b", r.stdout + r.stderr)
        return f"b{m.group(1)}" if m else None
    except Exception:
        return None


def ensure_converter(tag: str) -> Path:
    """Download llama.cpp's converter sources for one release tag (about 150 small files) and verify them."""
    dest = CONVERT_DIR / f"llama.cpp-{tag}"
    if (dest / "FETCHED.json").exists() and (dest / "convert_hf_to_gguf.py").exists():
        return dest
    import hashlib
    say(f"Fetching llama.cpp's converter for {tag} from GitHub...")
    try:
        tree = http_json(f"https://api.github.com/repos/ggml-org/llama.cpp/git/trees/{tag}?recursive=1")
    except Exception as e:
        die(f"could not list the llama.cpp sources for {tag} on GitHub: {e}")
    wanted = [e for e in tree.get("tree", []) if e.get("type") == "blob" and CONVERTER_FILES_RE.match(e.get("path", ""))]
    if not any(e["path"] == "convert_hf_to_gguf.py" for e in wanted):
        die(f"llama.cpp {tag} has no convert_hf_to_gguf.py - pass a newer tag with --llama-tag")
    tmp = dest.with_name(dest.name + ".part")
    shutil.rmtree(tmp, ignore_errors=True)

    def one(e) -> None:
        url = f"https://raw.githubusercontent.com/ggml-org/llama.cpp/{tag}/{urllib.parse.quote(e['path'])}"
        for attempt in range(4):
            try:
                with http(url, timeout=120) as r:
                    data = r.read()
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2 * (attempt + 1))
        if hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() != e["sha"]:
            raise IOError(f"{e['path']} does not match its git hash")
        p = tmp / e["path"]
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    try:
        with cf.ThreadPoolExecutor(max_workers=8) as ex:
            list(ex.map(one, wanted))
    except Exception as e:
        shutil.rmtree(tmp, ignore_errors=True)
        die(f"could not download the converter: {e}")
    (tmp / "FETCHED.json").write_text(json.dumps({"tag": tag, "files": len(wanted)}), encoding="utf-8")
    shutil.rmtree(dest, ignore_errors=True)
    os.replace(tmp, dest)
    say(f"  {len(wanted)} files -> {dest}")
    return dest


def venv_python(venv: Path) -> Path:
    return venv / ("Scripts" if IS_WIN else "bin") / ("python.exe" if IS_WIN else "python")


def pick_base_python(wanted: str | None) -> list[str]:
    """A 64-bit Python 3.10-3.14 to build the converter's environment from (PyTorch 2.11 has wheels for those)."""
    cands = [[wanted]] if wanted else []
    cands.append([sys.executable])
    if IS_WIN and shutil.which("py"):
        cands += [["py", f"-3.{m}"] for m in (14, 13, 12, 11, 10)]
    else:
        cands += [[f"python3.{m}"] for m in (14, 13, 12, 11, 10)]
    probe = "import sys; print(sys.version_info[0], sys.version_info[1], int(sys.maxsize > 2**32))"
    for c in cands:
        try:
            r = subprocess.run(c + ["-c", probe], capture_output=True, text=True, timeout=60)
            major, minor, is64 = (int(x) for x in r.stdout.split())
        except Exception:
            continue
        if r.returncode == 0 and major == 3 and 10 <= minor <= 14 and is64:
            return c
        if wanted and c == [wanted]:
            die(f"{wanted} is Python {major}.{minor}; the converter needs 64-bit Python 3.10 to 3.14")
    die("the converter needs 64-bit Python 3.10 to 3.14. Install one (winget install Python.Python.3.13) "
        "or point at one with: hybrid convert --python C:\\path\\to\\python.exe")


def ensure_convert_env(wanted_python: str | None) -> Path:
    """A private virtual environment with the converter's Python packages (CPU PyTorch; no GPU needed)."""
    venv = CONVERT_DIR / "venv"
    py = venv_python(venv)
    stamp = venv / "hybrid-ready.json"
    want = {"packages": CONVERTER_PKGS}
    try:
        if py.exists() and json.loads(stamp.read_text(encoding="utf-8")) == want and not wanted_python:
            return py
    except (OSError, ValueError):
        pass
    base = pick_base_python(wanted_python)
    say(f"Setting up the converter's Python environment in {venv}\n"
        f"  (CPU PyTorch and friends, about 0.8 GB, a few minutes; done once)...")
    shutil.rmtree(venv, ignore_errors=True)
    venv.parent.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "PIP_REQUIRE_VIRTUALENV")}
    steps = [base + ["-m", "venv", str(venv)],
             [str(py), "-m", "pip", "install", "--disable-pip-version-check", "--no-input",
              "--extra-index-url", TORCH_CPU_INDEX, *CONVERTER_PKGS]]
    for cmd in steps:
        r = subprocess.run(cmd, env=env)
        if r.returncode != 0:
            die(f"setting up the converter environment failed (exit {r.returncode}): {' '.join(cmd[:4])} ...")
    stamp.write_text(json.dumps(want), encoding="utf-8")
    return py


def safetensors_span(path: Path) -> int:
    """The size a safetensors file must have according to its own header: 8 + header + the last tensor's end."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n > 512 * MiB:
            raise ValueError("header length is implausible")
        header = json.loads(f.read(n).decode("utf-8"))
    end = max((v["data_offsets"][1] for k, v in header.items() if k != "__metadata__"), default=0)
    return 8 + n + end


def preflight_source(src: dict) -> Path:
    """Everything the converter needs is on disk and whole. The converter itself does not notice a truncated
    shard until it is hours into writing, and silently writes wrong tokenizer settings if a side file is missing."""
    folder = Path(src["dir"])
    need_ascii_source(folder, src["files"], "Rename or move the folder (on the same disk that takes a second), "
                      "then run: hybrid plan --source-dir <new folder>")
    missing = source_missing(src)
    if missing:
        die(f"{len(missing)} of {len(src['files'])} file(s) are not downloaded yet "
            f"({gb(sum(f['size'] for f in missing))}; first: {missing[0]['path']}). Run: hybrid download")
    if not (folder / "config.json").exists():
        die(f"{folder} has no config.json")
    code = sorted(p.name for p in folder.iterdir() if p.suffix.lower() in (".py", ".pyc", ".pyd", ".pyw"))
    if code:
        die(f"{folder} contains Python files ({', '.join(code[:5])}). llama.cpp's converter can be made to run code "
            f"that sits next to a model, and this launcher never downloads such files. Remove them from the folder "
            f"before converting.")
    shards = sorted(p for p in folder.glob("*.safetensors"))
    index = folder / "model.safetensors.index.json"
    if index.exists():
        named = set(json.loads(index.read_text(encoding="utf-8")).get("weight_map", {}).values())
        gone = sorted(n for n in named if not (folder / n).exists())
        if gone:
            die(f"{index.name} names shards that are not in {folder}: {', '.join(gone[:5])}")
    elif len(shards) > 1:
        die(f"{folder} has {len(shards)} shards but no model.safetensors.index.json; without it the converter "
            f"cannot tell whether a shard is missing")
    bad = []
    for p in shards:
        try:
            if safetensors_span(p) != p.stat().st_size:
                bad.append(p.name)
        except Exception:
            bad.append(p.name)
    if bad:
        die("these shards are damaged or cut short - delete them and run 'hybrid download' again:\n  "
            + "\n  ".join(bad))
    for name, effect in (("tokenizer.json", "special token ids (end-of-sequence) come out wrong"),
                         ("tokenizer_config.json", "special token settings come out wrong"),
                         ("chat_template.jinja", "the GGUF may get no chat template")):
        if not (folder / name).exists():
            say(f"  NOTE: {name} is not in the repo; {effect} unless config files cover it.")
    return folder


def kill_tree(proc: subprocess.Popen) -> None:
    """A venv's python.exe on Windows is a stub that starts the real interpreter as a child: kill both."""
    if proc.poll() is not None:
        return
    if IS_WIN:
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
    else:
        proc.kill()
    try:
        proc.wait(30)
    except subprocess.TimeoutExpired:
        pass


def run_converter(base: list[str], env: dict, staging: Path) -> list[Path]:
    """Run convert_hf_to_gguf.py: once with --dry-run to learn which files it will write and how big they are,
    then for real. Returns the files written. The converter cannot resume; an interrupted run starts over."""
    say("Asking the converter what it will write (indexes every shard, a few seconds)...")
    r = subprocess.run(base + ["--dry-run"], capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    if r.returncode != 0:
        say("\n".join((r.stderr or r.stdout).strip().splitlines()[-25:]))
        die(f"the converter rejected the model (exit {r.returncode}); see the lines above")
    planned = [Path(line.strip()) for line in r.stdout.splitlines() if line.strip().lower().endswith(".gguf")]
    if not planned:
        die("the converter did not say which files it would write; its output was:\n" + (r.stderr or r.stdout)[-2000:])
    unit = {"K": 1e3, "M": 1e6, "G": 1e9, "T": 1e12}
    total = sum(float(a) * unit[b] for a, b in re.findall(r"total_size = ([\d.]+)([KMGT])", r.stderr + r.stdout))
    say(f"  {len(planned)} file(s)" + (f", about {total / 1e9:,.0f} GB" if total else "") + f": {planned[0].name}"
        + (f" ... {planned[-1].name}" if len(planned) > 1 else ""))
    free = path_free(staging)
    if total and free < total + 2 * GiB:
        die(f"{staging} has {gb(free)} free; the GGUF needs about {gb(total)}")

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log = LOG_DIR / f"convert-{time.strftime('%Y%m%d-%H%M%S')}.log"
    say(f"Converting (log: {log}). This cannot be paused: if it stops, it starts over.")
    proc = subprocess.Popen(base, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
    tail: list[str] = []
    ok = [False]

    def pump() -> None:                      # tqdm separates its updates with \r, log lines end in \n
        buf = b""
        with open(log, "w", encoding="utf-8") as lf:
            while True:
                chunk = proc.stdout.read1(65536)
                if not chunk:
                    break
                buf += chunk
                parts = re.split(rb"[\r\n]+", buf)
                buf = parts.pop()
                for raw in parts:
                    line = raw.decode("utf-8", "replace").replace("\x1b[A", "").rstrip()
                    if not line or re.match(r"\s*(Writing|Shard \(\d+/\d+\)):", line):
                        continue                               # progress bars: shown from the file sizes instead
                    if CONVERT_OK_LINE in line:
                        ok[0] = True
                    lf.write(line + "\n")
                    lf.flush()
                    tail.append(line)
                    del tail[:-60]
    def give_up(msg: str, code: int = 1, removed: str = "") -> None:
        shutil.rmtree(staging, ignore_errors=True)      # the converter cannot resume: partial files are useless
        if staging.exists():
            die(f"{msg}\n(Could not remove {staging}: a file in it is still open in another program. Delete that "
                f"folder by hand.)", code)
        die(msg + removed, code)
    th = threading.Thread(target=pump, daemon=True)
    th.start()
    t0, shown = time.time(), 0.0
    try:
        while proc.poll() is None:
            time.sleep(1)
            if time.time() - shown < 5:
                continue
            shown = time.time()
            done = sum(p.stat().st_size for p in planned if p.exists())
            rate = done / max(shown - t0, 1e-6)
            if total:
                eta = f"{(total - done) / rate / 60:4.0f} min" if rate > 1e6 else "   ?"
                print(f"\r  {min(done / total, 1) * 100:5.1f}%  {done / 1e9:7.1f} of {total / 1e9:,.1f} GB  "
                      f"{rate / 1e6:6.0f} MB/s  ETA {eta} ", end="", flush=True)
            else:
                print(f"\r  {done / 1e9:7.1f} GB written  {rate / 1e6:6.0f} MB/s ", end="", flush=True)
    except KeyboardInterrupt:
        kill_tree(proc)
        print()
        give_up("stopped.", 130, " The unfinished files were removed; the GGUF folder itself was not touched.")
    th.join(timeout=30)
    print()
    if proc.returncode != 0 or not ok[0]:
        say("\n".join(tail[-25:]))
        hint = ""
        if any("Not enough memory resources" in line or "WinError 8" in line for line in tail):
            hint = ("\n'Not enough memory resources' from the converter usually means a safetensors shard is cut "
                    "short or the disk went away, not that RAM ran out. Check with: hybrid download --verify")
        give_up(f"the conversion failed (exit {proc.returncode}). Full log: {log}{hint}")
    absent = [p.name for p in planned if not p.exists()]
    if absent:
        give_up(f"the converter reported success but did not write: {', '.join(absent)}")
    say(f"  written in {(time.time() - t0) / 60:.0f} min")
    return planned


def check_converted(paths: list[Path], src_dir: Path) -> dict:
    """Read every new shard's header back: sizes add up, the split is whole, the tokenizer settings made it in."""
    headers = [read_local_header(p) for p in paths]
    for p, h in zip(paths, headers):
        end = h["data_start"] + max((t["offset"] + t["nbytes"] for t in h["tensors"]), default=0)
        size = p.stat().st_size
        if not end <= size <= end + h["align"]:
            die(f"{p.name} is {size:,} bytes but its tensor table needs {end:,}: the file is not whole")
    meta = headers[0]["meta"]
    n_tensors = sum(len(h["tensors"]) for h in headers)
    if meta.get("split.count") not in (None, 0, len(paths)):
        die(f"the GGUF says it has {meta.get('split.count')} parts, but {len(paths)} were written")
    if meta.get("split.tensors.count") not in (None, 0, n_tensors):
        die(f"the GGUF says it has {meta.get('split.tensors.count')} tensors, but the parts hold {n_tensors}")
    template = src_dir / "chat_template.jinja"
    if template.exists():
        got = meta.get("tokenizer.chat_template")
        if not got:
            die("the GGUF has no chat template although the repo has chat_template.jinja")
        if got.strip() != template.read_text(encoding="utf-8").strip():
            say("  NOTE: the chat template in the GGUF is not the repo's chat_template.jinja word for word.")
    kinds = defaultdict(int)
    for h in headers:
        for t in h["tensors"]:
            kinds[GGML_TYPES.get(t["type"], (f"type{t['type']}",))[0]] += 1
    say(f"  check passed: {len(paths)} file(s), {n_tensors} tensors "
        f"({', '.join(f'{n} {k}' for k, n in sorted(kinds.items(), key=lambda kv: -kv[1]))}), "
        f"architecture '{meta.get('general.architecture')}', "
        f"end-of-sequence token {meta.get('tokenizer.ggml.eos_token_id')}, chat template "
        f"{'present' if meta.get('tokenizer.chat_template') else 'absent'}")
    return meta


def staging_done(staging: Path, job: dict) -> list[Path]:
    """The files of a conversion that finished and passed its check but was not moved into place."""
    try:
        done = json.loads((staging / CONVERT_DONE).read_text(encoding="utf-8"))
        if done.get("job") != job or not done["files"]:
            return []
        if all(plain_file_name(n) and (staging / n).stat().st_size == size for n, size in done["files"]):
            return [staging / n for n, _size in done["files"]]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    return []


class NoInterrupt:
    """Ctrl+C / Ctrl+Break are held off while a few renames and the bookkeeping for them must stay together."""
    def __enter__(self):
        sigs = [s for s in (signal.SIGINT, getattr(signal, "SIGBREAK", None)) if s is not None]
        self.old = {s: signal.signal(s, signal.SIG_IGN) for s in sigs}

    def __exit__(self, *exc):
        for s, h in self.old.items():
            if h is not None:
                signal.signal(s, h)


def staging_job(staging: Path) -> dict | None:
    """The options a finished, checked conversion in the staging folder was made with, whatever they were
    (None: nothing whole is waiting there)."""
    try:
        done = json.loads((staging / CONVERT_DONE).read_text(encoding="utf-8"))
        if isinstance(done["job"], dict) and done["files"] and all(
                plain_file_name(n) and (staging / n).stat().st_size == size for n, size in done["files"]):
            return done["job"]
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
        pass
    return None


def job_command(job: dict) -> str:
    """The 'hybrid convert' command that asks for exactly the conversion a DONE.json describes."""
    return (f"hybrid convert --force --llama-tag {job.get('llama_tag')} --outtype {job.get('outtype')} "
            f"--split-max-size {job.get('split_max_size')} --model-name \"{job.get('model_name')}\"")


def swap_in(written: list[Path], out_dir: Path, previous: list[Path],
            staging: Path) -> tuple[list[Path], list[Path]]:
    """Put the new shards in place and move the previous build's aside (<name>.old), all or nothing: if any file
    cannot be moved (open in another program), everything goes back to how it was. Returns the new files and the
    backups; the caller deletes the backups once the state is saved."""
    final = [out_dir / p.name for p in written]
    olds = [p for p in dict.fromkeys(final + previous) if p.exists()]
    aside, placed = [], []
    try:
        for p in olds:
            bak = p.with_name(p.name + ".old")
            os.replace(p, bak)
            aside.append((bak, p))
        for p, dst in zip(written, final):              # same disk: a rename, not a copy
            os.replace(p, dst)
            placed.append((dst, p))
    except OSError as e:
        for dst, p in reversed(placed):
            os.replace(dst, p)
        for bak, p in reversed(aside):
            os.replace(bak, p)
        die(f"could not put the new GGUF in place: {e}\nAnother program probably has the old GGUF open (hybrid "
            f"serve, compare, bench-disk?). Nothing was changed in {out_dir}; the new files are complete and kept in "
            f"{staging}.\nClose that program and run the same 'hybrid convert' command again: it only moves them.")
    return final, [bak for bak, _p in aside]


def plan_converted(st: dict, src: dict) -> None:
    """GPU / RAM / SSD plan for the GGUF 'hybrid convert' built."""
    out_dir, src_dir = Path(src["out_dir"]), Path(src["dir"])
    files = [dict(o) for o in src["outputs"]]
    layout = {"primary_dir": str(out_dir), "files": [dict(f, dir=str(out_dir)) for f in files]}
    pa = st.get("plan_args") or {"ctx": st.get("ctx", 16384), "kv": "auto", "ub": 2048,
                                 "reserve_gb": st.get("reserve_gb", 1.0), "disk_read_gbps": 3.0}
    say("\nPlanning GPU / RAM / SSD placement for the new GGUF:")
    finish_plan(st["repo"], st.get("quant") or "GGUF", pa, files, layout, out_dir, None, src)
    say(f"\nDone: {gb(sum(f['size'] for f in files))} in {out_dir}.")
    try:
        shards = sorted(src_dir.glob("*.safetensors"))
        if shards:
            say(f"The {len(shards)} .safetensors file(s) in {src_dir} ({gb(sum(p.stat().st_size for p in shards))}) "
                f"are no longer needed; delete them once the model runs.")
    except OSError:
        pass
    say("Next: hybrid bench-disk, then hybrid requant (optional) / hybrid serve")


def cmd_convert(args) -> None:
    """Build the GGUF from a downloaded safetensors repo with llama.cpp's own converter. Quantized expert
    weights (MXFP4) are repacked bit for bit, 16-bit weights stay 16-bit: nothing is re-quantized."""
    st = load_state()
    src = st.get("source")
    if not src:
        die("the planned model already is a GGUF (or there is no plan). 'hybrid convert' is for repos that ship "
            "safetensors: hybrid plan --repo <owner/name>")
    out_dir = Path(src["out_dir"])
    staging = out_dir / ".converting"
    if converted_files(src) and not args.force:
        say(f"Already converted: {len(src['outputs'])} file(s) in {out_dir}. (To rebuild: hybrid convert --force)")
        waiting = staging_job(staging)
        if waiting is not None:
            say(f"  NOTE: {staging} holds a finished rebuild that was not moved into place. To use it, run:\n"
                f"    {job_command(waiting)}\n  To drop it, delete that folder.")
        elif staging.exists():
            say(f"  NOTE: {staging} holds {gb(folder_bytes(staging))} left over from a stopped conversion; delete "
                f"that folder unless a conversion is running right now.")
        stale = sorted(out_dir.glob("*.gguf.old"))
        if stale:                                       # the process was killed while it removed a replaced build
            say(f"  NOTE: {out_dir} holds {len(stale)} *.gguf.old file(s) ({gb(sum(p.stat().st_size for p in stale))}): "
                f"backups of a build that was replaced. They are not used; delete them.")
        if any(k not in st for k in ("plan", "tensors", "shards")) and not args.dry_run:
            plan_converted(st, src)                     # an earlier run stopped between converting and planning
        return
    copy = None if args.force else active_copy(st, src["repo"])
    if copy:
        say(f"The plan already runs from a requantized / pruned copy in {copy[0]}; there is nothing to convert.\n"
            f"(To build the GGUF from the safetensors again: hybrid convert --force)")
        return
    foreign = foreign_gguf(out_dir, src["repo"], [o["path"] for o in src.get("outputs") or []])
    if foreign:
        die(f"{out_dir} already holds GGUF files that 'hybrid convert' did not write there ({foreign[0]}"
            f"{', ...' if len(foreign) > 1 else ''}); converting into it would overwrite or mix with them.\n"
            f"Name another folder for the new GGUF: hybrid plan --repo {src['repo']} --out-dir <folder>")
    if folders_overlap(src["dir"], out_dir):
        die(f"the safetensors folder ({src['dir']}) and the GGUF folder ({out_dir}) must be two separate folders. "
            f"Run: hybrid plan --out-dir <folder>")
    src_dir = preflight_source(src)
    tag = args.llama_tag or llama_tag()
    if not tag:
        die("llama.cpp is not installed, so there is no version to match the converter to. Run: hybrid install-llama")
    conv = ensure_converter(tag)
    py = ensure_convert_env(args.python)

    config = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    method = str((config.get("quantization_config") or {}).get("quant_method") or "")
    outtype = args.outtype or ("bf16" if (config.get("torch_dtype") or config.get("dtype")) == "bfloat16" else "auto")
    # The name says what the weights are. When neither the repo nor --outtype says, the converter fills it in.
    label = (method or (outtype if outtype != "auto" else "{ftype}")).upper()
    stem = f"{src['name']}-{label}"
    model_name = args.model_name or src["name"].replace("-", " ")
    job = {"llama_tag": tag, "outtype": outtype, "split_max_size": args.split_max_size, "stem": stem,
           "model_name": model_name, "revision": src.get("revision")}
    base = [str(py), "-X", "utf8", "-s", str(conv / "convert_hf_to_gguf.py"), str(src_dir),
            "--outtype", outtype, "--split-max-size", args.split_max_size,
            "--outfile", str(staging / f"{stem}.gguf"), "--model-name", model_name]
    # The converter must find its own 'conversion' and 'gguf-py' folders and must not go online or see the token.
    drop = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "NO_LOCAL_GGUF", "PYTHONSAFEPATH", "PYTHONPATH", "PYTHONHOME")
    env = {k: v for k, v in os.environ.items() if k.upper() not in drop}
    env.update(PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONIOENCODING="utf-8")
    say(f"Converting {src_dir} -> {out_dir}  (llama.cpp {tag} converter, "
        + (f"--outtype {outtype})" if "{" in label else f"weights kept as {label} / {outtype})"))
    say("  " + " ".join(f'"{c}"' if " " in c else c for c in base))
    ram = detect_ram()
    if ram and ram < 24 * GiB:
        say(f"  NOTE: the converter peaks around 15-18 GB of RAM for a model like Ergo; this PC has {gb(ram)}.")
    if args.dry_run:                                    # touches nothing on disk
        r = subprocess.run(base + ["--dry-run"], capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
        if r.returncode != 0:
            say("\n".join((r.stderr or r.stdout).strip().splitlines()[-25:]))
            die(f"the converter rejected the model (exit {r.returncode})")
        say("Dry run OK. It would write:")
        for line in r.stdout.splitlines():
            if line.strip().lower().endswith(".gguf"):
                say(f"  {out_dir / Path(line.strip()).name}")
        return

    written = staging_done(staging, job)
    if written:
        say(f"A finished conversion is waiting in {staging}: moving it into place (nothing is converted again).")
    else:
        waiting = staging_job(staging)
        if waiting is not None:                         # finished and checked, but made with other options
            diff = ", ".join(f"{k}: {waiting.get(k)!r} there, {job.get(k)!r} now"
                             for k in sorted(set(waiting) | set(job)) if waiting.get(k) != job.get(k))
            if {k for k in set(waiting) | set(job) if waiting.get(k) != job.get(k)} <= {
                    "llama_tag", "outtype", "split_max_size", "model_name"}:
                how = f"To use it (it is only moved into place), run:\n  {job_command(waiting)}\n"
            else:
                how = "It was made from another version of the model, so this plan cannot use it.\n"
            die(f"{staging} holds a finished conversion that was made with other settings ({diff}).\n{how}"
                f"To convert again with this command's settings instead, delete that folder first.")
        shutil.rmtree(staging, ignore_errors=True)
        if staging.exists():
            die(f"could not clear {staging} - is another conversion still running? (If not, a stuck python.exe "
                f"from a stopped conversion still has the files open: end it in Task Manager.)")
        staging.mkdir(parents=True, exist_ok=True)
        written = run_converter(base, env, staging)
        check_converted(written, src_dir)
        (staging / CONVERT_DONE).write_text(
            json.dumps({"job": job, "files": [[p.name, p.stat().st_size] for p in written]}), encoding="utf-8")
    # plan.json forgets a build as soon as one of its files is gone ('hybrid plan' then drops 'outputs'); the
    # record in the folder still lists it, and those leftovers must go with this swap too.
    recorded = read_convert_record(out_dir, src["repo"]).get("outputs") or []
    previous = [out_dir / o["path"] for o in (src.get("outputs") or []) + recorded]
    with NoInterrupt():                                 # Ctrl+C must not cut the swap and its bookkeeping in half
        final, backups = swap_in(written, out_dir, previous, staging)
        src["outputs"] = [{"path": p.name, "size": p.stat().st_size} for p in final]
        src["converter"] = {"llama_tag": tag, "outtype": outtype, "split_max_size": args.split_max_size,
                            "at": time.strftime("%Y-%m-%d %H:%M")}
        src.pop("stale", None)
        st["source"] = src
        st["built"] = remember_built(st, src)
        for k in ("plan", "tensors", "shards", "layout"):   # they describe the files that were just replaced
            st.pop(k, None)
        save_state(st)                                  # recorded before the slow part and even if planning fails
        write_convert_record(src)
        shutil.rmtree(staging, ignore_errors=True)
        if backups:                                     # deleting hundreds of GB can take a minute
            say(f"  removing the {len(backups)} file(s) of the previous build...")
        for bak in backups:
            try:
                bak.unlink()
            except OSError:
                say(f"  NOTE: {bak} is still open in another program; delete it later.")
    plan_converted(st, src)


def gguf_set(where: Path) -> list[Path]:
    """All shards of one (possibly split) GGUF model: pass its folder, or any one of its files."""
    if where.is_file():
        m = re.match(r"(.*)-\d{5}-of-(\d{5})\.gguf$", where.name)
        if not m:
            return [where]
        return sorted(p for p in where.parent.iterdir()
                      if re.fullmatch(re.escape(m.group(1)) + r"-\d{5}-of-" + m.group(2) + r"\.gguf", p.name))
    if not where.is_dir():
        die(f"{where} not found")
    files = sorted(where.glob("*.gguf"))
    stems = sorted({re.sub(r"-\d{5}-of-\d{5}$", "", f.stem) for f in files})
    if not files:
        die(f"no .gguf files in {where}")
    if len(stems) > 1:
        die(f"{where} holds more than one model ({', '.join(stems)}); pass one of its .gguf files instead")
    return files


def tensor_index(paths: list[Path]) -> tuple[dict, dict]:
    """name -> (file, absolute offset, bytes, dims, type) over all shards, and the first shard's raw metadata."""
    idx, kv = {}, {}
    for i, p in enumerate(paths):
        h = read_local_header(p, raw=True)
        for t in h["tensors"]:
            idx[t["name"]] = (p, h["data_start"] + t["offset"], t["nbytes"], tuple(t["dims"]), t["type"])
        if i == 0:
            kv = {key: (h["raw"][a:b], h["meta"].get(key)) for key, _t, a, b in h["kv"]}
    return idx, kv


def group_names(names: list[str]) -> list[str]:
    """['blk.3.x', 'blk.4.x', 'blk.9.x', 'y'] -> ['y', 'blk.{3-4,9}.x  (3 tensors)']"""
    by_suffix, out = defaultdict(list), []
    for n in names:
        m = re.match(r"blk\.(\d+)\.(.+)$", n)
        if m:
            by_suffix[m.group(2)].append(int(m.group(1)))
        else:
            out.append(n)
    for suffix, layers in sorted(by_suffix.items()):
        layers = sorted(set(layers))
        runs, start, prev = [], layers[0], layers[0]
        for x in layers[1:] + [None]:
            if x is None or x != prev + 1:
                runs.append(str(start) if start == prev else f"{start}-{prev}")
                start = x
            prev = x
        out.append(f"blk.{{{','.join(runs)}}}.{suffix}  ({len(layers)} tensor{'s' if len(layers) != 1 else ''})")
    return out


def cmd_compare(args) -> None:
    """Tensor-by-tensor comparison of the planned model with another GGUF of the same architecture, e.g. a
    finetune converted here against the stock model it started from. Reads both models once."""
    st = need_state()
    check_complete(st)
    mine = model_paths(st)
    other = gguf_set(Path(args.against))
    say(f"A: {mine[0].parent}  ({len(mine)} file(s))\nB: {other[0].parent}  ({len(other)} file(s))")
    a, akv = tensor_index(mine)
    b, bkv = tensor_index(other)

    skip = lambda k: k.startswith("split.") or k in ("general.name", "general.basename", "general.finetune",
                                                      "general.size_label", "general.base_model.count")
    meta_diff = [k for k in sorted(set(akv) | set(bkv)) if not skip(k) and akv.get(k, (None,))[0] != bkv.get(k, (None,))[0]]
    say(f"\nMetadata: {len(akv)} keys in A, {len(bkv)} in B, {len(meta_diff)} differ"
        + (" (names and split counts are not compared)" if not meta_diff else ":"))
    for k in meta_diff:
        show = lambda kv: "missing" if k not in kv else (repr(kv[k][1])[:60] if kv[k][1] is not None else "(array)")
        say(f"  {k}: A {show(akv)}   B {show(bkv)}")

    only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    shape = [n for n in sorted(set(a) & set(b)) if a[n][2:] != b[n][2:]]
    for label, names in (("only in A", only_a), ("only in B", only_b), ("different shape or type", shape)):
        if names:
            say(f"\nTensors {label}: {len(names)}")
            for line in group_names(names):
                say(f"  {line}")
    common = [n for n in sorted(set(a) & set(b)) if a[n][2:] == b[n][2:]]
    if args.skip_experts:
        common = [n for n in common if not ROUTED_RE.search(n)]
    common.sort(key=lambda n: (str(a[n][0]), a[n][1]))
    total = sum(a[n][2] for n in common)
    say(f"\nComparing the bytes of {len(common)} tensors, {gb(total)} per model"
        + (" (routed experts skipped)" if args.skip_experts else "") + "...")
    done, t0, last, lock = [0], time.time(), [0.0], threading.Lock()

    def progress(n: int) -> None:
        with lock:
            done[0] += n
            if time.time() - last[0] > 2:
                last[0] = time.time()
                rate = done[0] / max(time.time() - t0, 1e-6)
                print(f"\r  {done[0] / max(total, 1) * 100:5.1f}%  {rate / MiB:6.0f} MB/s  "
                      f"ETA {(total - done[0]) / max(rate, 1) / 60:4.0f} min ", end="", flush=True)

    def same(name: str) -> bool:
        (pa, oa, n, _, _), (pb, ob, _, _, _) = a[name], b[name]
        equal = True
        with open(pa, "rb", buffering=0) as fa, open(pb, "rb", buffering=0) as fb:
            fa.seek(oa)
            fb.seek(ob)
            left = n
            while left > 0:
                if STOP.is_set():
                    raise Stopped()
                k = min(left, 16 * MiB)
                if equal and fa.read(k) != fb.read(k):
                    equal = False
                    progress(left)                  # the rest of a differing tensor needs no reading
                    break
                progress(k)
                left -= k
        return equal

    with cf.ThreadPoolExecutor(max_workers=args.threads) as ex:
        differ = [n for n, eq in zip(common, map_stoppable(ex, same, common)) if not eq]
    print()
    say(f"  identical: {len(common) - len(differ)} tensors   different: {len(differ)} tensors"
        f" ({gb(sum(a[n][2] for n in differ))})")
    for line in group_names(differ):
        say(f"    {line}")
    if not (differ or only_a or only_b or shape or meta_diff):
        say("Everything that was compared is the same; the routed experts were skipped (run without --skip-experts "
            "for those)." if args.skip_experts else "The two models are the same.")


BUILTIN_CALIBRATION = """\
def merge_sorted(a, b):
    i = j = 0
    out = []
    while i < len(a) and j < len(b):
        if a[i] <= b[j]:
            out.append(a[i]); i += 1
        else:
            out.append(b[j]); j += 1
    return out + a[i:] + b[j:]

User: Can you explain why the merge step above is linear time, and how you'd make it stable?
Assistant: Each comparison advances exactly one index, so the loop runs at most len(a)+len(b) times.
It is already stable because ties take from the left list first.

The committee met on Tuesday to review the quarterly budget. Spending on infrastructure rose by
eleven percent, mostly because of the new storage cluster, while travel costs fell sharply.
Members asked whether the savings would persist next year or simply reflect a quiet season.

Solve for x: 3x + 7 = 22. Subtract 7 from both sides to get 3x = 15, then divide by 3, so x = 5.
A train leaves at 9:40 and arrives at 13:05; the trip takes 3 hours and 25 minutes.

SELECT customer_id, SUM(total) AS spend FROM orders WHERE created_at >= '2026-01-01'
GROUP BY customer_id HAVING SUM(total) > 1000 ORDER BY spend DESC LIMIT 20;

The old lighthouse stood at the edge of the cliff, its paint flaking in long pale strips.
Every night the keeper climbed the spiral stairs, counting the steps out of habit.

User: Write a short email asking my landlord to fix the heating before the weekend.
Assistant: Hi Sam, the heating in the flat stopped working yesterday evening. Could someone take a
look before Saturday? I'm home all day Friday. Thanks, Alex

#include <stdio.h>
int main(void) { for (int i = 1; i <= 15; i++) printf(i % 15 ? i % 5 ? i % 3 ? "%d\\n" : "Fizz\\n" : "Buzz\\n" : "FizzBuzz\\n", i); }

Photosynthesis converts light energy into chemical energy. In the light reactions, water is split,
oxygen is released, and ATP and NADPH are produced; the Calvin cycle then fixes carbon dioxide.
"""


def placement_flags(st: dict, exe_help: str) -> list[str]:
    p = st["plan"]
    f = ["-ngl", "999", "--cpu-moe"]
    if p["cpu_rules"]:
        f += ["-ot", ",".join(f"{r}=CPU" for r in p["cpu_rules"])]
    if "--no-repack" in exe_help:
        f += ["--no-repack"]
    if "--load-mode" in exe_help:
        f += ["--load-mode", "mmap"]
    return f


def cmd_profile(args) -> None:
    """MoE-Infinity / FlashMoE-style activation trace: llama-imatrix counts how many tokens each
    expert receives (per layer) on calibration text. Feeds 'pin' (LFU hot set) and 'prune' (REAP)."""
    st = need_state()
    check_complete(st)
    tool = find_tool("imatrix")
    if not tool:
        die("llama-imatrix not found - run: hybrid install-llama")
    text = Path(args.text) if args.text else STATE_DIR / "calibration.txt"
    if not args.text:
        text.write_text(BUILTIN_CALIBRATION * 4, encoding="utf-8")
        say("Using the built-in calibration text. For best results pass --text with your own chats/code.")
    out = STATE_DIR / "imatrix.gguf"
    h = llama_help(tool, "imatrix")
    cmd = tool_cmd(tool, "imatrix") + ["-m", str(first_shard(st)), "-f", str(text), "-o", str(out),
                                       "-c", str(args.ctx), "-b", str(args.ctx), "-ub", str(args.ctx),
                                       "--chunks", str(args.chunks), "-t", str(cpu_topology()["physical"])]
    cmd += placement_flags(st, h)
    if "--output-format" in h:
        cmd += ["--output-format", "gguf"]
    say("Running llama-imatrix (each chunk streams every expert once - this takes a while):")
    say("  " + " ".join(cmd))
    r = subprocess.run(cmd)
    if r.returncode != 0 or not out.exists():
        die(f"llama-imatrix failed (exit {r.returncode})")
    load_profile(st, out)


def load_profile(st: dict, path: Path) -> None:
    h = read_local_header(path)
    counts, score = {}, {}
    by_name = {t["name"]: t for t in h["tensors"]}
    for name, t in by_name.items():
        m = re.match(r"blk\.(\d+)\.ffn_(up|gate_up|gate)_(ch|)exps\.weight\.counts$", name)
        if m:
            counts[m.group(1)] = [float(x) for x in read_f32_tensor(path, h, t)]
    if not counts:
        die(f"{path} has no per-expert counts (needs a GGUF imatrix from a current llama.cpp)")
    for lay in counts:
        t = by_name.get(f"blk.{lay}.ffn_down_exps.weight.in_sum2")
        if not t:
            continue
        a = read_f32_tensor(path, h, t)
        n_exp = len(counts[lay])
        width = len(a) // n_exp
        # REAP-proxy: mean activation energy entering each expert's down projection, per routed token
        score[lay] = [math.sqrt(sum(a[e * width:(e + 1) * width]) / max(counts[lay][e], 1.0)) for e in range(n_exp)]
    st["profile"] = {"counts": counts, "score": score, "source": str(path)}
    n_exp = len(next(iter(counts.values())))
    pe = per_expert_bytes(st["tensors"], n_exp)
    ranked = sorted((c for cs in counts.values() for c in cs), reverse=True)
    tot = sum(ranked) or 1
    say(f"\nExpert usage over {len(counts)} MoE layers:")
    for frac in (0.05, 0.10, 0.25):
        k = int(len(ranked) * frac)
        say(f"  hottest {frac * 100:4.0f}% of experts get {sum(ranked[:k]) / tot * 100:5.1f}% of the routing")
    dead = sum(1 for c in ranked if c == 0)
    say(f"  never used on this text: {dead} of {len(ranked)}")
    st["plan"] = plan_from_state(st, pin_bytes=1 << 62)
    budget = st["plan"]["pin_bytes"]
    say(f"  locking the hottest {gb(budget)} in RAM should serve ~{predicted_pin_hit(st['profile'], budget, pe) * 100:.0f}% "
        f"of expert reads from RAM")
    save_state(st)
    print_plan(st["plan"])


def cmd_prune(args) -> None:
    """REAP (2510.13999), experimental: drop the weakest experts per layer, ranked by mean
    activation strength when routed (frequency alone collapses quality - REAP section 5)."""
    st = need_state()
    check_complete(st)
    prof = st.get("profile")
    if not prof or not prof.get("score"):
        die("no expert profile yet - run: hybrid profile  (ideally with --text on your own data)")
    arch = st["plan"]["arch"]
    n_exp = int(st["meta_keys"].get(f"{arch}.expert_count") or 256)
    n_used = int(st["meta_keys"].get(f"{arch}.expert_used_count") or 8)
    n_keep = max(n_used * 4, int(round(n_exp * (1 - args.ratio))))
    keep = {}
    for lay, sc in prof["score"].items():
        cnt = prof["counts"][lay]
        prior = sum(sc) / len(sc)
        # shrink noisy means of rarely-routed experts toward the layer average (8 pseudo-tokens)
        adj = [(s * c + prior * 8) / (c + 8) for s, c in zip(sc, cnt)]
        keep[int(lay)] = sorted(sorted(range(n_exp), key=lambda e: -adj[e])[:n_keep])
    src_dir = Path(st["layout"]["primary_dir"])
    out_dir = Path(args.out or (src_dir.parent / (src_dir.name + f"-reap{n_keep}")))
    total = sum(f["size"] for f in st["layout"]["files"])
    est = int(total - st["plan"]["routed_bytes"] * (1 - n_keep / n_exp))
    say(f"EXPERIMENTAL: keeping {n_keep}/{n_exp} experts per layer ({args.ratio * 100:.0f}% pruned), "
        f"writing ~{gb(est)} to {out_dir}")
    say("  REAP reports ~no loss at 25% on coding/MC for 1T MoEs, but tool use and long agentic tasks degrade.")
    say("  Check with: hybrid quality  (before deleting anything)")
    if (disk_free(str(out_dir.drive or out_dir.anchor)) or 0) < est + 5 * GiB:
        die("not enough free space there; pick another drive with --out")
    if args.dry_run:
        return
    done, t0, last = [0], time.time(), [0.0]

    def progress(n):
        done[0] += n
        if time.time() - last[0] > 2:
            last[0] = time.time()
            rate = done[0] / max(time.time() - t0, 1e-6)
            print(f"\r  {done[0] / est * 100:5.1f}%  {rate / MiB:6.0f} MB/s  ETA {(est - done[0]) / max(rate, 1) / 60:4.0f} min ",
                  end="", flush=True)
    outs = []
    for p in model_paths(st):
        dst = out_dir / p.name
        prune_shard(p, dst, keep, n_exp, arch, progress)
        outs.append(dst)
    print()
    st["profile"]["counts"] = {k: [prof["counts"][k][e] for e in keep[int(k)]] for k in prof["counts"]}
    st["profile"]["score"] = {k: [prof["score"][k][e] for e in keep[int(k)]] for k in prof["score"]}
    st["pruned_from"] = str(src_dir)
    replan_from_folder(st, out_dir, outs)
    say(f"\nServing now uses the pruned copy. The original is untouched in {src_dir}.")


# --------------------------------------------------------------------------- serving

DEFAULT_SERVE = {"kv": "auto", "threads": "physical", "cpu_share": None, "ub": 2048, "spec": "off",
                 "experts": None, "experts_scale": 1.0, "cache_ram": 2048, "prio": 2}


def thread_flags(mode: str, help_text: str) -> list[str]:
    topo = cpu_topology()
    if mode == "pcores" and topo["hybrid"]:                   # one thread per P-core, pinned
        n, mask, strict = topo["p_cores"], topo["p_mask"], True
    elif mode == "pcores-ht" and topo["hybrid"]:              # both hyperthreads of each P-core
        n, mask, strict = len(topo["p_logical"]), topo["p_mask"], False
    elif mode == "logical":
        n, mask, strict = topo["logical"], None, False
    else:                                                     # physical: one per core, P and E
        n, mask, strict = topo["physical"], None, False
    f = ["-t", str(n), "-tb", str(topo["logical"])]
    if mask and "--cpu-mask" in help_text:
        f += ["-C", mask] + (["--cpu-strict", "1"] if strict and "--cpu-strict" in help_text else [])
    return f


def build_command(st: dict, exe: Path, port: int, ov: dict, help_text: str = "") -> list[str]:
    p = st["plan"]
    has = (lambda flag: flag in help_text) if help_text else (lambda flag: True)
    ctx = int(ov.get("ctx") or st["ctx"])
    k, v, _ = resolve_kv(ov.get("kv", "auto"), ctx, help_text)
    ub = int(ov.get("ub") or 512)
    cmd = server_cmd(exe) + [
        "-m", str(first_shard(st)), "--host", "127.0.0.1", "--port", str(port), "-c", str(ctx),
    ] + placement_flags(st, help_text or "--no-repack --load-mode")
    cmd += ["-fa", "on", "-ctk", k, "-ctv", v]                         # rotated, compressed KV cache
    cmd += thread_flags(ov.get("threads", "physical"), help_text)
    cmd += ["--no-warmup", "--parallel", "1", "--jinja", "-b", str(max(ub, 2048)), "-ub", str(ub)]
    if ov.get("prio") and has("--prio"):
        cmd += ["--prio", str(ov["prio"])]
    if has("--cache-reuse"):
        cmd += ["--cache-reuse", "256"]                                # Prompt Cache: reuse shifted KV chunks
    if has("--cache-ram"):
        cmd += ["--cache-ram", str(ov.get("cache_ram", 2048))]        # small: RAM is worth more as expert cache
    cache = ov.get("moe_cache_mib", p["moe_cache_mib"])
    if cache > 0 and not ov.get("no_moe_cache") and has("--moe-cache-mib"):
        cmd += ["--moe-cache-mib", str(cache)]
        if ov.get("cpu_share") is not None and has("--moe-cache-cpu-share"):
            cmd += ["--moe-cache-cpu-share", f"{float(ov['cpu_share']):.2f}"]
    kvo = []
    arch = p["arch"]
    if ov.get("experts"):
        kvo.append(f"{arch}.expert_used_count=int:{int(ov['experts'])}")
    scale = float(ov.get("experts_scale") or 1.0)
    if scale != 1.0:
        base = float(st["meta_keys"].get(f"{arch}.expert_weights_scale") or 1.0)
        kvo.append(f"{arch}.expert_weights_scale=float:{base * scale:.6f}")
    if kvo:
        cmd += ["--override-kv", ",".join(kvo)]
    spec = ov.get("spec", "off")
    if spec == "ngram" and has("--spec-type"):
        # LLMA / prompt lookup: drafts copied from the context, no draft model in VRAM.
        cmd += ["--spec-type", "ngram-simple", "--spec-ngram-simple-size-m", "3", "--spec-draft-n-max", "3"]
    elif spec in ("draft", "dspark"):
        if not ov.get("draft"):
            die("--spec draft/dspark needs --draft path\\to\\draft.gguf")
        if has("--spec-type"):
            cmd += ["--spec-type", "draft-dspark" if spec == "dspark" else "draft-simple", "-md", ov["draft"],
                    "--spec-draft-n-max", "3", "-ngld", "all", "-ctkd", k, "-ctvd", v]
        else:
            cmd += ["-md", ov["draft"]]
    return cmd


def health(port: int) -> int | None:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code
    except Exception:
        return None


class Server:
    def __init__(self, cmd: list[str], verbose: bool):
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        self.log = LOG_DIR / f"server-{time.strftime('%Y%m%d-%H%M%S')}.log"
        self.tail: list[str] = []
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                     encoding="utf-8", errors="replace")
        self.th = threading.Thread(target=self._pump, args=(verbose,), daemon=True)
        self.th.start()

    def _pump(self, verbose: bool) -> None:
        with open(self.log, "w", encoding="utf-8") as lf:
            for line in self.proc.stdout:
                lf.write(line)
                lf.flush()
                self.tail.append(line)
                del self.tail[:-300]
                if verbose:
                    print("  | " + line, end="")

    def wait_ready(self, port: int, timeout: int) -> bool:
        t0 = time.time()
        while self.proc.poll() is None and health(port) != 200:
            if time.time() - t0 > timeout:
                self.stop()
                return False
            time.sleep(2)
        return self.proc.poll() is None

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.th.join(timeout=5)


def serve_overrides(st: dict, args) -> dict:
    ov = dict(DEFAULT_SERVE)
    ov.update(st.get("tuned", {}).get("best", {}))
    for k in ("ctx", "kv", "threads", "cpu_share", "ub", "spec", "experts", "experts_scale", "draft", "cache_ram"):
        val = getattr(args, k, None)
        if val is not None:
            ov[k] = val
    ov["no_moe_cache"] = getattr(args, "no_moe_cache", False)
    ov["ctx"] = ov.get("ctx") or st["ctx"]
    return ov


def start_pinning(st: dict, args) -> ExpertPinner | None:
    if getattr(args, "no_pin", False) or not st.get("profile"):
        if not st.get("profile"):
            say("  (no expert profile - run 'hybrid profile' once to lock the hottest experts in RAM)")
        return None
    budget = pin_budget(st, getattr(args, "pin_gb", None))
    if budget < 1 * GiB:
        return None
    ranges, hit, used = pin_ranges(st, budget)
    pinner = ExpertPinner(ranges)
    say(f"  locking {gb(used)} of hot experts in RAM ({len(ranges)} ranges, ~{hit * 100:.0f}% of expert reads)...")
    pinner.start()
    return pinner


def launch_with_retries(st: dict, exe: Path, port: int, ov: dict, verbose: bool, timeout: int,
                        attempts: int = 6) -> Server:
    help_text = llama_help(exe)
    if "--moe-cache-mib" not in help_text:
        ov["no_moe_cache"] = True
    reserve = st["reserve_gb"] * GiB
    for attempt in range(1, attempts + 1):
        cmd = build_command(st, exe, port, ov, help_text)
        srv = Server(cmd, verbose)
        say(f"\n[attempt {attempt}] starting llama.cpp (log: {srv.log})")
        say("  " + " ".join(f'"{c}"' if " " in c else c for c in cmd))
        if srv.wait_ready(port, timeout):
            return srv
        srv.stop()
        text = "".join(srv.tail).lower()
        if "unknown model architecture" in text:
            die("this llama.cpp build cannot load the model architecture - run: hybrid install-llama")
        m = re.search(r"(?:invalid|unknown|unsupported) argument:?\s*(--?[\w-]+)", text) or \
            re.search(r"error: (?:argument|option) (--?[\w-]+)", text)
        if m:
            bad = m.group(1)
            say(f"  llama.cpp rejected {bad}; retrying without it")
            if bad == "--moe-cache-mib" or bad == "--moe-cache-cpu-share":
                ov["no_moe_cache"] = True
                continue
            if bad in ("--spec-type", "-md", "--spec-draft-n-max", "--spec-ngram-simple-size-m"):
                ov["spec"] = "off"
                continue
            help_text = help_text.replace(bad, "")
            continue
        if any(s in text for s in ("out of memory", "cudamalloc failed", "failed to allocate",
                                   "unable to allocate", "cuda error")):
            reserve += 1.5 * GiB
            say(f"  GPU ran out of memory; replanning with {reserve / GiB:.1f} GB extra headroom")
            hw = dict(st["hw"])
            hw["gpu"] = detect_gpu() or hw["gpu"]
            st["plan"] = plan_from_state(st, hw, reserve=int(reserve), ub=int(ov.get("ub") or 512))
            continue
        say("".join(srv.tail[-40:]))
        die(f"llama.cpp exited (code {srv.proc.returncode}). Full log: {srv.log}")
    die(f"gave up after {attempts} attempts")


def cmd_serve(args) -> None:
    st = need_state()
    if not first_shard(st).exists():
        die(f"{first_shard(st)} not found - run: hybrid download")
    check_complete(st)
    exe = find_llama_server()
    if not exe:
        die("llama.cpp not installed - run: hybrid install-llama")
    ov = serve_overrides(st, args)
    if ov.get("experts"):
        say(f"EXPERIMENTAL: {ov['experts']} active experts instead of the model's "
            f"{st['meta_keys'].get(st['plan']['arch'] + '.expert_used_count')} (AdapMoE / 2610.28369)."
            f" Check quality with: hybrid quality --experts {ov['experts']}")
    k, v, desc = resolve_kv(ov["kv"], int(ov["ctx"]), llama_help(exe))
    say(f"KV cache: {desc} ({k}/{v})")
    pinner = start_pinning(st, args)
    srv = launch_with_retries(st, exe, args.port, ov, args.verbose, args.load_timeout)
    say(f"\nReady: OpenAI-compatible API at http://127.0.0.1:{args.port}/v1  (web UI at http://127.0.0.1:{args.port})")
    if pinner:
        pinner.done.wait(timeout=1)
        state = "done" if pinner.done.is_set() else "still reading from SSD"
        say(f"Hot-expert lock: {pinner.mode} ({gb(pinner.locked)}, {state})" +
            (f" - {pinner.error}" if pinner.error else ""))
    say("First answers are slow while the caches warm up. Press Ctrl+C to stop.")
    try:
        srv.proc.wait()
    except KeyboardInterrupt:
        srv.stop()


# --------------------------------------------------------------------------- measuring

def chat_request(port: int, messages: list, max_tokens: int, stream_cb=None, think_cb=None) -> dict:
    body = json.dumps({"messages": messages, "max_tokens": max_tokens, "stream": True,
                       "stream_options": {"include_usage": True}, "timings_per_token": False}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0, first, text, usage, timings, pieces = time.time(), None, [], {}, {}, 0
    try:
        resp = urllib.request.urlopen(req, timeout=24 * 3600)
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:500]
        die(f"server refused the request (HTTP {e.code}): {detail}")
    with resp as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            usage = obj.get("usage") or usage
            timings = obj.get("timings") or timings
            for ch in obj.get("choices", []):
                d = ch.get("delta") or {}
                think = d.get("reasoning_content") or ""         # Ergo always reasons first
                piece = d.get("content") or ""
                if think or piece:
                    first = first or time.time()
                    pieces += 1
                if think and think_cb:
                    think_cb(think)
                if piece:
                    text.append(piece)
                    if stream_cb:
                        stream_cb(piece)
    end = time.time()
    res = {"text": "".join(text), "ttft": (first or end) - t0, "total": end - t0,
           "tokens": usage.get("completion_tokens") or pieces}
    res["tps"] = timings.get("predicted_per_second") or res["tokens"] / max(1e-6, res["total"] - res["ttft"])
    res["prompt_tps"] = timings.get("prompt_per_second")
    return res


BENCH_PROMPT = "Write a Python function that merges two sorted lists, then explain its complexity."


def cmd_bench(args) -> None:
    if health(args.port) != 200:
        die(f"no server on port {args.port} - start one with: hybrid serve")
    prompt = BENCH_PROMPT
    if args.prompt_tokens:
        prompt = (BUILTIN_CALIBRATION * 20)[: args.prompt_tokens * 4] + "\n\nSummarize the text above in one line."
    say(f"Generating {args.tokens} tokens...")
    dim = lambda s: print(f"\033[2m{s}\033[0m", end="", flush=True)
    r = chat_request(args.port, [{"role": "user", "content": prompt}], args.tokens,
                     lambda s: print(s, end="", flush=True), dim)
    pp = f"   prompt {r['prompt_tps']:.1f} tokens/s" if r.get("prompt_tps") else ""
    say(f"\n\ntime to first token {r['ttft']:.1f} s   decode {r['tps']:.2f} tokens/s{pp}")
    st = load_state()
    if st:
        st.setdefault("measured", {})["decode_tps"] = r["tps"]
        save_state(st)


def cmd_tune(args) -> None:
    """Coordinate-descent autotuner: starts the server with each candidate setting, measures
    decode tokens/s, keeps the best. The speed model can't know how Windows page faults,
    P/E cores and the GPU expert cache interact on this PC - measuring can."""
    st = need_state()
    check_complete(st)
    exe = find_llama_server()
    if not exe:
        die("llama.cpp not installed - run: hybrid install-llama")
    h = llama_help(exe)
    topo = cpu_topology()
    best = dict(DEFAULT_SERVE)
    best.update(st.get("tuned", {}).get("best", {}))
    best["ctx"] = min(st["ctx"], 8192)
    axes = [("threads", ["physical", "logical"] + (["pcores", "pcores-ht"] if topo["hybrid"] else []))]
    if "--moe-cache-cpu-share" in h and st["plan"]["moe_cache_mib"] > 0:
        axes.append(("cpu_share", [None, 0.5, 1.0]))
    axes.append(("spec", ["off", "ngram"] if "--spec-type" in h else ["off"]))
    if args.experts:
        axes.append(("experts", [None] + args.experts))
    results = st.setdefault("tuned", {}).setdefault("results", [])
    pinner = start_pinning(st, args)
    if pinner:
        while not pinner.done.wait(0.5):                # short waits, so Ctrl+C / Ctrl+Break get through
            pass

    def trial(cfg) -> float:
        key = json.dumps(cfg, sort_keys=True)
        for r in results:
            if r["cfg"] == key and r.get("tps"):
                say(f"  (cached) {r['tps']:.3f} tok/s")
                return r["tps"]
        try:
            srv = launch_with_retries(st, exe, args.port, dict(cfg), False, args.load_timeout, attempts=2)
        except SystemExit:
            return 0.0
        try:
            chat_request(args.port, [{"role": "user", "content": "Say hi."}], 8)       # warm-up
            r = chat_request(args.port, [{"role": "user", "content": BENCH_PROMPT}], args.tokens)
            tps = r["tps"]
        except Exception as e:
            say(f"  trial failed: {e}")
            tps = 0.0
        finally:
            srv.stop()
        results.append({"cfg": key, "tps": tps, "at": time.strftime("%Y-%m-%d %H:%M")})
        save_state(st)
        return tps

    say(f"Tuning on {len(axes)} axes; each trial loads the model and decodes {args.tokens} tokens.")
    best_tps = trial(best)
    say(f"baseline {best_tps:.3f} tok/s")
    for name, values in axes:
        for val in values:
            if best.get(name) == val:
                continue
            cfg = dict(best, **{name: val})
            say(f"\n-- {name} = {val}")
            tps = trial(cfg)
            say(f"   {tps:.3f} tok/s  (best so far {best_tps:.3f})")
            if tps > best_tps * 1.03:            # 3% margin against noise
                best, best_tps = cfg, tps
    best.pop("ctx", None)
    st["tuned"]["best"] = {k: v for k, v in best.items() if v is not None or k == "cpu_share"}
    st["tuned"]["best_tps"] = best_tps
    save_state(st)
    say(f"\nBest: {best_tps:.3f} tokens/s with {json.dumps(st['tuned']['best'])}")
    say("hybrid serve uses these settings from now on (command-line options still override).")
    if args.experts:
        say("Fewer experts change the model's output - confirm with: hybrid quality --experts N")


def cmd_quality(args) -> None:
    """Perplexity gate for the experimental methods (fewer experts, pruning, 4-bit KV)."""
    st = need_state()
    check_complete(st)
    tool = find_tool("perplexity")
    if not tool:
        die("llama-perplexity not found - run: hybrid install-llama")
    text = Path(args.text) if args.text else STATE_DIR / "calibration.txt"
    if not args.text:
        text.write_text(BUILTIN_CALIBRATION * 8, encoding="utf-8")
    h = llama_help(tool, "perplexity")
    k, v, _ = resolve_kv(args.kv, 2048, llama_help(find_llama_server()) if find_llama_server() else "")
    runs = [("baseline", None, "q8_0", "q8_0")]
    if args.experts:
        runs.append((f"experts={args.experts}", args.experts, "q8_0", "q8_0"))
    if args.kv != "q8":
        runs.append((f"kv={args.kv}", None, k, v))
    arch = st["plan"]["arch"]
    res = {}
    for label, experts, kt, vt in runs:
        cmd = tool_cmd(tool, "perplexity") + ["-m", str(first_shard(st)), "-f", str(text), "-c", "512",
                                              "-b", "2048", "-ub", "2048", "--chunks", str(args.chunks),
                                              "-fa", "on", "-ctk", kt, "-ctv", vt,
                                              "-t", str(cpu_topology()["physical"])] + placement_flags(st, h)
        if experts:
            cmd += ["--override-kv", f"{arch}.expert_used_count=int:{experts}"]
            if args.experts_scale != 1.0:
                base = float(st["meta_keys"].get(f"{arch}.expert_weights_scale") or 1.0)
                cmd[-1] += f",{arch}.expert_weights_scale=float:{base * args.experts_scale:.6f}"
        say(f"\n== {label}\n  " + " ".join(cmd))
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        out = r.stdout + r.stderr
        m = re.findall(r"estimated PPL\s*=\s*([\d.]+)", out) or re.findall(r"\[\d+\]([\d.]+)", out)
        res[label] = float(m[-1]) if m else None
        say(f"  perplexity: {res[label]}")
    base = res.get("baseline")
    say("\nResult (lower is better):")
    for label, ppl in res.items():
        delta = f"  ({(ppl / base - 1) * 100:+.1f}%)" if base and ppl and label != "baseline" else ""
        say(f"  {label:16s} {ppl}{delta}")
    say("Rule of thumb: under +2% is hard to notice in chat; over +5% is a real quality loss.")
    st.setdefault("measured", {})["quality"] = res
    save_state(st)


def cmd_chat(args) -> None:
    if health(args.port) != 200:
        die(f"no server on port {args.port} - start one with: hybrid serve")
    msgs = []
    say("Chat with the model (empty line to quit). Reasoning is shown dimmed.")
    dim = lambda s: print(f"\033[2m{s}\033[0m", end="", flush=True)
    while True:
        try:
            q = input("\nyou> ").strip()
        except EOFError:
            break
        if not q:
            break
        msgs.append({"role": "user", "content": q})
        print("model> ", end="", flush=True)
        r = chat_request(args.port, msgs, args.max_tokens, lambda s: print(s, end="", flush=True), dim)
        msgs.append({"role": "assistant", "content": r["text"]})
        print(f"\n  [{r['tokens']} tokens, {r['tps']:.2f} tok/s]")


# --------------------------------------------------------------------------- CLI

def add_serve_opts(s) -> None:
    s.add_argument("--kv", choices=["auto", "native", *KV_PRESETS],
                   help="KV cache: q8, turbo (rotated 4-bit, TurboQuant/PolarQuant-style), turbo5, f16, "
                        "native (a TurboQuant/PolarQuant type if this build has one), auto (default)")
    s.add_argument("--threads", choices=["physical", "logical", "pcores", "pcores-ht"],
                   help="CPU thread layout for the expert math (tune picks this)")
    s.add_argument("--cpu-share", type=float, help="--moe-cache-cpu-share: share of GPU-cache misses the CPU computes")
    s.add_argument("--ub", type=int, help="prefill micro-batch (default 2048; bigger = fewer passes over the experts)")
    s.add_argument("--spec", choices=["off", "ngram", "draft", "dspark"],
                   help="[E] speculative decoding; ngram = prompt lookup, no draft model needed")
    s.add_argument("--draft", help="draft GGUF for --spec draft/dspark (e.g. Ergo-dspark)")
    s.add_argument("--experts", type=int, help="[E] active experts per token (model default 8; 6 ~free, 4 halves SSD reads)")
    s.add_argument("--experts-scale", type=float,
                   help="[E] multiply expert_weights_scale (try ~0.6 with --experts 4; approximates 2609.04575)")
    s.add_argument("--cache-ram", type=int, help="host prompt-cache size in MiB (default 2048)")
    s.add_argument("--pin-gb", type=float, help="RAM to lock for hot experts (default: auto)")
    s.add_argument("--no-pin", action="store_true", help="don't lock hot experts in RAM")
    s.add_argument("--no-moe-cache", action="store_true")


def main() -> None:
    for stream in (sys.stdout, sys.stderr):           # model output can contain anything; never crash on it
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(prog="hybrid", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("doctor", help="show GPU, RAM, CPU, disks, LM Studio download and llama.cpp status")
    s.add_argument("--disks", nargs="+")
    s.set_defaults(fn=cmd_doctor)

    s = sub.add_parser("install-llama", help="download the newest llama.cpp CUDA build")
    s.add_argument("--cuda", help="CUDA version of the build, e.g. 12.4 (default: newest; needs a recent driver)")
    s.set_defaults(fn=cmd_install_llama)

    s = sub.add_parser("plan", help="read the model's tensor table and plan GPU/RAM/SSD placement")
    s.add_argument("--repo", default=DEFAULT_REPO)
    s.add_argument("--quant", default=DEFAULT_QUANT, help="substring of the GGUF file names, e.g. MXFP4, Q2_K")
    s.add_argument("--disks", nargs="+", help=f"candidate disks (default: {' '.join(DEFAULT_DISKS)})")
    s.add_argument("--subdir", help="folder on the chosen disk for a GGUF repo (default: models\\<repo name>)")
    s.add_argument("--source-dir", help="safetensors repos: folder for the downloaded safetensors "
                                        "(default: <disk>\\models\\<repo name>-safetensors)")
    s.add_argument("--out-dir", help="safetensors repos: folder for the converted GGUF "
                                     "(default: <fastest NVMe disk>\\models\\<repo name>)")
    s.add_argument("--ctx", type=int, default=16384, help="context length (default 16384)")
    s.add_argument("--kv", default="auto", choices=["auto", "native", *KV_PRESETS])
    s.add_argument("--ub", type=int, default=2048, help="prefill micro-batch the VRAM plan reserves room for")
    s.add_argument("--reserve-gb", type=float, default=1.0, help="extra VRAM kept free")
    s.add_argument("--disk-read-gbps", type=float, default=3.0, help="for the speed estimate until bench-disk runs")
    s.add_argument("--no-disk-test", action="store_true", help="skip the 2 GB write test per disk")
    s.add_argument("--local-dir", help="use files already on disk: a folder, or 'lmstudio' to search "
                                       "LM Studio's download folder (works while it is still downloading)")
    s.set_defaults(fn=cmd_plan)

    s = sub.add_parser("download", help="download the model to the planned disk(s); resumable")
    s.add_argument("--parallel", type=int, help="files downloaded at once (default: 2 for GGUF shards; "
                                                "4 with the Hugging Face CLI, 8 with the built-in downloader)")
    s.add_argument("--builtin", action="store_true",
                   help="safetensors repos: use the built-in downloader even if the Hugging Face CLI (hf) is installed")
    s.add_argument("--verify", action="store_true",
                   help="safetensors repos: check every weight file's sha256 against Hugging Face afterwards")
    s.add_argument("--force", action="store_true",
                   help="safetensors repos: download the safetensors again although the GGUF is already built")
    s.set_defaults(fn=cmd_download)

    s = sub.add_parser("convert", help="safetensors repos: build the GGUF with llama.cpp's converter "
                                       "(sets up its Python environment on first use)")
    s.add_argument("--outtype", choices=["auto", "bf16", "f16", "f32", "q8_0"],
                   help="type for the weights that are not already quantized (default: bf16 for a bf16 model, "
                        "else auto); quantized experts such as MXFP4 are always kept as they are")
    s.add_argument("--split-max-size", default="100G", help="largest GGUF shard (default 100G, like the official files)")
    s.add_argument("--model-name", help="name stored in the GGUF (default: the repo name)")
    s.add_argument("--llama-tag", help="llama.cpp release whose converter to use (default: the installed build's)")
    s.add_argument("--python", help="Python 3.10-3.14 to build the converter environment from (default: this one)")
    s.add_argument("--dry-run", action="store_true", help="check everything and list the files it would write")
    s.add_argument("--force", action="store_true", help="convert again although the GGUF is already there")
    s.set_defaults(fn=cmd_convert)

    s = sub.add_parser("link", help="re-create links for shards split across disks")
    s.set_defaults(fn=cmd_link)

    s = sub.add_parser("bench-disk", help="measure the real read speed of the model files (2 patterns)")
    s.add_argument("--mb", type=int, default=4096, help="MB to read per pattern")
    s.add_argument("--threads", type=int, default=16)
    s.set_defaults(fn=cmd_bench_disk)

    s = sub.add_parser("requant", help="rewrite the 16-bit every-token weights to 8-bit (experts untouched)")
    s.add_argument("--type", default="q8_0", choices=["q8_0", "q6_k"], help="q8_0 ~lossless (default), q6_k smaller")
    s.add_argument("--out", help="output folder (default: next to the model)")
    s.add_argument("--dry-run", action="store_true")
    s.set_defaults(fn=cmd_requant)

    s = sub.add_parser("compare", help="compare the planned model tensor by tensor with another GGUF "
                                       "(e.g. a converted finetune against the stock model)")
    s.add_argument("--against", required=True, help="folder of the other model, or one of its .gguf files")
    s.add_argument("--skip-experts", action="store_true", help="compare everything except the routed experts (fast)")
    s.add_argument("--threads", type=int, default=4)
    s.set_defaults(fn=cmd_compare)

    s = sub.add_parser("profile", help="count which experts your text uses (llama-imatrix) for pin/prune")
    s.add_argument("--text", help="calibration text file - your own chats/code work best")
    s.add_argument("--chunks", type=int, default=8)
    s.add_argument("--ctx", type=int, default=2048)
    s.add_argument("--load", help="load an existing imatrix .gguf instead of running llama-imatrix")
    s.set_defaults(fn=lambda a: load_profile(need_state(), Path(a.load)) if a.load else cmd_profile(a))

    s = sub.add_parser("prune", help="[E] REAP expert pruning: write a smaller copy without the weakest experts")
    s.add_argument("--ratio", type=float, default=0.25, help="fraction of experts to drop (default 0.25)")
    s.add_argument("--out", help="output folder")
    s.add_argument("--dry-run", action="store_true")
    s.set_defaults(fn=cmd_prune)

    s = sub.add_parser("serve", help="start llama.cpp with the full technique stack (auto-retries)")
    s.add_argument("--port", type=int, default=8080)
    s.add_argument("--ctx", type=int)
    add_serve_opts(s)
    s.add_argument("--load-timeout", type=int, default=3600)
    s.add_argument("--verbose", action="store_true", help="echo llama.cpp output")
    s.set_defaults(fn=cmd_serve)

    s = sub.add_parser("bench", help="measure time-to-first-token and decode speed")
    s.add_argument("--port", type=int, default=8080)
    s.add_argument("--tokens", type=int, default=64)
    s.add_argument("--prompt-tokens", type=int, help="use a long prompt of ~N tokens to measure prefill")
    s.set_defaults(fn=cmd_bench)

    s = sub.add_parser("tune", help="try thread layouts, cache policy and speculation; keep the fastest")
    s.add_argument("--port", type=int, default=8081)
    s.add_argument("--tokens", type=int, default=24)
    s.add_argument("--experts", type=int, nargs="*", help="[E] also try these expert counts, e.g. --experts 6 4")
    s.add_argument("--load-timeout", type=int, default=3600)
    s.add_argument("--pin-gb", type=float)
    s.add_argument("--no-pin", action="store_true")
    s.set_defaults(fn=cmd_tune)

    s = sub.add_parser("quality", help="perplexity check for --experts / --kv turbo / pruned models")
    s.add_argument("--text")
    s.add_argument("--chunks", type=int, default=6)
    s.add_argument("--experts", type=int)
    s.add_argument("--experts-scale", type=float, default=1.0)
    s.add_argument("--kv", default="q8", choices=["native", *KV_PRESETS])
    s.set_defaults(fn=cmd_quality)

    s = sub.add_parser("chat", help="simple terminal chat against the running server")
    s.add_argument("--port", type=int, default=8080)
    s.add_argument("--max-tokens", type=int, default=4096)
    s.set_defaults(fn=cmd_chat)

    args = ap.parse_args()
    if hasattr(signal, "SIGBREAK"):                   # Ctrl+Break: same clean stop as Ctrl+C (child processes too)
        signal.signal(signal.SIGBREAK, signal.default_int_handler)
    try:
        remember_source(load_state())
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass
    try:
        args.fn(args)
    except KeyboardInterrupt:
        print()
        die("stopped.", 130)


if __name__ == "__main__":
    main()
