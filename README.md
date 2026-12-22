# HybridLLM v2.1: run Amazon Ergo (1.1T MoE) on one 16 GB GPU

The default model is now **OpenUncensored/Ergo-Uncensored**. That repo ships safetensors only, and llama.cpp
only loads GGUF, so the launcher downloads the safetensors from Hugging Face and builds the GGUF itself
(see "Safetensors repos" below). Open a terminal in this folder and run these in order:

```
hybrid doctor                     # GPU, RAM, P/E cores, disk types, LM Studio download space, llama.cpp features
hybrid install-llama              # latest llama.cpp CUDA build (needs Ergo support, Dec 2 2026+)
hybrid plan                       # reads the repo; picks the disks for the safetensors and the GGUF
hybrid download                   # 626 GB from Hugging Face (uses the hf CLI when installed); re-run to continue
hybrid convert                    # safetensors -> GGUF with llama.cpp's own converter, then plans GPU/RAM/SSD
hybrid bench-disk                 # real read speed, incl. the 64 KB pattern mmap page faults produce
hybrid requant                    # RECOMMENDED: 16-bit attention/shared weights -> 8-bit, experts untouched
hybrid profile                    # which experts your text uses (for pin + prune); --text your_chats.txt
hybrid serve                      # starts the server, locks the hot experts in RAM, retries on errors
hybrid tune                       # optional: tries thread layouts / cache policy / speculation, keeps the fastest
hybrid bench                      # tokens/s (second terminal); --prompt-tokens 2000 measures prefill
hybrid chat                       # or point any OpenAI-compatible app at http://127.0.0.1:8080/v1
```

Experimental (check each with `hybrid quality` before relying on it):

```
hybrid serve --experts 6                      # 6 of 8 experts per token: ~25% less SSD traffic
hybrid serve --experts 4 --experts-scale 0.6  # halves SSD traffic; real quality cost
hybrid serve --kv turbo --ctx 131072          # rotated 4-bit KV (TurboQuant/PolarQuant-style) for long context
hybrid serve --spec ngram                     # prompt-lookup speculative decoding
hybrid prune --ratio 0.25                     # REAP: writes a copy without the weakest 25% of experts
hybrid quality --experts 6 --kv turbo         # perplexity vs. baseline
```

## Safetensors repos (Ergo-Uncensored and other finetunes)

`hybrid plan --repo <owner/name>` looks at what the repo ships. With GGUF files it works as before
(`hybrid plan --repo ggml-org/Ergo-GGUF --local-dir <folder>` uses a stock model you already have).
With safetensors only, it plans two folders: the download (`<disk>\models\<name>-safetensors`, read once, so
the slow SATA disk is fine) and the GGUF (`<fastest NVMe>\models\<name>`). Override with `--source-dir` / `--out-dir`.

- `hybrid download` uses the Hugging Face CLI (`hf download`, 626 GB, about 8 hours at 20 MB/s).
  Stopping is safe: finished files are kept, files in flight start over. `--builtin` uses the launcher's own
  downloader instead (resumes mid-file, slower per connection). `--verify` checks every file afterwards (sha256 of the weight files, git hash of the small ones).
- `hybrid convert` fetches llama.cpp's `convert_hf_to_gguf.py` for the same release as the installed binaries,
  builds a private Python environment for it in `state\convert` (CPU PyTorch, about 0.8 GB, once), checks that
  every shard is whole, converts into `<GGUF folder>\.converting`, reads the result back, then moves it into place
  and plans GPU/RAM/SSD placement. Nothing is re-quantized: MXFP4 experts are repacked bit for bit, 16-bit weights
  stay 16-bit. It needs about 15-18 GB of RAM and cannot be paused (a stopped run starts over). `--dry-run`
  checks everything and lists the files it would write.
- `hybrid compare --against <GGUF folder>` compares the planned model with another GGUF tensor by tensor
  (for example, to see exactly which tensors a finetune changed). `--skip-experts` makes it fast.
- After converting, the .safetensors files are no longer needed.
- The finished GGUF is remembered: `hybrid convert` leaves a small `hybrid-convert.json` next to it, and the
  launcher keeps each safetensors model's last plan (folders, commit, a requantized copy in use) in
  `state\sources.json`, so `hybrid plan` finds everything again after you planned another model in between
  (and then asks for no download room).
- A finished conversion that could not be moved into place is never thrown away: `hybrid convert` tells you the
  exact command that uses it, and only deleting `.converting` yourself drops it.
- Safety: the new shards replace an earlier build all at once or not at all (if a file is open in another
  program, nothing changes and the finished files wait in `.converting` for the next `hybrid convert`);
  a folder that already holds some other model's GGUF is refused; the two folders must be separate;
  Python files in a model repo are never downloaded, and the converter is not started on a folder that has any.
- If the repo changes on Hugging Face while you download, the next `hybrid plan` notices and `hybrid download`
  fetches the changed files again.

## What Ergo looks like (read from the real GGUF headers)

64 layers (1 dense + 63 MoE), 256 experts of 34 MiB per layer, 8 active: **~17 GiB of expert weights per token**.
Plus **38.8 GiB of BF16** attention / shared-expert / output weights that are read on *every* token.
With 16 GB VRAM and 64 GB RAM, the SSD is the bottleneck, so every method below reduces bytes per token
or moves reads from SSD to RAM/VRAM.

## Methods

| Paper | What the program does | Status |
|---|---|---|
| KTransformers, Fiddler (2402.07033) | experts computed on the CPU, attention + shared experts on the GPU | established |
| ATSInfer | tensor-level VRAM placement by bytes-per-token; tiny tensors always on GPU | established |
| QuantMoE-Bench (2406.08155) | `requant`: 8-bit dense/attention weights, experts byte-copied; halves the every-token bytes | established |
| LLM in a flash (2312.11514) | mmap streaming, `--no-repack` (no 500 GB RAM copies), `bench-disk` measures the fault pattern | established |
| MoE-Infinity (2401.14361), FlashMoE (2601.17063), 2511.05814 | `profile` + pinning: hottest experts (LFU) locked in RAM with VirtualLock - shared with llama.cpp's mmap, can't be evicted | established idea, new implementation |
| 2609.29032 (LRU thrash) | GPU expert-cache miss policy (`--moe-cache-cpu-share`) chosen by `tune`, not assumed | experimental |
| TurboQuant (2504.19874), PolarQuant (2502.02617), QJL (2406.03482) | `--kv turbo`: random (Hadamard) rotation + 4-bit scalar quantizer = the first stage of both; `--kv native` uses a real TurboQuant/PolarQuant cache type if your llama.cpp build has one | rotation stage established; full TurboQuant not in mainline llama.cpp |
| AdapMoE (2408.10284), 2610.28369, 2609.04575 | `--experts N` (+ `--experts-scale`) | experimental |
| REAP (2510.13999) | `prune`: drops experts by mean activation strength (never by frequency alone) | experimental |
| LLMA (2304.04487), MoESD (2505.19645) | `--spec ngram` / `--spec draft` with short drafts (MoE verification loads more experts) | experimental |
| Prompt Cache (2311.04934) | `--cache-reuse`, small host prompt cache: follow-up turns skip re-reading the prompt | established |
| MoE-Lightning (2411.11217) | 2048-token prefill micro-batches: one pass over the experts serves 4x more prompt | established |

### About TurboQuant and PolarQuant
Both are KV-cache quantizers (Google, 2025-26): randomly rotate each key/value vector so its coordinates follow a
known distribution, then quantize with no per-block calibration. TurboQuant adds a 1-bit QJL residual for
unbiased attention scores; PolarQuant quantizes polar angles. Mainline llama.cpp has no TurboQuant/PolarQuant type
(every PR was closed unmerged), but it does apply a Hadamard rotation to quantized K/V, so `--kv turbo` gets the
rotation + scalar-quantizer half. For Ergo this matters for **long context**: KV at 128k is 4.7 GB at 8-bit vs 2.5 GB
at 4-bit, and that freed VRAM holds more model. At 16k context it's only 0.3 GB, so `--kv auto` uses 8-bit there.

## Expectations

The planner's estimate for a 16 GB GPU, 64 GB RAM and one NVMe drive is ~0.15-0.2 tokens/s, ~0.35 with requant + pinning + 4 experts.
Those are rough; `hybrid tune` and `hybrid bench` give the real number. Things that help most, in order:
free VRAM (close other GPU-heavy apps), the model on an NVMe drive, `requant`, `profile`,
then the experimental expert reductions.

## Notes

- **Disks:** run the model from NVMe, not from a SATA drive. On Windows the planner looks at J: and E: first
  (`DEFAULT_DISKS` in `hybrid_llm.py`); change that or pass `--source-dir` / `--out-dir`.
- LM Studio downloads to C: by default; `hybrid doctor` warns when there isn't room for 622 GB.
- If Hugging Face refuses access: accept the Ergo license on the model page, make a read token, `set HF_TOKEN=hf_...`.
  The token is sent to huggingface.co only (it is dropped when a download is redirected to the CDN) and is never
  passed to the converter.
- To switch back to the stock model: `hybrid plan --repo ggml-org/Ergo-GGUF --local-dir <folder>`. `hybrid plan` alone switches to
  Ergo-Uncensored again.
- State, logs and the llama.cpp build live in `state\` next to the script (set `HYBRID_HOME` to move them).
  Not `%LOCALAPPDATA%`: apps like the Claude desktop app get AppData writes redirected to a private folder.
- llama.cpp publishes Windows CUDA builds as hourly pre-releases (`bNNNNN`); `install-llama` takes the newest one
  (`--cuda 12.4` for older drivers). Installed now: b12939, CUDA 13.5.
- VRAM numbers come from CUDA itself (`llama-server --list-devices`); nvidia-smi over-reports "used" on Windows.
- The previous version is kept as `hybrid_llm.v1.py`.
