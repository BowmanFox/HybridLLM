# HybridLLM v2.2: run Amazon Ergo (1.1T MoE) on one 16 GB GPU

The default model is now **OpenUncensored/Ergo-Uncensored**. That repo ships safetensors only, and llama.cpp
only loads GGUF, so the launcher downloads the safetensors from Hugging Face and builds the GGUF itself
(see "Safetensors repos" below). Open a terminal in this folder. One command does every step in order:

```
hybrid run                        # install-llama, plan, download, convert, bench-disk, auto, serve
```

It skips the steps that are already done, so after a stop or an error run it again to continue.
`--repo <owner/name>` picks another model, `--parallel 1` downloads strictly one file at a time, `--requant` adds
the 8-bit copy, `--no-auto` skips the measuring, `--no-serve` stops before the server, `--dry-run` shows which step is next.

Or run the steps yourself:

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
hybrid auto                       # measures every setup that can run on this PC and keeps the best (see below)
hybrid tune                       # only fine-tunes the setup in use: threads, cache policy, speculation, draft length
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

## Finding the best setup: `hybrid auto`

Several recent papers read less from the SSD, each in its own way. They are all options here, and `hybrid auto` finds
out which one is best on your PC:

1. It builds or downloads the engines it needs (`hybrid install-engine`; needs CMake and a C++ compiler).
2. It drops every combination that makes no sense or cannot run, and says why. `--dry-run` stops here.
3. It measures the rest with your model. Setups that keep the model's output the same come first. One that changes the
   output only wins if it is more than 10% faster **and** its perplexity is at most 2% worse (`--max-loss`).
4. It fine-tunes the winner (threads, speculation, draft length). `hybrid serve` uses the result from then on.

`--same-output` leaves out everything that changes the output. `--text your_chats.txt` calibrates and checks quality on
your own text, which is much better than the short built-in one. Results are kept, so a stopped run continues.

| `--store`: where the experts live | Output | Needs |
|---|---|---|
| `mmap` (default): stock llama.cpp, GPU expert cache, hot-expert lock | same | |
| `exact`: whole experts, read in parallel past the Windows page cache into a RAM cache (as in SSD-LLaMA) | same | engine |
| `paged`: PagedMoE, 2611.03173; experts stored as bitplanes, precision chosen per expert before reading (`--bits 3`) | changes | engine, pack |
| `apro`: APRO-MoE, 2612.16084; the low bits of *every* expert stay in RAM, the busiest get the rest | changes | engine, pack |
| `inferssd`: InferSSD (SSD-LLaMA, 2609.18110), its authors' own program | same | download |

| `--route`: how experts are picked | Output | |
|---|---|---|
| `all` (default): the model's own routing | same | |
| `keep`: KEEP, 2611.36547; the answer only uses the experts that the prompt predicts (`--keep 0.25`) | changes | engine |
| `cecar`: CECAR, 2611.20119; leans to experts already in RAM and skips weak ones that are not | changes | engine |

**What combines** (`hybrid methods` prints this list, and what can run with your model and PC):

| | all | keep | cecar | speculation, `--experts`, KV types | GPU expert cache, hot-expert lock |
|---|---|---|---|---|---|
| mmap | yes | yes | no: only Windows knows what is in RAM | yes | yes |
| exact | yes | yes | yes | yes | no: it has its own cache |
| paged | yes | yes | yes | yes | no: it has its own cache |
| apro | yes | no: nothing is read from the SSD, so nothing is saved | no: same reason | yes | no: it has its own cache |
| inferssd | yes | no: own router | no: own router | no: sets this up itself | no: it has its own cache |

`keep` and `cecar` exclude each other, and so do `paged` and `apro`. `requant` and `prune` go with everything.

- `hybrid pack` writes the bitplanes `paged` and `apro` need: a second copy of the experts, about as large as the
  experts themselves. `auto` only makes one by itself when it is small; `--pack` makes it do so anyway.
- `hybrid calibrate` learns KEEP's prompt-to-answer map and CECAR's eviction from sample text. `auto` does this itself.
- **APRO-MoE does not fit Ergo on a normal PC**: even 1 bit of every expert is about 134 GB of RAM. It is there for smaller models.
- The engine runs all experts on the CPU. The GPU tier for hot experts that KEEP and APRO-MoE also describe is not
  built. [engine/README.md](engine/README.md) lists every difference from the papers.
- The engine reads experts without a gate (Ergo) and SiLU-gated ones (Qwen, DeepSeek and others).
- **On Windows, all of these count against the memory Windows can promise to programs** (the commit limit), and so does
  GPU memory. With many programs open that can be far less than the free RAM. The launcher keeps to it and says so;
  closing programs or a larger page file gives more cache. `mmap` depends on it least.
- InferSSD keeps a prompt cache on disk, in `state\inferssd\home`.

**What to expect.** Tested on a synthetic 46 GB model with Ergo's layer sizes and random weights, 64 GB RAM, 16 GB GPU
and an NVMe drive, with other programs open:

| | mmap | exact | paged 2-bit |
|---|---|---|---|
| prompt, most experts read from the SSD | 23 tokens/s | 70 tokens/s | 80 tokens/s |
| answer, most experts already in RAM | 27 tokens/s | 20 tokens/s | 17 tokens/s |

So the new stores win when the SSD is the bottleneck and lose when the experts are cached. In the full `auto` run on
that model stock llama.cpp won, and InferSSD, KEEP and CECAR were not faster. Ergo reads about 17 GiB of experts per
token, so there the SSD should matter much more, but **none of this has been measured on the real Ergo yet**, and random
weights say nothing about quality. That is what `hybrid auto` is for.

## Removing models

```
hybrid models                              # entries, folders and sizes
hybrid remove                              # shows the list and asks which one
hybrid remove Ergo-Uncensored              # its files and its entry
hybrid remove Ergo-Uncensored --only download   # just the safetensors, once the GGUF is built (or: gguf, copy)
hybrid remove Ergo-Uncensored --keep-files # forget the entry, delete nothing
hybrid remove <folder>                     # model files in a folder that has no entry
```

Files are deleted for good (no recycle bin), so it lists them and asks first; `--dry-run` only lists, `--yes` skips
the question. Only model files the launcher knows are deleted, with the packs and calibration made from them: other files in the folder stay. It refuses while a
running program is using the model.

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
| REAP (2510.13999), 2611.07654 | `prune`: drops experts by mean activation strength (never by frequency alone); warns when the profile comes from the built-in text, because experts for other languages and topics would be lost | experimental |
| SSD-LLaMA (2609.18110), PagedMoE (2611.03173), APRO-MoE (2612.16084), KEEP (2611.36547), CECAR (2611.20119) | `--store` and `--route`, compared by `hybrid auto` | experimental |
| LLMA (2304.04487), MoESD (2505.19645) | `--spec ngram` / `--spec draft` with short drafts (MoE verification loads more experts) | experimental |
| 2610.34440, 2610.15417 | `--draft-max`: the best draft length depends on the PC, so `auto` and `tune` measure it | experimental |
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
then whatever `hybrid auto` finds on your PC, and the experimental expert reductions.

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
  (`--cuda 12.4` for older drivers). After an update, `install-engine` (or `auto`) builds the engine for the new release.
- VRAM numbers come from CUDA itself (`llama-server --list-devices`); nvidia-smi over-reports "used" on Windows.
- The previous version is kept as `hybrid_llm.v1.py`.
