# Handoff for Claude Code

Paste into Claude Code, run from this folder:
"Read HANDOFF.md and README.md, then continue getting Amazon Ergo running with hybrid_llm.py."

## Goal
Run Amazon Ergo (1.1T MoE, 55B active, 256 routed experts + 1 shared, 8 active) locally on a desktop PC with
one 16 GB GPU, 64 GB RAM and a fast NVMe drive for the GGUF (SATA QLC is too slow for streaming).

## State as of 2026-12-10 (v2.1): default model is OpenUncensored/Ergo-Uncensored, converted from scratch
- The default model is OpenUncensored/Ergo-Uncensored (safetensors only: 65 shards, 626 GB, MXFP4 experts + BF16) and
  the GGUF is built FROM SCRATCH inside HybridLLM (not by patching the stock GGUF).
- hybrid_llm.py v2.1 handles safetensors repos: `plan` (pins the commit, picks folders), `download` (hf CLI or
  built-in), `convert` (llama.cpp's convert_hf_to_gguf.py for the installed tag b12939, private venv in
  state\convert, staging folder, header check, then the normal plan), `compare` (tensor-by-tensor GGUF diff).
- Order: `hybrid plan`, `hybrid download`, `hybrid convert` (estimate 30-60 min, writes 622 GB), then bench-disk / serve.
- Verified on a tiny Ergo-shaped model (real tokenizer, 4 layers, 16 experts): convert through the launcher gives
  the same tensor names/types/metadata as the stock GGUF, loads in b12939 and generates. NOT yet verified: the
  real 626 GB conversion (runtime, peak RAM ~15-18 GB is an estimate).
- Reviewed 2026-12-10 by 4 reviewers + a break-tester + a skeptic per finding; about 20 confirmed problems fixed
  the same day: finished conversions are remembered (hybrid-convert.json next to the GGUF + "built" in plan.json),
  all-or-nothing swap with a DONE.json marker in .converting, foreign-GGUF / same-folder / odd-file-name /
  Python-file guards, absolute folders, stale files after a repo change, Ctrl+C / Ctrl+Break cleanup, 0-byte files.
- A second review round re-tested every fix (all confirmed) and found smaller gaps, fixed too: per-repo memory in
  state\sources.json (folders, commit, requantized copy survive planning another model or a swapped plan.json),
  stale .part files after a repo change, a finished-but-unmoved conversion is never deleted on an option mismatch,
  Ctrl+C held off during the final swap, Ctrl+C works during verify / compare / bench-disk / hf download,
  fatal download errors (401/403/404/disk full) stop at once, `--verify` covers the small files.
- Known and left alone (old v1 behaviour, GGUF-repo download only): `hybrid download` of a GGUF repo asks for
  'main' on every run, so a repo that changes between a stop and a resume can mix two versions; no --verify there.
- The converter environment is already built in state\convert (Python 3.14, torch 2.11.0+cpu, 2026-12-10).
- Not a bug but good to know: a running llama-server does not block replacing its GGUF files on Windows;
  `hybrid serve` with expert pinning (and compare / bench-disk) does, and the swap then rolls back cleanly.
- Converter facts that bit during research: llama.cpp's requirements file pins protobuf<5, which cannot load
  sentencepiece 0.2.3's pb2 (use protobuf==7.37.0; pinned list CONVERTER_PKGS). The converter is not resumable,
  opens all output shards up front, does not notice a truncated shard in --dry-run, and silently writes wrong
  tokenizer metadata if tokenizer.json / chat_template.jinja are missing. hf CLI 2.3.0 has no byte-level resume.
- Model-card claim vs. files: the card says only 39 `wo` tensors (blocks 14-52) differ from stock; against
  Amazon-FMR/Ergo's current main, shards 20-57 (layers 18-55) differ. Amazon's main moved on 2026-12-04, after
  the stock GGUF was made, so this is not conclusive. After converting, `hybrid compare --against <stock GGUF folder>
  --skip-experts` shows exactly which tensors differ from the stock GGUF.

## State as of 2026-12-02 (v2)
- Real model facts (read from the shard headers): 64 layers, 1 dense lead layer, 63 MoE layers;
  experts 4352 MiB per up/down tensor per layer (MXFP4) = 34 MiB per expert per layer; attention (qkv+out),
  shared experts, dense FFN, output and token_embd are BF16 (38.8 GiB read every token);
  SWA window 512 on 48 of 64 layers; gating sigmoid with exp_probs_b; expert_weights_scale 2.828.
- hybrid_llm.py v2 is written and tested. llama.cpp b12939 (CUDA 13.5) is installed in state\llama.cpp.
  Every command ran end-to-end against that real build on a tiny model with Ergo's exact tensor layout
  (4 layers, 16 experts, MXFP4 experts, BF16 dense): serve (default + --experts/--kv turbo/--spec ngram/
  --threads pcores/--cpu-share), bench, profile (real imatrix per-expert counts), serve with pinning, prune +
  serving the pruned model, quality (perplexity: experts=1 +9.2%, kv turbo +2.0%), tune, requant (experts byte-
  identical, BF16 -> q8_0, router/expert norms stay f32). Not yet run on the real 622 GB model (download pending).
- State moved from %LOCALAPPDATA% to state\ next to the script (MSIX redirect hid it from normal terminals).
- Free VRAM is read from CUDA instead of nvidia-smi, which over-reports usage.
- v1 is kept as hybrid_llm.v1.py.

## Verified llama.cpp facts (master, Dec 2 2026)
- --cpu-moe, -ot, --moe-cache-mib, --moe-cache-cpu-share, --load-mode auto|none|mmap|mlock|mmap+mlock|dio,
  --repack/--no-repack (repack copies weights to RAM - must be off), --cache-reuse, --cache-ram (MiB, default 8192),
  --ctx-checkpoints, --prio, -C/--cpu-mask, --cpu-strict, --override-kv KEY=TYPE:VALUE, --fit (default on).
- Speculative: --spec-type none|draft-simple|draft-eagle3|draft-mtp|draft-dflash|draft-dspark|...|ngram-simple|
  ngram-map-k|ngram-map-k4v|ngram-mod|ngram-cache; -md; --spec-draft-n-max. --draft-max/--draft-min were REMOVED
  (v1 passed them - fixed).
- KV types: f32 f16 bf16 f8_e4m3 q8_0 q4_0 q4_1 iq4_nl q5_0 q5_1. No TurboQuant/PolarQuant type merged; quantized
  K/V get a Hadamard rotation (PR #31073 area). Ergo has no MTP layers.
- llama-imatrix GGUF output stores per-expert counts ("<tensor>.counts", [1, n_expert]) and in_sum2.

## Next steps
1. `hybrid plan` + `hybrid download`. Close VRAM-heavy apps first.
2. (done) `hybrid install-llama` - rerun to get newer builds.
3. `hybrid plan`, `hybrid bench-disk`, `hybrid requant` (writes a q8_0-dense copy, experts byte-copied; check the
   llama-quantize command it prints - --tensor-type with the experts' own type should make it copy them).
4. `hybrid serve --verbose`, `hybrid bench`, then `hybrid profile`, `hybrid tune`.
5. Correct make_plan's speed model with the measured numbers.
