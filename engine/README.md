# hx: SSD-streaming and routing methods for llama.cpp

`hybrid install-engine` downloads the llama.cpp source of the installed release, runs `patch.py` on it, builds only
llama.cpp's own library and `hx-pack`, and puts them in a copy of the installed build (`state\engine\<release>`).
The server and the CUDA backend stay the official ones, so no CUDA toolkit is needed. If the source of a newer release
no longer fits the patch, the build stops and the launcher goes on with stock llama.cpp.

Without `HX_INDEX` in the environment the library behaves exactly like the original.

| File | |
|---|---|
| `hx-core.h` | unbuffered reads, index parser, bitplane format, AVX2 kernels |
| `hx.cpp`, `hx.h` | the runtime: RAM cache, parallel reads, KEEP, CECAR, PagedMoE, APRO-MoE, traces |
| `hx-pack.cpp` | writes the bitplane pack; fits KEEP's map and CECAR's scorers from a trace |
| `patch.py` | hooks the above into `build_moe_ffn` and `llama_context` |

## Where it differs from the papers

- **All experts run on the CPU.** KEEP and APRO-MoE also describe a tier of hot experts on the GPU; that is not built.
- **PagedMoE**: in a prompt batch, bits are divided over the distinct experts by their summed squared weights.
- **APRO-MoE**: uses the same nested bitplanes as PagedMoE instead of separate low/high codebooks per row.
- **KEEP**: the map is fitted with the second half of each text as "the answer", not on generated answers. With little
  data it leans towards ranking experts by use. The last layer never sees the prompt, so it stays unrestricted.
- **CECAR**: without fitted scorers, eviction falls back to a mix of recency and frequency.

## Environment

The launcher sets these. `HX_INDEX` (tensor list, see `hx-core.h`), `HX_MODE` = off, exact, paged or apro,
`HX_RAM_MIB`, `HX_IO` (reader threads), `HX_BITS`, `HX_KEEP` (share or auto), `HX_KEEP_T`, `HX_CECAR` (experts always
used), `HX_CECAR_M`, `HX_CECAR_NET`, `HX_APRO_LOW`, `HX_APRO_EVERY`, `HX_APRO_HALF`, `HX_APRO_GAIN`, `HX_TRACE`, `HX_STATS`.
