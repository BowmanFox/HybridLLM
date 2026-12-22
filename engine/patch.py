"""Adds hx to a llama.cpp source tree: patch.py <tree>. Stops without touching anything if the source changed too much."""
import pathlib, shutil, sys

HERE = pathlib.Path(__file__).resolve().parent
EDITS = {
    "src/CMakeLists.txt": [("    llama-moe-cache.cpp\n", "    llama-moe-cache.cpp\n    hx.cpp\n"),
                           ("find_package(Threads REQUIRED)\n",
                            "find_package(Threads REQUIRED)\nadd_executable(hx-pack hx-pack.cpp)\n"
                            "target_link_libraries(hx-pack PRIVATE ggml-base Threads::Threads $<$<BOOL:${WIN32}>:shell32>)\n"
                            "target_compile_features(hx-pack PRIVATE cxx_std_17)\n")],
    "src/llama-context.cpp": [
        ('#include "llama-context.h"\n', '#include "llama-context.h"\n#include "hx.h"\n'),
        ("    const auto status = graph_compute(res->get_gf(), ubatch.n_tokens > 1);\n",
         "    if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT) { hx_begin(ubatch); }\n"
         "    const auto status = graph_compute(res->get_gf(), ubatch.n_tokens > 1);\n"),
        ("llama_context::~llama_context() {\n", "llama_context::~llama_context() {\n    hx_end();\n"),
    ],
    "src/llama-graph.cpp": [
        ('#include "llama-graph.h"\n', '#include "llama-graph.h"\n#include "hx.h"\n'),
        ("    // select experts\n    ggml_tensor * selected_experts = selected_experts_in;\n",
         "    const bool hx_on = cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && hx_layer(il, n_expert, n_embd);\n"
         "    if (hx_on && hx_stores()) {\n"
         "        n_expert_used = hx_n_used(n_expert_used, n_expert, hparams.n_expert_used(il));\n    }\n"
         "    // select experts\n    ggml_tensor * selected_experts = selected_experts_in;\n"
         "    if (hx_on && hx_routes() && selected_experts == nullptr && n_expert_used < n_expert) {\n"
         "        // probabilities saturate, logits do not: rank by the logits where the model allows it\n"
         "        selected_experts = hx_route(ctx0, selection_probs == probs ? logits : selection_probs, n_expert_used, il);\n    }\n"),
        ("    ggml_tensor * experts = cache.slots == nullptr ?\n",
         "    ggml_tensor * experts = hx_on && hx_stores() && !weight_before_ffn && !up_exps_b && !down_exps_b && !gate_exps_b && !gate_up_exps_b && loras->empty() ?\n"
         "        hx_experts(ctx0, cur, selected_experts, weights,\n"
         "                   type_op == LLM_FFN_RELU_SQR ? 0 : type_op == LLM_FFN_SILU && hparams.swiglu_clamp_exp[il] <= 1e-6f ? 1 : -1,\n"
         "                   hparams.relu_clamp, gate_exps || gate_up_exps, n_embd, il) :\n"
         "        cache.slots == nullptr ?\n"),
        ('        cb(experts, "ffn_moe_weighted", il);\n    }\n\n    ggml_build_forward_expand(gf, experts);\n',
         '        cb(experts, "ffn_moe_weighted", il);\n    }\n\n    ggml_build_forward_expand(gf, experts);\n'
         "    if (hx_on && hx_traces()) {\n        ggml_build_forward_expand(gf, hx_trace(ctx0, experts, selected_experts, il));\n    }\n"),
    ],
}


def main() -> None:
    tree = pathlib.Path(sys.argv[1])
    out = {}
    for name, edits in EDITS.items():
        text = (tree / name).read_text(encoding="utf-8")
        if "hx.cpp" in text or '#include "hx.h"' in text:
            continue
        for old, new in edits:
            if text.count(old) != 1:
                sys.exit(f"patch does not fit {name}: {old.strip().splitlines()[0]!r} found {text.count(old)} times")
            text = text.replace(old, new)
        out[name] = text
    for name, text in out.items():
        (tree / name).write_text(text, encoding="utf-8", newline="\n")
    for f in ("hx.h", "hx.cpp", "hx-core.h", "hx-pack.cpp"):
        shutil.copy(HERE / f, tree / "src" / f)


main()
