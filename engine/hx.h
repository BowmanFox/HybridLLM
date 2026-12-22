// hx: expert streaming and routing methods for llama.cpp. See hx.cpp and engine/README.md.
#pragma once
#include "ggml.h"
struct llama_ubatch;
bool hx_layer(int il, int64_t n_expert, int64_t n_embd);                  // is this layer one of ours?
bool hx_routes();                                                         // KEEP, CECAR, or a trace is on
bool hx_stores();                                                         // hx reads and runs the experts itself
bool hx_traces();
int  hx_n_used(int n_expert_used, int n_expert, int real);                // warmup must not touch every expert
ggml_tensor * hx_route(ggml_context * ctx, ggml_tensor * scores, int k, int il);
// type_op: 0 = squared relu without a gate, 1 = silu gate * up
ggml_tensor * hx_experts(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * weights,
                         int act, float clampv, bool has_gate, int64_t n_embd, int il);
ggml_tensor * hx_trace(ggml_context * ctx, ggml_tensor * weighted, ggml_tensor * ids, int il);
void hx_begin(const llama_ubatch & ubatch);
void hx_end();
