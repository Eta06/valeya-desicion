// Score up to eight independent continuations with the pinned llama.cpp b13171 runtime.
#include <llama.h>
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <cstring>
#include <memory>

namespace {
constexpr int kCapacity = 2048;
constexpr int kBranches = 8;
struct Session {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    llama_batch batch{};
    int width = 0;
    int vocab = 0;
    ~Session() {
        if (batch.token) llama_batch_free(batch);
        if (ctx) llama_free(ctx);
        if (model) llama_model_free(model);
    }
};
}

extern "C" void* start_reader(const char* file, int32_t * profile, int layers) {
    if (!file || !profile || layers < 0) return nullptr;
    llama_backend_init();
    auto s = std::make_unique<Session>();
    auto params = llama_model_default_params();
    params.n_gpu_layers = layers;
    params.load_mode = LLAMA_LOAD_MODE_MMAP;
    s->model = llama_model_load_from_file(file, params);
    if (!s->model) return nullptr;
    auto p = llama_context_default_params();
    p.n_ctx = kCapacity;
    p.n_batch = kCapacity;
    p.n_ubatch = 512;
    p.n_seq_max = kBranches;
    p.kv_unified = true;
    p.n_threads = 5;
    p.n_threads_batch = 5;
    p.pooling_type = LLAMA_POOLING_TYPE_NONE;
    p.embeddings = false;
    p.n_outputs_max = kBranches;
    p.n_outputs_max_per_seq = 1;
    p.no_perf = true;
    s->ctx = llama_init_from_model(s->model, p);
    if (!s->ctx) return nullptr;
    s->batch = llama_batch_init(kCapacity, 0, kBranches);
    if (!s->batch.token || !s->batch.pos || !s->batch.seq_id || !s->batch.n_seq_id || !s->batch.logits) return nullptr;
    profile[0] = s->width = llama_model_n_embd_out(s->model);
    profile[1] = s->vocab = llama_vocab_n_tokens(llama_model_get_vocab(s->model));
    profile[2] = llama_model_n_layer(s->model);
    profile[3] = llama_model_n_params(s->model) / 1000000;
    return s.release();
}

extern "C" int test_piece(void* ptr, int id, const char * word) {
    if (!ptr || !word) return -3;
    auto& s = *static_cast<Session*>(ptr);
    if (id < 0 || id >= s.vocab) return -1;
    char text[256];
    const int n = llama_token_to_piece(llama_model_get_vocab(s.model), id, text, 255, 0, true);
    return n == int(std::strlen(word)) && std::memcmp(text, word, n) == 0 ? 0 : -2;
}

// Consolidate the left prefix once. A suffix token can see only its own sequence.
extern "C" int read_tokens(void* ptr, int n, const int32_t * tokens, const int32_t * pos,
            const int32_t * owner, int branches, const int32_t * ends,
            int n_ids, const int32_t * ids, float * scores) {
    if (!ptr || !tokens || !pos || !owner || !ends || !ids || !scores) return -7;
    auto& s = *static_cast<Session*>(ptr);
    if (n <= 0 || n > kCapacity || branches < 1 || branches > kBranches ||
        n_ids < 1 || n_ids > 256) return -1;
    for (int j=0;j<n_ids;j++) if (ids[j]<0 || ids[j]>=s.vocab) return -2;
    llama_memory_clear(llama_get_memory(s.ctx), false);
    auto& b = s.batch;
    b.n_tokens = n;
    int next[kBranches] = {};
    for (int i=0;i<n;i++) {
        const int v = owner[i];
        if (v < -1 || v >= branches || tokens[i]<0 || tokens[i]>=s.vocab) return -3;
        b.token[i] = tokens[i];
        b.pos[i] = pos[i];
        b.n_seq_id[i] = v < 0 ? branches : 1;
        for (int j=0;j<b.n_seq_id[i];j++) {
            const int k = v < 0 ? j : v;
            if (pos[i] != next[k]++) return -4;
            b.seq_id[i][j] = k;
        }
        b.logits[i] = false;
    }
    for (int j=0;j<branches;j++) {
        int i = ends[j];
        if (i<0 || i>=n || owner[i]!=j || pos[i]+1!=next[j]) return -5;
        b.logits[i] = true;
    }
    int err = llama_decode(s.ctx, b);
    if (err != 0) return -20 - std::abs(err);
    llama_synchronize(s.ctx);
    for (int j=0;j<branches;j++) {
        const float * logits = llama_get_logits_ith(s.ctx, ends[j]);
        if (!logits) return -6;
        for (int k=0;k<n_ids;k++) scores[j*n_ids+k] = logits[ids[k]];
    }
    return 0;
}
extern "C" void stop_reader(void* ptr) {
    if (!ptr) return;
    delete static_cast<Session*>(ptr);
    llama_backend_free();
}
