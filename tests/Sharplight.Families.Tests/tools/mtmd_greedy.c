// Greedy continuation of a raw multimodal prompt with llama.cpp's libmtmd: the prompt text (no chat template applied) holds libmtmd's media marker
// <__media__> where the image goes; libmtmd expands it (slices, separators) and evaluates the chunks, then N tokens are decoded greedily (argmax of
// the logits) and printed as ids, one line; the prompt's row count and the decoded text go to stderr.
//
// Build against a llama.cpp build (HEAD):
//   cc -O2 -o mtmd_greedy mtmd_greedy.c -I$L/include -I$L/ggml/include -I$L/tools/mtmd \
//      -L$L/build/bin -lmtmd -lllama -lggml -lggml-base -Wl,-rpath,$L/build/bin
// Usage: mtmd_greedy <text.gguf> <mmproj.gguf> <image> <prompt.txt> <N> [threads]
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

int main(int argc, char ** argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: %s <text.gguf> <mmproj.gguf> <image> <prompt.txt> <N> [threads]\n", argv[0]);
        return 1;
    }

    int threads = argc > 6 ? atoi(argv[6]) : 16;
    int n_new = atoi(argv[5]);
    FILE * pf = fopen(argv[4], "rb");
    if (!pf) {
        fprintf(stderr, "cannot read %s\n", argv[4]);
        return 1;
    }
    fseek(pf, 0, SEEK_END);
    long len = ftell(pf);
    fseek(pf, 0, SEEK_SET);
    char * prompt = calloc(len + 1, 1);
    fread(prompt, 1, len, pf);
    fclose(pf);

    llama_backend_init();
    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    struct llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) {
        fprintf(stderr, "cannot load %s\n", argv[1]);
        return 1;
    }

    struct llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 8192;
    cparams.n_batch = 2048;
    cparams.n_threads = threads;
    cparams.n_threads_batch = threads;
    struct llama_context * lctx = llama_init_from_model(model, cparams);

    struct mtmd_context_params cp = mtmd_context_params_default();
    cp.use_gpu = false;
    cp.warmup = false;
    cp.n_threads = threads;
    mtmd_context * ctx = mtmd_init_from_file(argv[2], model, cp);
    if (!ctx) {
        fprintf(stderr, "cannot load %s\n", argv[2]);
        return 1;
    }

    struct mtmd_helper_bitmap_wrapper image = mtmd_helper_bitmap_init_from_file(ctx, argv[3], false, mtmd_helper_init_opt_default());
    if (!image.bitmap) {
        fprintf(stderr, "cannot read %s\n", argv[3]);
        return 1;
    }

    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    struct mtmd_input_text text = { prompt, strlen(prompt), true, true };   // add_special (BOS where the vocabulary adds one), parse_special
    const mtmd_bitmap * bitmaps[] = { image.bitmap };
    if (mtmd_tokenize(ctx, chunks, &text, bitmaps, 1) != 0) {
        fprintf(stderr, "tokenize failed\n");
        return 1;
    }

    llama_pos n_past = 0;
    if (mtmd_helper_eval_chunks(ctx, lctx, chunks, 0, 0, cparams.n_batch, true, &n_past) != 0) {
        fprintf(stderr, "eval failed\n");
        return 1;
    }
    fprintf(stderr, "prompt rows %d\n", (int) n_past);

    const struct llama_vocab * vocab = llama_model_get_vocab(model);
    int n_vocab = llama_vocab_n_tokens(vocab);
    char * out = calloc((size_t) n_new * 256 + 1, 1);
    size_t used = 0;
    for (int step = 0; step < n_new; step++) {
        const float * logits = llama_get_logits_ith(lctx, -1);
        int best = 0;
        for (int i = 1; i < n_vocab; i++) {
            if (logits[i] > logits[best]) {
                best = i;
            }
        }
        printf(step == 0 ? "%d" : " %d", best);
        int n = llama_token_to_piece(vocab, best, out + used, 255, 0, false);
        used += n > 0 ? (size_t) n : 0;
        llama_token t = best;
        struct llama_batch batch = llama_batch_get_one(&t, 1);
        if (llama_decode(lctx, batch) != 0) {
            fprintf(stderr, "decode failed\n");
            return 1;
        }
    }
    printf("\n");
    fprintf(stderr, "text: %s\n", out);
    return 0;
}
