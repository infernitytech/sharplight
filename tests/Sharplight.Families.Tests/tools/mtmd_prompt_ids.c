// The token layout libmtmd gives a raw multimodal prompt (issue #167): the prompt text (no chat template applied) holds libmtmd's media marker
// <__media__> where each image goes; libmtmd expands it (begin / end tokens, Kimi K3.1's "image WxH<|media_content|>" text, slices) into chunks.
// Prints one line of ids: text tokens as their ids, every image row as -1. Nothing is evaluated (the text model is loaded for its vocabulary).
//
// Build against a llama.cpp build (HEAD):
//   cc -O2 -o mtmd_prompt_ids mtmd_prompt_ids.c -I$L/include -I$L/ggml/include -I$L/tools/mtmd \
//      -L$L/build/bin -lmtmd -lllama -lggml -lggml-base -Wl,-rpath,$L/build/bin
// Usage: mtmd_prompt_ids <text.gguf> <mmproj.gguf> <prompt.txt> <image>...
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

int main(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s <text.gguf> <mmproj.gguf> <prompt.txt> <image>...\n", argv[0]);
        return 1;
    }

    FILE * pf = fopen(argv[3], "rb");
    if (!pf) {
        fprintf(stderr, "cannot read %s\n", argv[3]);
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

    struct mtmd_context_params cp = mtmd_context_params_default();
    cp.use_gpu = false;
    cp.warmup = false;
    mtmd_context * ctx = mtmd_init_from_file(argv[2], model, cp);
    if (!ctx) {
        fprintf(stderr, "cannot load %s\n", argv[2]);
        return 1;
    }

    int n_images = argc - 4;
    const mtmd_bitmap ** bitmaps = calloc((size_t) n_images, sizeof(*bitmaps));
    for (int i = 0; i < n_images; i++) {
        struct mtmd_helper_bitmap_wrapper image = mtmd_helper_bitmap_init_from_file(ctx, argv[4 + i], false, mtmd_helper_init_opt_default());
        if (!image.bitmap) {
            fprintf(stderr, "cannot read %s\n", argv[4 + i]);
            return 1;
        }
        bitmaps[i] = image.bitmap;
    }

    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    struct mtmd_input_text text = { prompt, strlen(prompt), true, true };   // add_special (BOS where the vocabulary adds one), parse_special
    if (mtmd_tokenize(ctx, chunks, &text, bitmaps, (size_t) n_images) != 0) {
        fprintf(stderr, "tokenize failed\n");
        return 1;
    }

    int first = 1;
    for (size_t c = 0; c < mtmd_input_chunks_size(chunks); c++) {
        const mtmd_input_chunk * chunk = mtmd_input_chunks_get(chunks, c);
        if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t n = 0;
            const llama_token * ids = mtmd_input_chunk_get_tokens_text(chunk, &n);
            for (size_t i = 0; i < n; i++, first = 0) {
                printf(first ? "%d" : " %d", ids[i]);
            }
        } else {
            size_t n = mtmd_input_chunk_get_n_tokens(chunk);
            for (size_t i = 0; i < n; i++, first = 0) {
                printf(first ? "-1" : " -1");
            }
        }
    }
    printf("\n");
    return 0;
}
