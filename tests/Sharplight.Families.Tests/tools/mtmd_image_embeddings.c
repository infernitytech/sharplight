// Writes llama.cpp's (libmtmd) embeddings of one image (or audio file: the first audio chunk, #882) to a binary file: int32 rows, int32 width,
// then rows x width float32.
// The text model is only memory-mapped for its vocabulary and width (no layer runs), so a cut or quantized text GGUF of the same model works.
//
// Build against a llama.cpp build (HEAD):
//   cc -O2 -o mtmd_image_embeddings mtmd_image_embeddings.c -I$L/include -I$L/ggml/include -I$L/tools/mtmd \
//      -L$L/build/bin -lmtmd -lllama -lggml -lggml-base -Wl,-rpath,$L/build/bin
// Usage: mtmd_image_embeddings <text.gguf> <mmproj.gguf> <image> <out.bin> [threads]
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

int main(int argc, char ** argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s <text.gguf> <mmproj.gguf> <image> <out.bin> [threads]\n", argv[0]);
        return 1;
    }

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
    cp.n_threads = argc > 5 ? atoi(argv[5]) : 16;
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
    struct mtmd_input_text text = { mtmd_default_marker(), strlen(mtmd_default_marker()), false, true };
    const mtmd_bitmap * bitmaps[] = { image.bitmap };
    if (mtmd_tokenize(ctx, chunks, &text, bitmaps, 1) != 0) {
        fprintf(stderr, "tokenize failed\n");
        return 1;
    }

    int width = llama_model_n_embd_inp(model);
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks); i++) {
        const mtmd_input_chunk * chunk = mtmd_input_chunks_get(chunks, i);
        if (mtmd_input_chunk_get_type(chunk) != MTMD_INPUT_CHUNK_TYPE_IMAGE && mtmd_input_chunk_get_type(chunk) != MTMD_INPUT_CHUNK_TYPE_AUDIO) {
            continue;
        }

        if (mtmd_encode_chunk(ctx, chunk) != 0) {
            fprintf(stderr, "encode failed\n");
            return 1;
        }

        int rows = (int) mtmd_input_chunk_get_n_tokens(chunk);
        const float * embd = mtmd_get_output_embd(ctx);
        FILE * f = fopen(argv[4], "wb");
        fwrite(&rows, sizeof(int), 1, f);
        fwrite(&width, sizeof(int), 1, f);
        fwrite(embd, sizeof(float), (size_t) rows * width, f);
        fclose(f);
        printf("%d rows x %d\n", rows, width);
        return 0;
    }

    fprintf(stderr, "no image or audio chunk\n");
    return 1;
}
