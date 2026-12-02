# §295: Gemma 4 12B QAT q4_0 on Metal (#656)

- `profile_by_kernel.py <log> [n]`: sums a `SHARPLIGHT_MTL_PROFILE=1 SHARPLIGHT_PROFILE_TOP=5000 sharplight ... --bench N` log by kernel
  (layer numbers and node ids folded), per prefill / decode section.
- `dictation_requests.py <base url> <label>`: three streamed chat requests sharing a ~2.6K-token system prompt (60 synthetic style rules,
  json_schema response, temperature 0, thinking off), printing prompt / output tokens, TTFT and decode tok/s. Run it twice per server
  (the second run shows prefix reuse).

Commands (Mac mini, Apple M6; llama.cpp b12774 built with `cmake -B build -DGGML_METAL=ON`):

    sharplight gemma-4-12b-it-qat-q4_0.gguf --provider metal --ctx 8192 --kv-type q8_0 --bench 512
    sharplight gemma-4-12b-it-qat-q4_0.gguf --provider metal --ctx 8192 --kv-type q8_0 --batch 512 --bench 2048
    GGML_METAL_TENSOR_DISABLE=1 llama-bench -m gemma-4-12b-it-qat-q4_0.gguf -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 512 -n 64 -d 0,1024,4096
    sharplight serve gemma-4-12b-it-qat-q4_0.gguf --provider metal --ctx 8192 --kv-type q8_0 --slots 1 --listen http://127.0.0.1:18080
    llama-server -m gemma-4-12b-it-qat-q4_0.gguf -ngl 99 -fa on -c 8192 -ctk q8_0 -ctv q8_0 -np 1 --port 18081
