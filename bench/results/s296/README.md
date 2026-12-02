# §296: one-slot serving (#714) on Metal, Gemma 4 12B QAT q4_0 (#729)

- `shared_prompt_requests.py <base url> <label> [dict|long] [rounds]`: three streamed chat requests sharing §295's ~2.6K-token system
  prompt (temperature 0, thinking off), repeated `rounds` times (default 2). `dict`: json_schema reply, `max_tokens` 300 (~100-tokens
  replies). `long`: free-text letter, `min_tokens` 1300 / `max_tokens` 1400, so every reply runs past Gemma 4's 1024-key window. Prints
  prompt / cached (`usage.prompt_tokens_details.cached_tokens`) / output tokens, TTFT, total and decode tok/s.
- `serve_and_request.sh <sharplight binary> <label> <port> [serve args]`: starts the server, runs the modes in `MODES`, stops it.

Commands (Mac mini, Apple M6, 16 GB):

    MODES="dict long" ./serve_and_request.sh $SL s1 18729 --slots 1
    MODES=dict ./serve_and_request.sh $SL s4 18729 --slots 4                 # and --slots 4 --kv-tokens 16K
    MODES=long ROUNDS=1 ./serve_and_request.sh $SL sess 18729 --slots 1 --no-prefix-cache   # SessionBatchDecoder (decode A/B)
    MODES=long ./serve_and_request.sh $SL s1 18755 --slots 1               # #755: kept window of #745 (log: "166 blocks, 2 full windows")
