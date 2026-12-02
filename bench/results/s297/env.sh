# export DOTNET_ROOT=<dotnet install>

sl() { dotnet $SHARPLIGHT_REPO/samples/Sharplight.Cli/bin/Release/net11.0/Sharplight.Cli.dll "$@"; }
LB=~/src/llama.cpp-b12774/build/bin/llama-bench
Q8=~/models/gguf/Qwen3-0.6B/Qwen3-0.6B-Q8_0.gguf
Q4=~/models/gguf/Qwen3-0.6B/Qwen3-0.6B-Q4_K_M.gguf
L8=~/models/gguf/Llama-3.1-8B/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf
G12=~/models/gguf/gemma-4-12b-qat/gemma-4-12b-it-qat-q4_0.gguf
