# sharplight-convert

Creates, inspects and maintains Sharplight model packages (`.slm`, see [docs/model-format.md](../../docs/model-format.md)): a
portable model (IR graphs and weights) plus optional precompiled artifact sets per device, in a code tier (driver-independent
kernels, e.g. SPIR-V) and a binary tier (driver pipeline cache).
Conversion, optimization and precompilation live in the `Sharplight.Package` library (the `PackageTools` service), which `sharplight pull` uses as well.

```sh
C="dotnet run -c Release --project samples/Sharplight.Convert --"

# GGUF, Hugging Face directory, ONNX or another package -> package without artifacts
$C convert ~/models/gguf/Qwen3-0.6B/Qwen3-0.6B-Q8_0.gguf qwen3.slm
$C convert model.onnx model.slm --shape pixel_values=-1x3x224x224   # --shape: generic ONNX importer with these input shapes
$C convert silero_vad_16k_op15.onnx silero.slm                       # no --shape: the registered importers (here Silero VAD's own)

# Add precompiled kernels (portable across drivers) and the driver pipeline cache of this GPU
$C precompile qwen3.slm --device vulkan:0 --tier code
$C precompile qwen3.slm --device vulkan:0 --tier binary

# Kernels for a GPU that is not here: export its profile where it is, or use a shipped one
$C profile --device vulkan:0 -o my-gpu.json
$C profile --list
$C precompile qwen3.slm --profile my-gpu.json
$C precompile qwen3.slm --profile nvidia-no-matrix
# CUDA: known NVIDIA GPU models need no export (PTX for an RTX 4090 on a machine without one)
$C precompile qwen3.slm --profile cuda:rtx-4090
$C profile --known cuda:h100-sxm --driver 13.2 --optional-features library_gemm -o h100.json

# Inspect, remove artifacts, reclaim space
$C info qwen3.slm --entries
$C strip qwen3.slm --provider vulkan --tier binary
$C compact qwen3.slm

# Re-run the graph optimization on a package converted by an older pipeline (or with --no-optimize)
$C optimize old.slm
$C optimize old.slm -o optimized.slm

# Rebuild a package's graphs with this Sharplight from its stored weights and metadata (graph corrections, another KV cache type)
$C rebuild model.slm
$C rebuild model.slm --kv-type q8_0 -o model-q8kv.slm

# Re-quantize the weights (f16 / bf16 / q8_0 -> q4_k), keeping the embedding table at q6_k
$C quantize model-f16.slm -t q4_k --tensor-type 'token_embedding=q6_k' -o model-q4_k.slm
# llama.cpp's Q4_K_M mix, with an importance matrix from llama-imatrix
$C quantize model-f16.slm -t Q4_K_M --imatrix imatrix.gguf -o model-q4_k_m.slm
# The importance matrix computed by the engine itself (llama-imatrix's pass; --device cuda:0 runs it on a GPU), then a 2-bit mix with it
$C imatrix model-f16.slm -f calibration.txt -o imatrix.gguf
$C quantize model-f16.slm -t IQ2_M --imatrix imatrix.gguf -o model-iq2_m.slm   # or in one go: --calibrate calibration.txt
```

| Command | Meaning |
| --- | --- |
| `convert <src> <dst>` | Builds the model and writes it. `--kv-type`, `--ctx` and `--mmproj` shape LLM graphs (a `.slm` source keeps its KV cache type unless `--kv-type` is given, which rebuilds its graphs); `--shape` sets ONNX input shapes; `--no-optimize` skips the graph optimization. The artifact sets of an `.slm` source are kept unless `--drop-artifacts`. A source with paired models (a Qwen2.5-Omni folder's talker and token2wav, the TTS and token2wav set beside a MiniCPM-o GGUF) also gets them as `<dst name>.speech-generator.slm` / `.speech-decoder.slm` beside the package, so it keeps its own voice (`--no-paired`: the model alone; docs/model-format.md "Paired models"). |
| `rebuild <slm>` | Rebuilds the stored graphs with this Sharplight's architecture adapters from the package's weights and metadata (no GGUF / Hugging Face source needed) and rewrites it, in place or into a new package (`-o`). `--kv-type` / `--ctx` change the KV cache type / context the graphs are built for (default: the recorded ones); weights and attachments are kept, artifact sets too unless `--drop-artifacts`. Packages translated from ONNX cannot be rebuilt. See docs/model-format.md "Rebuilding packages". |
| `optimize <slm>` | Runs the device-independent graph optimization over a package's stored graphs and rewrites it, in place or into a new package (`-o`); weights, description, attachments and artifact sets are kept (`--drop-artifacts` drops the sets). A package that already carries the current pipeline id is left unchanged unless `--force`; `--passes` prints per-pass statistics. |
| `quantize <slm> -t <type>` | Re-quantizes the product weights (MatMul / MatMulId) and embedding tables to f32, f16, bf16, q8_0, q6_k, q5_k, q5_1, q5_0, q4_k, q4_1, q4_0, q3_k, q2_k, iq4_nl, iq4_xs or f8e4m3_b32 with ggml's quantizers (byte-identical to `llama-quantize --pure`), in place or into `-o`. A llama.cpp mix name (`Q4_K_M`, `Q5_K_M`, `Q3_K_M`, `Q4_K_S`, `IQ4_XS`, ...; `--mix` for names that are also types, e.g. `-t q6_k --mix`) chooses per weight as `llama-quantize` without `--pure` (`--output-tensor-type`, `--token-embedding-type`); `--imatrix file` (llama-imatrix GGUF or `.dat`) uses ggml's importance-weighted quantizers; `--calibrate text.txt` computes the importance matrix first, as `imatrix` does. `--tensor-type REGEX=TYPE` / `--keep REGEX` choose per weight (first match wins, `--keep` first), `--no-embeddings` keeps tables, `--allow-upcast` converts weights that are already narrower; llama.cpp's per-architecture rules and exclusions (GLM-5-Next, Raon-1 mini, Muse Spark, ...) follow the package's source architecture (`--source-arch NAME` for packages converted before it was stored); `--dry-run --list` shows every decision. Artifact sets are dropped unless `--keep-artifacts` (precompile the result). |
| `imatrix <slm> -f text.txt` | Computes an importance matrix as `llama-imatrix` does: the package's prompt pass on the CPU (or `--device cuda:0` / `vulkan:0`, summed on the GPU) over chunks of `--chunk` (512) tokens of the text (each a fresh context, the first token BOS where the tokenizer adds one; `--chunks N` limits them), summing per product weight and input column the squared activations (per expert for expert banks; the output head only with `--process-output`). Writes llama.cpp's GGUF imatrix format (`-o`, default `imatrix.gguf`), which `quantize --imatrix` and `llama-quantize` read. |
| `profile --device provider:index` | Prints (or writes with `-o`) the device profile: what kernel code generation depends on. `--disable-features` leaves features out; `--list` / `--show <name>` show the shipped profiles (`rtx-pro-6000-blackwell`, `nvidia-no-matrix`, `radv-raphael`, `llvmpipe`, each exported from a real device) and the known device models of the providers. `--known provider:model [--driver version] [--optional-features ...]` builds the profile of a known model without having it (CUDA: every model of `profile --list`, Turing to Blackwell; `--driver` is the target's CUDA version, default 13.0; `library_gemm` when the target has cuBLASLt). |
| `info <slm>` | Version, sections, graphs, properties, weights, artifact sets; `--weights`, `--entries`, `--nodes <graph>` list details. |
| `precompile <slm> --device provider:index` | Compiles every graph on the device and appends the artifact sets of `--tier code\|binary\|all`: LLM decode / multimodal / vision graphs, the serving batch decoder (`--slots`, `--kv-tokens`), embed and classify graphs, ONNX graphs (`--bound`). Use the `--ctx`/`--batch`/`--slots`/`--disable-features` the model will run with. Uses a fresh kernel cache unless `--use-kernel-cache`. |
| `precompile <slm> --profile file\|name\|provider:model` | The same without the device: lowers and compiles the code tier (SPIR-V, PTX) for a device profile, a shipped profile or a known device model (`cuda:rtx-4090`, default target machine). No driver is loaded. |
| `artifacts <model>` | Which stored artifact sets (package, or artifact store for other model files) each device (`--device`, default all) would use, which are stale and why (driver / OS build, kernel ABI, compiler, GPU), and what a load would compile. |
| `prune <slm>` | Removes sets that are stale on the devices checked and usable on none; `--dry-run` lists them, `--compact` reclaims the space. Run `precompile` first to replace them. |
| `strip <slm>` | Removes artifact sets, optionally only of `--provider` / `--tier`; `--compact` also reclaims the space. |
| `compact <slm>` | Rewrites the file without replaced or stripped sets. |

Loading a package (`sharplight qwen3.slm`) consults every stored set whose descriptor matches the device and compiles the rest.
