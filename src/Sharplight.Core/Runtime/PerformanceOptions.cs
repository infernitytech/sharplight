namespace Sharplight.Runtime;

/// <summary>
/// Overrides of the engine's performance defaults for one load (<see cref="Tasks.TaskLoadOptions.Performance"/>, carried as
/// <see cref="CompileOptions.Performance"/>; #1966). Every property left null keeps the default the engine picks from the
/// <see cref="CompileOptions.MatrixPrecision"/> and the weight format, which is what the benchmarks measured; true or false forces the choice
/// for every product it applies to. These are the speed / precision trade-offs made default during the vLLM comparisons (#1480, #1483, #1558,
/// #1572, #1914, #1944): each stores an intermediate activation in 16 bits or fuses a step where the measured perplexity stayed within noise.
/// Loads that need float32 intermediates everywhere set them to false (or use <see cref="MatrixPrecision.Full"/>, which turns the bf16 stores
/// off as a whole). Batch-invariant loads (<see cref="CompileOptions.BatchInvariant"/>) keep their own rules: the residual stream and the fused
/// attention gate stay off there whatever is set here.
/// <para>
/// Precedence: a process-wide diagnostic switch of the same choice (<c>SHARPLIGHT_RESIDUAL_BF16</c>, <c>SHARPLIGHT_FP4_DUAL_BF16</c>,
/// <c>SHARPLIGHT_QKV_OUT_BF16</c>, <c>SHARPLIGHT_ATTN_GATE</c>; measurements only) wins over these properties, which win over the default.
/// Where a kernel cannot take a 16-bit form (backend, device or shape), the f32 form runs whatever is set. Today the stores are CUDA's
/// hand-written FP8 / NVFP4 / f16 GEMMs and prompt attention, and on Metal 4 tensor operations the residual stream
/// (<see cref="Bf16ResidualStream"/>, opt-in there: #2427); other backends ignore the properties.
/// </para>
/// </summary>
public sealed record PerformanceOptions
{
    /// <summary>The defaults (every property null).</summary>
    public static PerformanceOptions Default { get; } = new();

    /// <summary>
    /// Whether the residual stream between a transformer's sublayers is stored as bf16 at prompt sizes (#1483, #1944): the residual GEMM stores
    /// read and write it as bf16 and the row norms load it so, halving those bytes (an 8-bit mantissa for the hidden state, as vLLM's bf16
    /// residual). Null (default): on for FP8 / NVFP4 weights under every <see cref="MatrixPrecision"/> but <see cref="MatrixPrecision.Full"/>,
    /// on for f16 / bf16 weights only under <see cref="MatrixPrecision.Fast"/> / <see cref="MatrixPrecision.Reduced"/>. True: on for every
    /// store under every precision; false: the f32 stream. Metal (tensor operations, Apple M5 / M6; #2427): null keeps the f32 stream under
    /// every precision, true stores it as bf16 at the prompt steps whose o / down projections add the residual in their store — measured on
    /// an M6 with Qwen3-4B (MLX 4-bit): 2,048-token prefill +0.9 %, wikitext-2 perplexity 13.695 -> 13.700, too little to make it the default.
    /// </summary>
    public bool? Bf16ResidualStream { get; init; }

    /// <summary>
    /// Whether the dual gate / up NVFP4 GEMM stores its SiLU·mul product as bf16 and the down projection's FP4 rows are coded from those bf16
    /// rows (#1572, #1840; dense and expert-grouped MoE layers): half the bytes of the largest activation of a prompt step. Null (default): on
    /// under every precision (#1944, owners' decision Q83). False: the f32 product.
    /// </summary>
    public bool? Bf16GatedActivations { get; init; }

    /// <summary>
    /// Whether FP8, NVFP4 and f16 / bf16 weight GEMMs store the outputs that only an attention layer's fused q / k norm + RoPE + cache write and plain
    /// elementwise groups read (the q / k / v projections, a gated attention's output gate) as bf16 at prompt sizes (#1373, #1558, #1914; NVFP4,
    /// #1963: at every step). Null (default): FP8 and NVFP4 GEMMs under every precision but <see cref="MatrixPrecision.Full"/>, f16 / bf16 GEMMs only under
    /// <see cref="MatrixPrecision.Reduced"/>. True: every precision; false: f32 outputs.
    /// </summary>
    public bool? Bf16ProjectionOutputs { get; init; }

    /// <summary>
    /// Whether a gated attention output <c>o · sigmoid(gate)</c> (Qwen3.5 / 3.6 / 3.8's attention output gate) is computed in the epilogue of the
    /// CUDA prompt attention, which then writes the gated rows (or the output projection's E4M3 rows) instead of the attention's f32 rows (#1480).
    /// Null (default) or true: fused where the kernel can; false: a separate elementwise launch at every step.
    /// </summary>
    public bool? FusedAttentionGate { get; init; }

    /// <summary>
    /// Whether a reranker's attention (<see cref="Embeddings.ITextReranker"/>: decoder rerankers such as Qwen3-Reranker and cross-encoders) takes one
    /// f16 product per multiply-add (tensor-core flash attention) instead of the split-f16 products <see cref="MatrixPrecision.Strict"/> forms
    /// over f32 queries and keys (#2059): 3.4x faster attention, 30 % of a 50-candidate Qwen3-Reranker-0.6B call on an RTX 4090, with the
    /// reference logits as close as before (max error 5.0e-3 vs 6.2e-3). The rest of the graph keeps the load's precision.
    /// Null (default): on under every precision but <see cref="MatrixPrecision.Full"/>. True: on under every precision; false: the precision's rule.
    /// </summary>
    public bool? F16RerankerAttention { get; init; }

    /// <summary>
    /// Whether the causal-convolution windows of recurrent layers (the windows <see cref="Models.AdapterOptions.RecurrentStateType"/> lists: gated
    /// delta rule layers of Qwen3.5 / 3.6 / 3.8 and Gated DeltaNet, Mamba-1 / Mamba-2 / PLaMo-2, short-convolution, ...) are kept in bf16 beside an f32
    /// recurrent state (#2313, #2415; owner decision Q104). A 16-bit window holds every input tap rounded to bf16 once — the same as bf16 conv inputs,
    /// with no error that builds up over the steps — and halves the window's bytes per decode step (Qwen3.8-27B's 64-row conv on the RTX PRO 6000:
    /// 9.6 → 7.1 µs per launch from memory; in the step held at the 300 W cap ~13 → ~12 µs, below the step's noise, docs/benchmarks/2313.md
    /// §2313.5, so not the default). Null (default): the windows take the recurrent state type
    /// (<see cref="Tasks.TaskLoadOptions.RecurrentStateType"/>: bf16 under <see cref="MatrixPrecision.Reduced"/>, f32 otherwise). True: bf16 under
    /// every precision (f16 when the recurrent state type is f16), the delta rule / scan states keep their type; false: f32 windows also beside a
    /// 16-bit state. It shapes the model's states, so a package keeps the windows it was built with (like the recurrent state type); its build
    /// record holds the type for rebuilds. <c>SHARPLIGHT_CONV_WINDOW_BF16=0|1</c> overrides it process-wide.
    /// </summary>
    public bool? Bf16ConvWindows { get; init; }

    /// <summary>
    /// Whether the products of quantized weights in a diffusion model's denoiser (the transformer or U-Net its sampler evaluates once per step:
    /// image, video, 3D and audio generation) quantize their activations to 8 bits like a language model's prompt GEMMs (the int8 GEMMs and
    /// integer-dot matvecs of K-quant / Q8_0 / ... weights, the FP4 GEMM of NVFP4 weights) instead of reading them as f16 (#2558). The sampler
    /// feeds each step's error into the next: MiniMax H3's first evaluation on CUDA came out at 2-6x the error of f16 activations and text →
    /// video ended 4-5 dB further from diffusers (Q4_K 35.3 → 39.6 dB with f16, Q8_0 24.0 → 29.1), for 5-8 % more time per step on the RTX PRO
    /// 6000 (docs/benchmarks/2558.md). Null (default) or false: f16 activations; true: the 8-bit forms (faster, less accurate; also what
    /// <see cref="MatrixPrecision.Reduced"/> does). Products marked to keep f32 activations stay so; FP8 weights keep their E4M3 activations
    /// either way.
    /// </summary>
    public bool? QuantizedDenoiserActivations { get; init; }
}
