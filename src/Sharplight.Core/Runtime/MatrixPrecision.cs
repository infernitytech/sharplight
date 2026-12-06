using System.Text.Json.Serialization;

namespace Sharplight.Runtime;

/// <summary>
/// Precision of the products in f32 matrix multiplications, convolutions and attention (<see cref="CompileOptions.MatrixPrecision"/>).
/// Sums are always accumulated in f32; the setting only decides how many significant bits of each input enter a product.
/// In JSON (hosting files) the names, case-insensitive: <c>strict</c>, <c>fast</c>, <c>full</c>, <c>reduced</c>. From the most to the least
/// accurate: <see cref="Full"/>, <see cref="Strict"/>, <see cref="Fast"/>, <see cref="Reduced"/>.
/// </summary>
[JsonConverter(typeof(JsonStringEnumConverter<MatrixPrecision>))]
public enum MatrixPrecision
{
    /// <summary>
    /// The default: products on f32 weights as accurate as f32 arithmetic. On devices with f16 matrix units the inputs are split into two
    /// f16 parts and each product is formed from three tensor-core products (see <see cref="CompileOptions.SplitHalfMatMul"/>).
    /// Products on f16 / bf16 weights (expert products included) read the activations rounded to f16 there (11 significant bits; only
    /// <see cref="Full"/> keeps them f32-accurate), as do the attention products on an f16 KV cache.
    /// The chunked gated delta rule of hybrid models whose projections have bf16 / f16 / FP8 / quantized weights takes one f16 product per
    /// step: those weights already round what its inputs carry (docs/benchmarks.md section 356).
    /// On CUDA the FP8 products whose only readers are an attention layer's q / k / v loads or a causal conv1d store their outputs as bf16 at
    /// prefill sizes (their E4M3 inputs already round more; as vLLM's FP8 GEMMs; docs/benchmarks/1914.md); <see cref="Full"/> keeps them f32.
    /// On CUDA the residual Add in an FP8 / NVFP4 GEMM's store keeps the hidden state as bf16 at prompt sizes (PPL within noise on Qwen3-8B-FP4 /
    /// -FP8, docs/benchmarks/1944.md); on f16 / bf16 weights it stays f32 here (bf16 only under <see cref="Fast"/> / <see cref="Reduced"/>).
    /// </summary>
    /// <remarks>
    /// Dense BF16 models stay at float32 accuracy with this rounding (KL ~5e-6 against transformers float32), mixture-of-experts models do
    /// not: any f16 rounding (of the router's, the experts' or the dense projections' inputs alike, or of the KV cache) changes a few percent
    /// of the top-k expert choices at near-ties, and a changed choice moves the hidden state far more than the rounding. Qwen3.6-35B-A3B BF16
    /// on CUDA against float32: KL 1.4e-3 / top-1 98.5 % here, 4.3e-4 / 99.2 % under <see cref="Full"/>, 7e-5 / 99.8 % under
    /// <see cref="Full"/> with an f32 KV cache (<see cref="Tasks.TaskLoadOptions.KvCacheType"/>) — at 3.3x this setting's 2,048-row prefill
    /// time; PPL moves by under 0.1 % (docs/benchmarks/1445.md). Use that combination for float32-grade MoE references.
    /// </remarks>
    Strict,

    /// <summary>
    /// Opt-in: one tensor-core product per multiply-add of 11-significant-bit f16 inputs, the accuracy class of TF32 (the
    /// default of onnxruntime's CUDA execution provider and of PyTorch convolutions). Rows of the activations and weights are
    /// scaled by powers of two before rounding, so values keep f32's range (no f16 overflow or subnormals); attention runs its
    /// f16 kernels. Relative errors are about 1e-4 to 1e-3 instead of 1e-7. Devices without f16 matrix units keep the
    /// strict kernels.
    /// </summary>
    Fast,

    /// <summary>
    /// Opt-in: <see cref="Strict"/>, and weight matmuls and expert products on f16 / bf16 weights keep f32-accurate activations too
    /// (the other settings read them rounded to f16). On devices with f16 matrix units only the activations are split into two f16
    /// parts, since the weight is exact in f16, and each product is formed from two tensor-core products; products that form does not
    /// serve (small grids, expert products, other devices) run the f32 kernels. Quantized weights keep their kernels. The chunked gated
    /// delta rule keeps the two-part f16 split for every checkpoint. See
    /// docs/benchmarks.md section 208 for the accuracy and the prefill cost. On mixture-of-experts models the expert products run the f32
    /// kernels, so prefill costs about 3x <see cref="Strict"/>'s there (Qwen3.6-35B-A3B BF16 on CUDA); an f16 KV cache still rounds the
    /// attention inputs (see the remarks on <see cref="Strict"/>, docs/benchmarks/1445.md).
    /// </summary>
    Full,

    /// <summary>
    /// Opt-in, below <see cref="Fast"/>: f32 activations enter products as plain f16 (or bf16, <see cref="CompileOptions.ActivationPrecision"/>)
    /// without row scaling, f16 / bf16 weights read rounded activations, matmuls marked f32-only and weight-only formats (W4A16, W8A16) may
    /// quantize their activations, and models that
    /// support it keep 16-bit caches and recurrent states (bf16 unless <see cref="Tasks.TaskLoadOptions.RecurrentStateType"/> says otherwise).
    /// Some GPU products store bf16 outputs for readers that round them anyway (on CUDA e.g. the q / k / v projections), the same at every
    /// batch size. (The NVFP4 gate / up product the down projection quantizes to FP4 is stored as bf16 under every setting since 0.6, #1944.)
    /// The fastest setting and the least accurate; what <c>AllowReducedPrecision = true</c> did before 0.6.
    /// </summary>
    Reduced,
}
