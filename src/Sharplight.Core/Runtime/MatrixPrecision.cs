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
    /// The default: products as accurate as f32 arithmetic. On devices with f16 matrix units the inputs are split into two
    /// f16 parts and each product is formed from three tensor-core products (see <see cref="CompileOptions.SplitHalfMatMul"/>).
    /// The chunked gated delta rule of hybrid models whose projections have bf16 / f16 / FP8 / quantized weights takes one f16 product per
    /// step: those weights already round what its inputs carry (docs/benchmarks.md section 356).
    /// </summary>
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
    /// docs/benchmarks.md section 208 for the accuracy and the prefill cost.
    /// </summary>
    Full,

    /// <summary>
    /// Opt-in, below <see cref="Fast"/>: f32 activations enter products as plain f16 (or bf16, <see cref="CompileOptions.ActivationPrecision"/>)
    /// without row scaling, f16 / bf16 weights read rounded activations, matmuls marked f32-only and weight-only formats (W4A16, W8A16) may
    /// quantize their activations, and models that
    /// support it keep 16-bit caches and recurrent states (bf16 unless <see cref="Tasks.TaskLoadOptions.RecurrentStateType"/> says otherwise).
    /// Some GPU products store bf16 outputs for readers that round them anyway (on CUDA e.g. the q / k / v projections and the NVFP4 gate / up
    /// product the down projection quantizes to FP4), the same at every batch size.
    /// The fastest setting and the least accurate; what <c>AllowReducedPrecision = true</c> did before 0.6.
    /// </summary>
    Reduced,
}
