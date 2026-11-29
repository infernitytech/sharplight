using Sharplight.Tensors;

namespace Sharplight.Runtime;

/// <summary>
/// Overrides of the GPU backends' choice of prefill matmul kernels for one compilation (<see cref="CompileOptions.MatMulKernels"/>). Every
/// property left null keeps the backend's default, which is tuned on the devices measured (docs/benchmarks.md) and can be changed for a whole
/// process through the diagnostic switches <c>SHARPLIGHT_MMQ</c> and <c>SHARPLIGHT_GEMM_NV2</c>. Meant for A/B measurements and tests.
/// </summary>
public sealed record MatMulKernelOptions
{
    /// <summary>
    /// Weight formats whose prefill-sized matmuls use the int8 tensor-core GEMM (q8_1-quantized activations, int8 MMAs per 32-value block) on
    /// devices with <see cref="DeviceFeatures.MatrixInt8"/>; formats the GEMM cannot unpack are ignored (it unpacks Q8_0, Q4_K, Q5_K, Q6_K,
    /// IQ4_NL and IQ4_XS). Null: the backend's default set. An empty set leaves the int8 GEMM to the formats the hand-written int8 MMA GEMM
    /// takes by default (CUDA on GeForce Ada) only when <see cref="Int8GemmLargeOnlyFormats"/> and the default allow it.
    /// </summary>
    public IReadOnlySet<DataType>? Int8GemmFormats { get; init; }

    /// <summary>
    /// Formats of <see cref="Int8GemmFormats"/> that take the int8 GEMM only for large matmuls (N and K of at least 4096; smaller grids lose to
    /// the f16 GEMM's split-K). Null: the backend's default (Q8_0, none when <c>SHARPLIGHT_MMQ</c> names the formats).
    /// </summary>
    public IReadOnlySet<DataType>? Int8GemmLargeOnlyFormats { get; init; }

    /// <summary>
    /// Whether prefill matmuls use the workgroup-scope matrix GEMM (<see cref="DeviceFeatures.MatrixWorkgroup"/>, VK_NV_cooperative_matrix2)
    /// where the device has it. Null: the backend's default, off unless <c>SHARPLIGHT_GEMM_NV2=1</c> (on the drivers measured the
    /// kernel-staged GEMM is as fast for f16 weights and faster for Q8_0).
    /// </summary>
    public bool? PreferWorkgroupMatrixGemm { get; init; }
}
