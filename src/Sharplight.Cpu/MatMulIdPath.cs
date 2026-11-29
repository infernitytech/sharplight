namespace Sharplight.Cpu;

/// <summary>How <see cref="MatMulIdOp"/>'s integer-dot path computes one expert's items.</summary>
internal enum MatMulIdPath
{
    /// <summary>One integer dot per (row, item); the result does not depend on the expert's item count.</summary>
    IntDot,

    /// <summary>Prompt-sized item counts on a tier with an integer tile: an integer GEMM over the expert's items.</summary>
    IntGemm,

    /// <summary>Formats with fused dots and more items than a verification step: the f32 path on dequantized weight tiles.</summary>
    Float,
}
