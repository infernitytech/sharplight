namespace Sharplight.Shaders.Lowering;

/// <summary>
/// One member's single-row int-dot matvec launch (mmvq.slang <c>mmvq</c>) as the multi-output form <c>mmvq_multi</c> needs it
/// (see <see cref="MultiGemmGroup.IntDotParts"/>): the q8_1 activation rows it reads, its weight and output, and per column bucket
/// that form can serve the macros and subgroups of the member's variant and the bindings that select it.
/// </summary>
/// <param name="Quantized">The q8_1 activation rows the launch reads.</param>
/// <param name="Weight">The member's weight matrix.</param>
/// <param name="Output">The tensor the launch writes.</param>
/// <param name="YStride">The output's row stride.</param>
/// <param name="Condition">Its launch condition (null: always).</param>
/// <param name="Tokens">The member's row-count argument.</param>
/// <param name="Buckets">Per column count (1, or a row-invariant bucket in the single-row layout): the variant's macros, its subgroups per row and the bindings for which the member's launch runs that variant.</param>
internal sealed record IntDotMultiPart(TensorRef Quantized, TensorRef Weight, TensorRef Output, long YStride, Func<Bindings, bool>? Condition,
    KernelArg Tokens, Dictionary<int, (Dictionary<string, string> Macros, int Subgroups, Func<Bindings, bool> Selects)> Buckets);
