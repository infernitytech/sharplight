using Sharplight.Graph;

namespace Sharplight.Shaders.Lowering;

/// <summary>
/// One member's split-K matvec launch as the multi-output matvec needs it (see <see cref="MultiGemmGroup.MatvecParts"/>):
/// the f32 activations it reads, its weight, its output, the macros of its matvec variants, its launch condition and row count.
/// </summary>
/// <param name="Activations">The f32 activation rows the launch reads.</param>
/// <param name="Weight">The member's weight matrix.</param>
/// <param name="Output">The tensor the launch writes.</param>
/// <param name="Macros">The macros its matvec variants are compiled from (format, K, strides, row bytes).</param>
/// <param name="Condition">Its launch condition (null: always).</param>
/// <param name="RowCount">The rows of x a binding gives it (the multi-output matvec serves one row and the row-invariant buckets).</param>
/// <param name="Tokens">The member's row-count argument.</param>
/// <param name="Bias">The bias row its launch adds in the store (the fused-bias single-row matvec of <c>LowerMatMulBias</c>), else null.</param>
/// <param name="Add">The bias Add that launch absorbs, else null.</param>
/// <param name="RunsFewRowMma">True for the bindings on which the member's launch picks the few-row MMA kernel <c>matvec_mma</c> (Metal, 3-8 rows), else null when it has none.</param>
internal sealed record MultiMatvecPart(TensorRef Activations, TensorRef Weight, TensorRef Output, Dictionary<string, string> Macros,
    Func<Bindings, bool>? Condition, Func<Bindings, long> RowCount, KernelArg Tokens, TensorRef? Bias = null, Node? Add = null,
    Func<Bindings, bool>? RunsFewRowMma = null);
