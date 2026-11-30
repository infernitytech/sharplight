using Sharplight.Graph;

namespace Sharplight.Shaders.Lowering;

/// <summary>
/// One generated one-thread-per-element kernel (<c>EmitGen</c> / <c>EmitElementwiseKernel</c>) held back to share a launch with
/// other independent ones of its dependency level (see <c>GraphLowerer.LaunchBatch.cs</c>).
/// </summary>
/// <param name="Name">The launch name it would have had alone.</param>
/// <param name="Nodes">The graph nodes it computes.</param>
/// <param name="Shape">The bound shape whose elements its threads cover (one thread per element).</param>
/// <param name="Symbol">The symbol of the shape's first axis, or null for a static shape.</param>
/// <param name="Ins">Tensors its body reads as <c>p.in{i}[...]</c>.</param>
/// <param name="Outs">Tensors its body writes as <c>p.out{i}[...]</c>.</param>
/// <param name="InTypes">Slang pointee type of each input pointer.</param>
/// <param name="OutTypes">Slang pointee type of each output pointer.</param>
/// <param name="Body">Its code after the coordinates <c>d0 .. dN</c> of <c>idx</c> are declared.</param>
/// <param name="Scalars">Its scalar arguments, read in the body as <c>p.{name}</c>.</param>
/// <param name="Reads">The tensors it reads (barrier placement).</param>
/// <param name="Writes">The tensors it writes.</param>
/// <param name="EmitAlone">Emits it as its own launch.</param>
internal sealed record LaunchPart(string Name, IReadOnlyList<Node> Nodes, long[] Shape, string? Symbol, IReadOnlyList<TensorRef> Ins,
    IReadOnlyList<TensorRef> Outs, string[] InTypes, string[] OutTypes, string Body, IReadOnlyList<(string Name, KernelArg Value)> Scalars,
    IReadOnlyList<TensorRef> Reads, IReadOnlyList<TensorRef> Writes, Action EmitAlone);
