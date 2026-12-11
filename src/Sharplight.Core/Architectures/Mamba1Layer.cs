using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// The Mamba-1 selective state-space mixer (Mamba, Falcon-Mamba, Jamba): input projection to (x, z), causal depthwise convolution with SiLU,
/// data-dependent (dt, B, C) from a low-rank projection of x, selective scan with a per-channel, per-state decay, SiLU gate and output projection.
/// Expressed with the <c>SelectiveScan</c> op in its [H, N] decay form (one head per channel, one row per head).
/// </summary>
/// <remarks>
/// Weights below a layer prefix <c>p</c>: <c>ssm.in.weight</c> [2·inner, hidden] (rows: x | z), <c>ssm.conv1d.weight</c> [inner, K] f32, <c>ssm.conv1d.bias</c> [inner] f32,
/// <c>ssm.x.weight</c> [dt_rank + 2·N, inner] (rows: dt | B | C), <c>ssm.dt.weight</c> [inner, dt_rank], <c>ssm.dt_bias</c> [inner] f32, <c>ssm.a</c> [inner, N] f32 (already negative),
/// <c>ssm.d</c> [inner] f32, <c>ssm.out.weight</c> [hidden, inner]; optional RMS norms (Jamba, Falcon-Mamba) <c>ssm.dt_norm.weight</c> [dt_rank], <c>ssm.b_norm.weight</c> [N],
/// <c>ssm.c_norm.weight</c> [N]. Hyper-parameters: <c>ssm.conv_kernel</c>; the sizes come from the weight shapes.
/// </remarks>
internal sealed class Mamba1Layer
{
    private readonly int _convKernel;
    private readonly float _eps;

    /// <summary>Reads <c>ssm.conv_kernel</c> and the norm epsilon.</summary>
    public Mamba1Layer(ModelSource src, float eps)
    {
        _convKernel = src.Arch("ssm.conv_kernel", 4);
        _eps = eps;
    }

    /// <summary>Whether the layer with weight prefix <paramref name="p"/> is a Mamba-1 layer (it has the low-rank (dt, B, C) projection).</summary>
    public static bool Is(ModelSource src, string p) => src.Weight(p + "ssm.x.weight") is not null;

    /// <summary>
    /// Declares the per-layer recurrent states for the layer weights found under <paramref name="p"/>: the convolution window of element type
    /// <paramref name="windowType"/> (f32, or bf16 / f16: <see cref="AdapterOptions.ConvWindowType"/>; a 16-bit window holds its inputs rounded, #2407)
    /// and the scan state of element type <paramref name="stateType"/> (<see cref="AdapterOptions.RecurrentStateType"/>).
    /// </summary>
    public (StateDefinition Conv, StateDefinition Scan) DefineStates(ModelSource src, string group, string p, DataType stateType, DataType windowType)
    {
        var a = src.Weight(p + "ssm.a")!.Shape;
        int inner = (int)a[0].Fixed;
        int stateSize = (int)a[1].Fixed;
        var conv = RecurrentStates.ConvWindow(group, _convKernel - 1, inner, windowType);
        var scan = RecurrentStates.Scan(group, inner, 1, stateSize, stateType);
        return (conv, scan);
    }

    /// <summary>Emits the mixer on the (already normalized) input <paramref name="h"/> [T, hidden].</summary>
    public Value Build(GraphBuilder b, Value h, string p, StateDefinition convState, StateDefinition scanState)
        => Emit(b, h, p + "ssm.", p + "ssm.in.weight", p + "ssm.out.weight", b.State(convState), b.State(scanState), runs: null, $"{p}scan", $"{p}ssm_out");

    /// <summary>
    /// Emits the mixer in its multi-sequence form over packed sequences (bidirectional encoders, <see cref="CaduceusGraph"/>): the convolution and
    /// the scan take <paramref name="runs"/> [B, 4] (one run per sequence, each starting at position 0, so every sequence starts from a zero state)
    /// and states with a leading slot dimension. The mixer's own weights are below <paramref name="mixer"/> (<c>a</c>, <c>conv1d.weight</c>,
    /// <c>x.weight</c>, ...); the input and output projections are named separately, so two mixers can share them (Caduceus' BiMamba).
    /// </summary>
    public Value BuildPacked(GraphBuilder b, Value h, string mixer, string inProjection, string outProjection, Value convState, Value scanState, Value runs)
        => Emit(b, h, mixer, inProjection, outProjection, convState, scanState, runs, $"{mixer}scan", $"{mixer}out");

    /// <summary>
    /// The states of <see cref="BuildPacked"/> for the mixer weights below <paramref name="mixer"/>: <c>{name}.conv_state</c> [slots, K-1, inner] and
    /// <c>{name}.ssm_state</c> [slots, inner, 1, N], f32.
    /// </summary>
    public (StateDefinition Conv, StateDefinition Scan) DefinePackedStates(ModelSource src, string name, string mixer, int slots)
    {
        var a = src.Weight(mixer + "a")!.Shape;
        long inner = a[0].Fixed;
        long stateSize = a[1].Fixed;
        var conv = new StateDefinition
        {
            Name = $"{name}.conv_state", Type = DataType.F32, Shape = new Shape(slots, _convKernel - 1, inner), Kind = StateKind.Recurrent, Group = name,
        };
        var scan = new StateDefinition
        {
            Name = $"{name}.ssm_state", Type = DataType.F32, Shape = new Shape(slots, inner, 1, stateSize), Kind = StateKind.Recurrent, Group = name,
        };
        return (conv, scan);
    }

    private Value Emit(GraphBuilder b, Value h, string m, string inProjection, string outProjection, Value cs, Value ss, Value? runs, string scanName, string outName)
    {
        long inner = b.Weight(m + "a").Shape[0].Fixed;
        long stateSize = b.Weight(m + "a").Shape[1].Fixed;
        long dtRank = b.Weight(m + "dt.weight").Shape[1].Fixed;
        var proj = b.Linear(h, inProjection);                                           // [T, 2·inner]
        var x = b.Slice(proj, 1, 0, inner);
        var z = b.Slice(proj, 1, inner, inner);
        Value[] convInputs = runs is null ? [x, b.Weight(m + "conv1d.weight"), cs, b.Weight(m + "conv1d.bias")]
            : [x, b.Weight(m + "conv1d.weight"), cs, b.Weight(m + "conv1d.bias"), runs];
        var conv = b.Emit("CausalConv1d", convInputs, Attributes.From(("activation", "silu"), ("bias", true)), writes: [cs])[0];
        var dbc = b.Linear(conv, m + "x.weight");                                       // [T, dt_rank + 2N]
        var dtLow = Normed(b, b.Slice(dbc, 1, 0, dtRank), m + "dt_norm.weight");
        var bs = Normed(b, b.Slice(dbc, 1, dtRank, stateSize), m + "b_norm.weight");
        var cc = Normed(b, b.Slice(dbc, 1, dtRank + stateSize, stateSize), m + "c_norm.weight");
        var dt = b.Linear(dtLow, m + "dt.weight");                                      // [T, inner]; the bias and softplus are part of the scan
        Value[] scanInputs = [b.Reshape(conv, 0, (int)inner, 1), dt, b.Weight(m + "dt_bias"), b.Weight(m + "a"),
             b.Reshape(bs, 0, 1, (int)stateSize), b.Reshape(cc, 0, 1, (int)stateSize), b.Weight(m + "d"), ss];
        var scan = b.Emit("SelectiveScan", runs is null ? scanInputs : [.. scanInputs, runs],
            Attributes.From(("dt_min", 0f)), scanName, writes: [ss])[0];                // [T, inner, 1]
        var gated = b.Mul(b.Reshape(scan, 0, (int)inner), b.Silu(z));
        return b.Linear(gated, outProjection, name: outName);
    }

    private Value Normed(GraphBuilder b, Value v, string weightName) => b.TryWeight(weightName) is { } w ? b.RmsNorm(v, w, _eps) : v;
}
