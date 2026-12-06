using Sharplight.Graph;
using Sharplight.Graph.Optimization;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>
    /// Residual operands of CUDA int8 convolution store epilogues that dequantize int8 codes (<c>D = codes · s</c>, s a one-element constant;
    /// ResNet's identity shortcuts) and the codes and scale value (<see cref="PlanInt8Residuals"/>, #1924): where the codes have an int8
    /// channels-last form (<see cref="_int8Staged"/>) when the reader is lowered, its epilogue reads the code and multiplies it by s
    /// (<see cref="ConvInt8EpilogueSource"/>) instead of loading the f32 value; the same single multiply, so bit-identical. A null scale: the
    /// residual is the codes themselves (#1931: the pooled codes of <see cref="_int8CodePools"/>, read by layer1's dequantize in the epilogue),
    /// read as the code.
    /// </summary>
    private readonly Dictionary<Value, (Value Codes, Value? Scale)> _int8Residuals = [];

    /// <summary>
    /// Values of <see cref="_int8Residuals"/> only such epilogues read, whose int8 convolution producer (<c>+int8 codes out</c>, the stem's
    /// pool group) then skips the f32 store (#1924): null where no batch needs it, else the batches that still need it (a reader with
    /// codes of its own that runs its group as a separate launch there, <see cref="LowerConvInt8WithCodes"/>).
    /// </summary>
    private readonly Dictionary<Value, Func<Bindings, bool>?> _int8ResidualF32 = [];

    /// <summary>
    /// For <paramref name="v"/> = <c>Mul(codes, s)</c> (either order) with int8 codes (<see cref="QuantizedProducts.IntegerActivations"/>) of
    /// v's shape [N, C, H, W], C a multiple of 16 (the channels-last form without padding channels) and s a one-element f32 constant: the codes
    /// and s; for the output of a pool of <see cref="_int8CodePools"/> (#1931), those codes and no scale; else null.
    /// </summary>
    private (Value Codes, Value? Scale)? Int8ResidualOf(Value v)
    {
        if (v.Type != DataType.F32 || v.Rank != 4)
        {
            return null;
        }

        Value codes;
        Value? scale;
        if (v.Producer is { Op.Name: "Pool" } pool && _int8CodePools.ContainsKey(pool))
        {
            (codes, scale) = (v, null);
        }
        else if (v.Producer is { Op.Name: "Mul", Inputs: [var a, var b] } && a != b && QuantizedProducts.IntegerActivations(v) is { } activations)
        {
            codes = activations.Codes;
            scale = codes == a ? b : codes == b ? a : null;
            if (scale is null || EpilogueLiteral(scale) is null)
            {
                return null;
            }
        }
        else
        {
            return null;
        }

        return codes.Shape.Equals(v.Shape) && codes.Shape[1] is { IsSymbolic: false } c
               && ConvInt8Channels(c.Fixed).Channels == c.Fixed && c.Fixed % 16 == 0 && !codes.Shape.Dims.Skip(2).Any(d => d.IsSymbolic)
            ? (codes, scale)
            : null;
    }

    /// <summary>
    /// True when int8 convolution <paramref name="n"/> runs its store group in the convolution's store at batch <paramref name="batch"/>
    /// (no K split, <see cref="ChooseConvInt8"/>); a group with codes of its own runs as a separate launch otherwise
    /// (<see cref="LowerConvInt8WithCodes"/>).
    /// </summary>
    private bool ConvInt8FoldsCodes(Node n, long batch)
    {
        var output = n.Output;
        long hwo = output.Shape[2].Fixed * output.Shape[3].Fixed;
        return ChooseConvInt8(batch * hwo, n.Inputs[1].Shape[0].Fixed, ConvInt8GeometryOf(n).Kp / ConvInt8StepK).Split == 1;
    }

    /// <summary>
    /// Finds the residual operands of CUDA int8 convolution store epilogues that dequantize int8 codes (<see cref="_int8Residuals"/>, #1924)
    /// and those nothing else reads (<see cref="_int8ResidualF32"/>), unless <c>SHARPLIGHT_CONV_INT8_RESIDUAL_CODES=0</c>. Runs on the final
    /// units (after <see cref="PlanConvPools"/>), before liveness: the codes' channels-last form must live until the last such reader
    /// (<see cref="ExtendInt8Residuals"/>).
    /// </summary>
    private void PlanInt8Residuals(List<LoweringUnit> units)
    {
        if (!DiagnosticSwitches.ConvInt8ResidualCodes || !_compiler.CompilesCuda(_opt.Target))
        {
            return;
        }

        var readers = new Dictionary<Value, List<LoweringUnit>>();
        foreach (var unit in units)
        {
            // (A one-node group may be taken by TryLowerChannelsLastPart before the convolution's lowering.)
            if (unit.ConvHead is not { } conv || unit.Fused is not { Count: > 1 } group || !UseConvInt8(conv))
            {
                continue;
            }

            var inGroup = group.Select(g => g.Output).ToHashSet();
            var external = group.SelectMany(g => g.Inputs).Where(v => v != conv.Output && !inGroup.Contains(v)).Distinct().ToList();
            if (!ConvInt8EpilogueFits(conv, group, external, conv.Output.Shape))
            {
                continue;
            }

            foreach (var v in external)
            {
                if (ConvEpilogueArgKind(v, conv.Output.Shape) == 2 && Int8ResidualOf(v) is { } residual)
                {
                    _int8Residuals[v] = residual;
                    if (!readers.TryGetValue(v, out var list))
                    {
                        readers[v] = list = [];
                    }

                    list.Add(unit);
                }
            }
        }

        if (readers.Count == 0)
        {
            return;
        }

        var consumers = ConsumersByValue();
        foreach (var (value, list) in readers)
        {
            // Only these epilogues read the value (and int8 convolutions, where it is the codes themselves), and its codes are read by
            // int8 convolutions (their producer writes the channels-last form).
            var groups = list.SelectMany(u => u.Fused!).ToHashSet();
            var codes = _int8Residuals[value].Codes;
            if (_segmentOutputs.Contains(value) || !consumers.TryGetValue(value, out var reads) || !_int8ConvInputs.TryGetValue(codes, out var int8Readers)
                || !reads.All(r => groups.Contains(r) || (codes == value && int8Readers.Contains(r))))
            {
                continue;
            }

            // A reader with codes of its own runs its group as a separate launch (reading the f32 value) at the batches that split K.
            var separate = new List<(Node Conv, string? Symbol, long First, long Last)>();
            bool always = false, ever = false;
            foreach (var unit in list.Where(u => u.ConvCodes is not null))
            {
                var conv = unit.ConvHead!;
                string? symbol = conv.Output.Shape[0].IsSymbolic ? conv.Output.Shape[0].Symbol : null;
                long first = symbol is null ? conv.Output.Shape[0].Fixed : 1;
                long last = symbol is null ? first : Bound(Dim.Sym(symbol));
                bool all = true;
                for (long b = first; b <= last; b++)
                {
                    bool folds = ConvInt8FoldsCodes(conv, b);
                    ever |= !folds;
                    all &= !folds;
                }

                always |= all;
                separate.Add((conv, symbol, first, last));
            }

            if (always)
            {
                continue;
            }

            _int8ResidualF32[value] = !ever ? null : b => separate.Any(s => !ConvInt8FoldsCodes(s.Conv, s.Symbol is null ? s.First : b[s.Symbol]));
        }
    }

    /// <summary>
    /// Keeps the int8 channels-last form of the codes of every <see cref="_int8Residuals"/> value (released with the codes' root) alive until
    /// the last epilogue reading the residual (#1924).
    /// </summary>
    private void ExtendInt8Residuals()
    {
        foreach (var (value, (codes, _)) in _int8Residuals)
        {
            var root = RootOf(codes);
            if (_lastUse.TryGetValue(RootOf(value), out int last) && _lastUse.TryGetValue(root, out int current) && last > current)
            {
                _lastUse[root] = last;
            }
        }
    }

    /// <summary>The launch label's mark of an int8 convolution whose store epilogue reads a residual as int8 codes (#1924).</summary>
    private static string ResidualCodesLabel(TensorRef[]? epilogueArgs)
        => epilogueArgs?.Any(a => a.Type == DataType.I8) == true ? " residual from codes" : "";

    /// <summary>
    /// Lowers a producer of <paramref name="output"/> through <paramref name="lower"/>(store f32, again): once with the f32 store unless the
    /// value is in <see cref="_int8ResidualF32"/> (#1924), where it is stored only for the batches that need it (two launches under launch
    /// conditions; <c>again</c> marks the second, which reuses the int8 channels-last tensor the first registered).
    /// </summary>
    private bool LowerInt8ResidualProducer(Value output, Func<bool, bool, bool> lower)
    {
        if (!_int8ResidualF32.TryGetValue(output, out var needed))
        {
            return lower(true, false);
        }

        if (needed is null)
        {
            return lower(false, false);
        }

        var outer = _launchCondition;
        try
        {
            _launchCondition = b => (outer?.Invoke(b) ?? true) && needed(b);
            if (!lower(true, false))
            {
                return false;
            }

            _launchCondition = b => (outer?.Invoke(b) ?? true) && !needed(b);
            return lower(false, true);
        }
        finally
        {
            _launchCondition = outer;
        }
    }
}
