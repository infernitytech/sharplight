using System.Runtime.InteropServices;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Graph.Optimization;

// Dynamically quantized products (#1716): ONNX DynamicQuantizeLinear → MatMulInteger, as the importer writes them, become int8 products.
internal sealed partial class QuantizedProducts
{
    /// <summary>
    /// False (<c>SHARPLIGHT_DYNAMIC_INT8_PRODUCTS=0</c>) when dynamically quantized products keep the importer's f32 form (A/B, #1716; the CPU
    /// lowers that form to the same int8 GEMM itself).
    /// </summary>
    internal static bool DynamicEnabled => FeatureToggles.ReadBool("SHARPLIGHT_DYNAMIC_INT8_PRODUCTS") ?? true;

    /// <summary>
    /// A dynamically quantized product <c>MatMul(Clip(Add(Round(Div(x, s)), z), 0, 255) [- z'], W)</c> (what the importer makes of
    /// DynamicQuantizeLinear → MatMulInteger: uint8 codes u with a runtime one-element zero point z, the MatMulInteger's activation zero
    /// point z', one-element too and usually z itself, and a static f32 weight W [N, K] of integers in [-128, 127]) becomes
    /// <c>MatMul(c, W₈) + (128 - z') · Σₖ W</c> with the int8 codes c = <c>Clip(Add(Round(Div(x, s)), z - 128), -128, 127)</c> = u - 128
    /// (exact: the same integers, shifted) and W₈ the weight as a <see cref="DataType.Q8_0"/> weight with unit block scales, so backends serve
    /// it with their int8 GEMMs (<see cref="IsInt8"/> holds for c) and the zero points become one runtime f32 vector per column. Without z'
    /// the correction is the constant 128 · Σₖ W. The product's scale <c>Mul</c> and bias <c>Add</c> follow as before.
    /// </summary>
    /// <returns>True when the product was rewritten.</returns>
    private static bool RewriteDynamic(Node n, GraphRewriter rewriter, Dictionary<Value, (WeightInfo Codes, float[] ColumnSums)?> weights,
        Dictionary<Value, Value> codesOf)
    {
        if (!DynamicEnabled || n.Inputs.Length != 2 || n.Outputs.Length != 1 || n.Writes.Length > 0 || n.Output.Type != DataType.F32
            || n.Inputs[1] is not { Rank: 2 } w || w.Type != DataType.F32 || !GraphFacts.IsFullyStatic(w.Shape)
            || w.Shape[1].Fixed % DataType.Q8_0.BlockSize != 0 || n.Inputs[0].Rank < 2 || !n.Inputs[0].Shape[-1].Equals(w.Shape[1]))
        {
            return false;
        }

        var u = n.Inputs[0];
        Value? shift = null;
        if (u.Producer is { Op.Name: "Sub" } sub && sub.Inputs.Length == 2 && IsOneElement(sub.Inputs[1]) && sub.Output.Shape.Equals(sub.Inputs[0].Shape))
        {
            shift = sub.Inputs[1];
            u = sub.Inputs[0];
        }

        if (DynamicCodes(u) is not var (rounded, zeroPoint))
        {
            return false;
        }

        if (!weights.TryGetValue(w, out var quantized))
        {
            weights[w] = quantized = IntegerWeight(w);
        }

        if (quantized is not { } q)
        {
            return false;
        }

        var e = new NodeEmitter(rewriter, n);
        if (!codesOf.TryGetValue(u, out var codes))
        {
            var offset = rewriter.NewConstant($"{u.Name}.int8_offset", DataType.F32, new Shape(1), MemoryMarshal.AsBytes((float[])[-128f]).ToArray());
            var shifted = e.Insert(OpRegistry.Get("Add"), Attributes.Empty, zeroPoint, offset);
            var sum = e.Insert(OpRegistry.Get("Add"), Attributes.Empty, rounded, shifted);
            codesOf[u] = codes = e.Insert(OpRegistry.Get("Clip"), Attributes.From(("min", -128f), ("max", 127f)), sum);
        }

        long columns = q.ColumnSums.Length;
        Value correction;
        if (shift is null)
        {
            var constant = new float[columns];
            for (long j = 0; j < columns; j++)
            {
                constant[j] = 128f * q.ColumnSums[j];
            }

            correction = rewriter.NewConstant($"{q.Codes.Name}.zero_point", DataType.F32, new Shape(columns), MemoryMarshal.AsBytes(constant.AsSpan()).ToArray());
        }
        else
        {
            var bias = rewriter.NewConstant($"{q.Codes.Name}.int8_bias", DataType.F32, new Shape(1), MemoryMarshal.AsBytes((float[])[128f]).ToArray());
            var sums = rewriter.NewConstant($"{q.Codes.Name}.column_sums", DataType.F32, new Shape(columns), MemoryMarshal.AsBytes(q.ColumnSums.AsSpan()).ToArray());
            var factor = e.Insert(OpRegistry.Get("Sub"), Attributes.Empty, bias, shift);
            correction = e.Insert(OpRegistry.Get("Mul"), Attributes.Empty, factor, sums);
        }

        var product = e.Insert(n.Op, n.Attributes.With(StandardOps.F32ActivationsAttribute, false), codes, rewriter.NewWeight(q.Codes));
        if (!e.Finish(OpRegistry.Get("Add"), Attributes.Empty, product, correction))
        {
            throw new InvalidOperationException($"Quantized products: the dynamic int8 product of {n.Output} does not give its shape.");
        }

        return true;
    }

    /// <summary>
    /// The x of the products whose x is one of several identical <c>Sub</c> nodes (same two inputs, up to reshapes of the zero point): the
    /// importer writes one zero-point <c>Sub</c> per MatMulInteger, so sibling projections of one quantized x read different values until
    /// <see cref="CommonSubexpressionElimination"/> unifies them and <see cref="ProjectionMerge"/> merges the products in a later round.
    /// Their rewrite waits for that (the pass repeats until stable).
    /// </summary>
    private static HashSet<Value> DuplicateShifts(ComputeGraph graph)
    {
        var byInputs = new Dictionary<(Value, Value), HashSet<Value>>();
        foreach (var n in graph.Nodes)
        {
            if (n.Op.Name == "MatMul" && n.Inputs.Length == 2 && n.Inputs[0].Producer is { Op.Name: "Sub", Inputs.Length: 2 } sub)
            {
                var shift = sub.Inputs[1];
                for (int depth = 0; depth < 4 && shift.Producer is { Op.Name: "Reshape", Inputs.Length: 1 } reshape; depth++)
                {
                    shift = reshape.Inputs[0];
                }

                var key = (sub.Inputs[0], shift);
                if (!byInputs.TryGetValue(key, out var set))
                {
                    byInputs[key] = set = [];
                }

                set.Add(n.Inputs[0]);
            }
        }

        return [.. byInputs.Values.Where(set => set.Count > 1).SelectMany(set => set)];
    }

    /// <summary>
    /// For u = <c>Clip(Add(Round(·), z), 0, 255)</c> (either Add order) with a one-element integer-valued z: the Round's output and z;
    /// else null.
    /// </summary>
    private static (Value Rounded, Value ZeroPoint)? DynamicCodes(Value u)
    {
        if (u.Type != DataType.F32 || PatternValues.Producer(u, "Clip") is not { } clip || clip.Inputs.Length != 1
            || clip.Attributes.Get("min", float.NaN) != 0f || clip.Attributes.Get("max", float.NaN) != 255f
            || PatternValues.Producer(clip.Inputs[0], "Add") is not { Inputs.Length: 2 } add)
        {
            return null;
        }

        int r = PatternValues.Producer(add.Inputs[0], "Round") is not null ? 0 : 1;
        var rounded = add.Inputs[r];
        var zeroPoint = add.Inputs[1 - r];
        return PatternValues.Producer(rounded, "Round") is not null && rounded.Shape.Equals(u.Shape) && IsOneElement(zeroPoint) && IsIntegerValued(zeroPoint)
            ? (rounded, zeroPoint)
            : null;
    }

    /// <summary>An f32 value of one element with a static shape.</summary>
    private static bool IsOneElement(Value v) => v.Type == DataType.F32 && GraphFacts.IsFullyStatic(v.Shape) && v.Shape.Elements() == 1;

    /// <summary>
    /// Whether every element of <paramref name="v"/> is an integer by construction: a <c>Round</c>, a constant of integers, or such a value
    /// clipped to integer bounds, reshaped, scaled by an integer or added to / subtracted from another such value.
    /// </summary>
    internal static bool IsIntegerValued(Value v, int depth = 8)
    {
        if (v.Kind == ValueKind.Constant)
        {
            if (HostTensor.Of(v) is not { } t || !HostTensor.IsFloatLike(t.Type))
            {
                return false;
            }

            for (long i = 0; i < t.Elements; i++)
            {
                double value = t.ReadFloat(i);
                if (!double.IsFinite(value) || value != Math.Round(value))
                {
                    return false;
                }
            }

            return true;
        }

        if (depth == 0 || v.Producer is not { } p)
        {
            return false;
        }

        switch (p.Op.Name)
        {
            case "Round":
                return true;
            case "Reshape" when p.Inputs.Length == 1:
                return IsIntegerValued(p.Inputs[0], depth - 1);
            case "Clip" when p.Inputs.Length == 1:
                return IsInteger(p.Attributes.Get("min", 0f)) && IsInteger(p.Attributes.Get("max", 0f)) && IsIntegerValued(p.Inputs[0], depth - 1);
            case "Scale" when p.Inputs.Length == 1:
                return IsInteger(p.Attributes.Get("scale", 1f)) && IsInteger(p.Attributes.Get("bias", 0f)) && IsIntegerValued(p.Inputs[0], depth - 1);
            case "Add" or "Sub" when p.Inputs.Length == 2:
                return IsIntegerValued(p.Inputs[0], depth - 1) && IsIntegerValued(p.Inputs[1], depth - 1);
            default:
                return false;
        }

        static bool IsInteger(float f) => float.IsFinite(f) && f == MathF.Round(f);
    }

    /// <summary>
    /// The values of a static f32 weight or constant [N, K] as a <see cref="DataType.Q8_0"/> weight with unit block scales and the sum of
    /// each row (Σₖ W[n, k]) when every value is an integer in [-128, 127]; else null.
    /// </summary>
    private static (WeightInfo Codes, float[] ColumnSums)? IntegerWeight(Value w)
    {
        Func<float[]>? read = w.Kind switch
        {
            ValueKind.Weight when w.Weight is { InputOrder: null, Codebook: null, ScaleRowBlock: 0 } info && info.Type == DataType.F32 => () => WeightValues.ReadFloats(info),
            ValueKind.Constant when HostTensor.Of(w) is { } t && t.Type == DataType.F32 => () => MemoryMarshal.Cast<byte, float>(t.Data).ToArray(),
            _ => null,
        };
        if (read is null)
        {
            return null;
        }

        long rows = w.Shape[0].Fixed;
        long k = w.Shape[1].Fixed;
        var values = read();
        var sums = new float[rows];
        for (long r = 0; r < rows; r++)
        {
            long sum = 0;
            for (long c = 0; c < k; c++)
            {
                float v = values[r * k + c];
                if (!(v >= -128f && v <= 127f) || v != MathF.Round(v))
                {
                    return null;
                }

                sum += (long)v;
            }

            sums[r] = sum;
        }

        var ones = new float[rows];
        Array.Fill(ones, 1f);
        string name = (w.Weight?.Name ?? w.Name) + ".q8";
        var codes = WeightInfo.Derived(name, DataType.Q8_0, new Shape(rows, k), () => Encode(Codes(read(), ones, k), rows, k, k));
        return (codes, sums);
    }
}
