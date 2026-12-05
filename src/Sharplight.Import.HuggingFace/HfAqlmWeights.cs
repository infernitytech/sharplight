using Sharplight.Import.Safetensors;
using Sharplight.Models;
using Sharplight.Runtime;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// AQLM checkpoints (additive quantization with learned codebooks, <c>quant_method aqlm</c>): the tensors <c>X.codes</c>
/// [out groups, in groups, codebooks], <c>X.codebooks</c> [codebooks, codebook size, out group size, in group size] and
/// <c>X.scales</c> [out groups, 1, 1, 1] are folded into a dense <c>X.weight</c> while the weight is read.
/// </summary>
/// <remarks>
/// The dense weight keeps the codebook dtype (F16 or BF16). Its values equal the reference <c>aqlm</c> implementation
/// (<c>_dequantize_weight</c>: sum of the selected codebook vectors over the codebooks, then multiplied by the scale) bit for bit; rows
/// are decoded on demand from the memory-mapped tensors (<see cref="CodebookWeight.ToDense"/>) and nothing is cached. It is the fallback: the weight also carries the codes,
/// codebooks and scales as its <see cref="WeightInfo.Codebook"/> (#186), so its products run as <c>CodebookMatMul</c> on them and the
/// dense bytes are only read where a path does not know the form (fused row slices, stacks, requantization).
/// The load turns the codebook products back into dense ones where the placement calls for it (integrated GPUs, #630:
/// <c>Graph.Optimization.CodebookDensification</c>). <c>SHARPLIGHT_AQLM_DENSE=1</c> leaves the codebook form out here already (dense
/// products and dense packages, as before #186); the load honours it for packages too.
/// </remarks>
internal static class HfAqlmWeights
{
    private const string CodesSuffix = ".codes";
    private const string CodebooksSuffix = ".codebooks";
    private const string ScalesSuffix = ".scales";

    /// <summary><c>SHARPLIGHT_AQLM_DENSE=1</c>: dense (dequantized) weights only, no <see cref="WeightInfo.Codebook"/>.</summary>
    private static readonly bool s_dense = FeatureToggles.ReadBool("SHARPLIGHT_AQLM_DENSE") is true;

    /// <summary>The checkpoint tensors with AQLM modules replaced by dense weights; <paramref name="tensors"/> itself when there are none.</summary>
    /// <exception cref="NotSupportedException">A module has an unreadable layout (codebook dtype, code dtype, shapes).</exception>
    public static IReadOnlyDictionary<string, SafetensorsTensor> Resolve(IReadOnlyDictionary<string, SafetensorsTensor> tensors)
    {
        var modules = tensors.Keys.Where(name => name.EndsWith(CodesSuffix, StringComparison.Ordinal))
            .Select(name => name[..^CodesSuffix.Length])
            .Where(module => tensors.ContainsKey(module + CodebooksSuffix) && tensors.ContainsKey(module + ScalesSuffix))
            .ToList();
        if (modules.Count == 0)
        {
            return tensors;
        }

        var result = new Dictionary<string, SafetensorsTensor>(tensors, StringComparer.Ordinal);
        foreach (string module in modules)
        {
            var codes = tensors[module + CodesSuffix];
            var codebooks = tensors[module + CodebooksSuffix];
            var scales = tensors[module + ScalesSuffix];
            result.Remove(codes.Name);
            result.Remove(codebooks.Name);
            result.Remove(scales.Name);
            result[module + ".weight"] = Convert(module + ".weight", codes, codebooks, scales);
        }

        return result;
    }

    private static SafetensorsTensor Convert(string name, SafetensorsTensor codes, SafetensorsTensor codebooks, SafetensorsTensor scales)
    {
        if (codes.Shape.Length != 3 || codebooks.Shape.Length != 4 || scales.Shape.Length != 4 || codes.Shape[2] != codebooks.Shape[0]
            || scales.Shape[0] != codes.Shape[0] || scales.Shape[1] != 1 || scales.Shape[2] != 1 || scales.Shape[3] != 1)
        {
            throw new NotSupportedException($"{name}: AQLM tensors of shapes codes [{string.Join(", ", codes.Shape)}], codebooks [{string.Join(", ", codebooks.Shape)}], scales [{string.Join(", ", scales.Shape)}] are not a known layout.");
        }

        if (codebooks.DType is not ("F16" or "BF16"))
        {
            throw new NotSupportedException($"{name}: AQLM codebooks of dtype {codebooks.DType} are not supported (F16 or BF16).");
        }

        if (codes.DType is not ("I16" or "U8" or "I8" or "I32" or "U32") || scales.DType is not ("F16" or "BF16" or "F32"))
        {
            throw new NotSupportedException($"{name}: AQLM codes of dtype {codes.DType} / scales of dtype {scales.DType} are not supported.");
        }

        var dense = new CodebookWeight { Codes = codes.ToWeightInfo(), Codebooks = codebooks.ToWeightInfo(), Scales = scales.ToWeightInfo() }.ToDense(name);
        var converted = s_dense ? new WeightInfo { Name = name, Type = dense.Type, Shape = dense.Shape, Source = dense.Source } : dense;
        return new SafetensorsTensor
        {
            Name = name,
            DType = codebooks.DType,
            Type = dense.Type,
            Shape = [.. dense.Shape.Dims.Select(d => d.Fixed)],
            Offset = codebooks.Offset,
            ByteLength = converted.ByteSize,
            File = codebooks.File,
            Converted = converted,
        };
    }
}
