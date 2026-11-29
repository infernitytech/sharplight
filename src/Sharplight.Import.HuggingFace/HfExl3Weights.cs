using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// ExLlamaV3 (EXL3, <c>quant_method exl3</c>) checkpoints: <c>X.trellis</c> I16 [K / 16, N / 16, 16 bits], the input and output sign /
/// scale vectors <c>X.suh</c> F16 [K] and <c>X.svh</c> F16 [N] (or their packed sign bitfields <c>X.su</c> / <c>X.sv</c> I16 of older
/// files) and an optional codebook marker <c>X.mcg</c> or <c>X.mul1</c> become a dense F16 <c>X.weight</c> [N, K].
/// </summary>
/// <remarks>
/// <para>
/// Layout (exllamav3 <c>pack_trellis</c> / the <c>reconstruct</c> kernel): the rotated weight W' [K, N] is cut into 16 x 16 tiles, tile
/// (tk, tn) at <c>trellis[tk, tn]</c>. A tile is one cyclic bit stream of 256 K-bit steps (16 K uint16, read as little-endian uint32
/// words, most significant bit first); position t's 16-bit state is the window of the 16 bits ending at bit (t + 1) K (wrapping). Half-integer
/// rates K = KA + 0.5 (mul1 only, 16 K + 8 uint16 per tile) alternate KA-bit (even t) and (KA + 1)-bit (odd t) steps. The state goes
/// through the procedural codebook — 3INST (default): <c>x = s * 89226354 + 64248484</c>, MCG: <c>x = s * 0xCBAC1FED</c>, each then
/// <c>(x &amp; 0x8fff8fff) ^ 0x3b603b60</c> read as two halves and added in f16; MUL1: <c>x = s * 0x83DCD12D</c>, the sum of its four
/// bytes plus 0x6400 read as a half h, value <c>fma(h, half 0x1eee, half 0xc931)</c> rounded once — and position t is tile element
/// <c>tensor_core_perm[t]</c> (row-major 16 x 16, rows along K).
/// </para>
/// <para>
/// Values: exllamav3's <c>get_weight_tensor</c> rotates W' back with the orthonormal Sylvester Hadamard matrix H of order 128 on both
/// sides, <c>W = f16(f16(f16(H W') * suh) H) * svh</c> (blocks of 128 rows, then of 128 columns; every product and step rounded to F16 as
/// stored there), and the dense <c>X.weight</c> is its transpose. Each output of its float32 products is one FMA chain over the 128
/// inputs in order (found by comparing summation orders with the GPU's result), which <see cref="HfExl3Decoder"/> repeats, so the dense
/// values are bit-identical. This is a dequantize-at-import fallback: no block type holds trellis codes, and the activations would need Hadamard
/// rotations. Output rows are decoded 128 at a time on demand (<see cref="HfExl3Decoder"/>).
/// </para>
/// </remarks>
internal static class HfExl3Weights
{
    private static readonly string[] s_suffixes = [".trellis", ".suh", ".svh", ".su", ".sv", ".mcg", ".mul1"];

    /// <summary>The checkpoint tensors with EXL3 modules replaced by dense weights; <paramref name="tensors"/> itself when there are none.</summary>
    /// <exception cref="NotSupportedException">A module has an unreadable layout.</exception>
    public static IReadOnlyDictionary<string, SafetensorsTensor> Resolve(IReadOnlyDictionary<string, SafetensorsTensor> tensors)
    {
        var modules = Modules(tensors);
        if (modules.Count == 0)
        {
            return tensors;
        }

        var result = new Dictionary<string, SafetensorsTensor>(tensors, StringComparer.Ordinal);
        foreach (string module in modules)
        {
            var weight = Convert(module, tensors);
            foreach (string suffix in s_suffixes)
            {
                result.Remove(module + suffix);
            }

            result[module + ".weight"] = weight;
        }

        return result;
    }

    /// <summary>The EXL3 modules of a checkpoint: prefixes with a trellis and both sign / scale vectors.</summary>
    public static List<string> Modules(IReadOnlyDictionary<string, SafetensorsTensor> tensors)
    {
        return [.. tensors.Keys.Where(name => name.EndsWith(".trellis", StringComparison.Ordinal))
            .Select(name => name[..^".trellis".Length])
            .Where(module => (tensors.ContainsKey(module + ".suh") || tensors.ContainsKey(module + ".su"))
                && (tensors.ContainsKey(module + ".svh") || tensors.ContainsKey(module + ".sv")))
            .Order(StringComparer.Ordinal)];
    }

    /// <summary>The decoder of one EXL3 module (also used by the tests for the rotated weight).</summary>
    /// <exception cref="NotSupportedException">The module has an unreadable layout.</exception>
    public static HfExl3Decoder CreateDecoder(string module, IReadOnlyDictionary<string, SafetensorsTensor> tensors)
    {
        string name = module + ".weight";
        var trellis = tensors[module + ".trellis"];
        bool mcg = tensors.ContainsKey(module + ".mcg");
        bool mul1 = tensors.ContainsKey(module + ".mul1");
        if (trellis.DType != "I16" || trellis.Shape.Length != 3 || trellis.Shape[0] == 0 || trellis.Shape[1] == 0)
        {
            throw new NotSupportedException($"{name}: EXL3 trellis [{string.Join(", ", trellis.Shape)}] {trellis.DType} is not a known layout.");
        }

        long height = trellis.Shape[0] * 16;
        long width = trellis.Shape[1] * 16;
        long words = trellis.Shape[2];
        int bits = (int)(words / 16);
        bool half = words % 16 == 8;
        if (mcg && mul1)
        {
            throw new NotSupportedException($"{name}: EXL3 module with both the mcg and the mul1 codebook marker.");
        }

        if ((words % 16 != 0 && !half) || bits < 1 || bits > 8 || (half && (!mul1 || bits > 3)))
        {
            throw new NotSupportedException($"{name}: EXL3 trellis of {words} uint16 per tile is not a supported bitrate (1..8, or 1.5 / 2.5 / 3.5 with mul1).");
        }

        if (height % HfExl3Decoder.HadamardSize != 0 || width % HfExl3Decoder.HadamardSize != 0)
        {
            throw new NotSupportedException($"{name}: EXL3 module of shape [{height}, {width}] is not a multiple of the 128-wide Hadamard blocks.");
        }

        var suh = Signs(module, tensors, ".suh", ".su", height);
        var svh = Signs(module, tensors, ".svh", ".sv", width);
        var codebook = mcg ? HfExl3Codebook.Mcg : mul1 ? HfExl3Codebook.Mul1 : HfExl3Codebook.ThreeInst;
        return new HfExl3Decoder(trellis, (int)height, (int)width, bits, half, codebook, suh, svh);
    }

    private static SafetensorsTensor Convert(string module, IReadOnlyDictionary<string, SafetensorsTensor> tensors)
    {
        string name = module + ".weight";
        var decoder = CreateDecoder(module, tensors);
        var trellis = tensors[module + ".trellis"];
        var converted = new WeightInfo
        {
            Name = name,
            Type = DataType.F16,
            Shape = new Shape([(Dim)decoder.Width, (Dim)decoder.Height]),
            Source = new HfRowConvertedSource(decoder.Width, decoder.Height * 2L, decoder.DecodeRow),
        };
        return new SafetensorsTensor
        {
            Name = name,
            DType = "F16",
            Type = DataType.F16,
            Shape = [decoder.Width, decoder.Height],
            Offset = trellis.Offset,
            ByteLength = converted.ByteSize,
            File = trellis.File,
            Converted = converted,
        };
    }

    /// <summary>
    /// A sign / scale vector as f16 values: the F16 tensor <c>suffix</c>, or the packed bitfield <c>packedSuffix</c> (bit i of uint16 j is
    /// element 16 j + i, set = -1, as exllamav3's <c>unpack_bf</c>).
    /// </summary>
    private static unsafe Half[] Signs(string module, IReadOnlyDictionary<string, SafetensorsTensor> tensors, string suffix, string packedSuffix, long length)
    {
        var values = new Half[length];
        if (tensors.TryGetValue(module + suffix, out var vector))
        {
            if (vector.DType != "F16" || vector.Shape.Length != 1 || vector.Shape[0] != length)
            {
                throw new NotSupportedException($"{module}{suffix}: [{string.Join(", ", vector.Shape)}] {vector.DType}, expected F16 [{length}].");
            }

            new ReadOnlySpan<Half>(vector.Pointer, (int)length).CopyTo(values);
            return values;
        }

        var packed = tensors[module + packedSuffix];
        if (packed.DType != "I16" || packed.Shape.Aggregate(1L, (a, b) => a * b) * 16 != length)
        {
            throw new NotSupportedException($"{module}{packedSuffix}: [{string.Join(", ", packed.Shape)}] {packed.DType}, expected I16 [{length / 16}].");
        }

        var words = new ReadOnlySpan<ushort>(packed.Pointer, (int)(length / 16));
        for (long i = 0; i < length; i++)
        {
            values[i] = ((words[(int)(i / 16)] >> (int)(i % 16)) & 1) != 0 ? Half.NegativeOne : Half.One;
        }

        return values;
    }
}
