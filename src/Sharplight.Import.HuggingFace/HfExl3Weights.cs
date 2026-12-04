using System.Text.RegularExpressions;
using Sharplight.Import.Safetensors;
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
/// rotations. Output rows are decoded on demand, some blocks of 128 at a time (<see cref="HfExl3Decoder"/>). Modules are padded to multiples of 128
/// in both features and trimmed back here (<see cref="HfExl3Padding"/>). exllamav3 cuts very wide MLPs into modules <c>X.slice.i</c>
/// (gate / up by output rows, down by input columns, <see cref="HfExl3Padding.TrimSlices"/>), and DeepSeek-V4's grouped output projection into
/// <c>attn.wo_a.slice.g</c> (older files <c>attn.wo_a.g</c>, by output rows), which are joined back into <c>X.weight</c>. Quantized token embeddings and
/// n-gram tables (no <c>suh</c> / <c>svh</c>) are another codec, decoded by <see cref="HfExl3Tables"/>.
/// </para>
/// </remarks>
internal static partial class HfExl3Weights
{
    private static readonly string[] s_suffixes = [".trellis", ".suh", ".svh", ".su", ".sv", ".mcg", ".mul1"];

    /// <summary>The checkpoint tensors with EXL3 modules replaced by dense weights; <paramref name="tensors"/> itself when there are none.</summary>
    /// <param name="config">The checkpoint config: modules padded to 128 are trimmed to its widths (<see cref="HfExl3Padding"/>).</param>
    /// <param name="tensors">The checkpoint tensors.</param>
    /// <exception cref="NotSupportedException">A module has an unreadable layout, or its real width is ambiguous.</exception>
    public static IReadOnlyDictionary<string, SafetensorsTensor> Resolve(HfConfig config, IReadOnlyDictionary<string, SafetensorsTensor> tensors)
    {
        var modules = Modules(tensors);
        if (modules.Count == 0 && !tensors.Keys.Any(name => name.EndsWith(".trellis", StringComparison.Ordinal)))
        {
            return tensors;
        }

        var result = new Dictionary<string, SafetensorsTensor>(tensors, StringComparer.Ordinal);
        var padding = new HfExl3Padding(config);
        HfExl3Tables.Resolve(tensors, result, stored => padding.EmbeddingWidth(stored, 256));
        var sliced = new SortedDictionary<string, SortedDictionary<int, string>>(StringComparer.Ordinal);
        foreach (string module in modules)
        {
            foreach (string suffix in s_suffixes)
            {
                result.Remove(module + suffix);
            }

            if (SliceName().Match(module) is { Success: true } slice)
            {
                if (!sliced.TryGetValue(slice.Groups[1].Value, out var parts))
                {
                    sliced[slice.Groups[1].Value] = parts = [];
                }

                parts[int.Parse(slice.Groups[2].Value, System.Globalization.CultureInfo.InvariantCulture)] = module;
                continue;
            }

            var weight = Convert(module, tensors, padding);

            result[module + ".weight"] = weight;
            if (tensors.TryGetValue(module + ".bias", out var bias) && bias.Shape.Length == 1 && bias.Shape[0] > weight.Shape[0])
            {
                result[module + ".bias"] = Trimmed(bias, weight.Shape[0], 1);
            }
        }

        foreach (var (module, parts) in sliced)
        {
            result[module + ".weight"] = JoinSlices(module, [.. parts.Values], parts.Keys.Max() + 1, tensors, padding);
        }

        // exllamav3 stores the modules it left unquantized padded as well (an lm_head kept in F16).
        foreach (var (name, tensor) in tensors)
        {
            if (!name.EndsWith(".weight", StringComparison.Ordinal) || tensor.Shape.Length != 2 || SafetensorsTensor.ElementBytes(tensor.DType) == 0)
            {
                continue;
            }

            string module = name[..^".weight".Length];
            var (outputs, inputs) = padding.TrimDense(module, tensor.Shape[0], tensor.Shape[1]);
            if ((outputs, inputs) != (tensor.Shape[0], tensor.Shape[1]))
            {
                result[name] = Trimmed(tensor, outputs, inputs);
                if (tensors.TryGetValue(module + ".bias", out var bias) && bias.Shape.Length == 1 && bias.Shape[0] > outputs)
                {
                    result[module + ".bias"] = Trimmed(bias, outputs, 1);
                }
            }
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

    /// <summary>
    /// The decoder of one EXL3 module (also used by the tests for the rotated weight), trimmed to <paramref name="real"/> (outputs, inputs) when
    /// given, else by <paramref name="padding"/> when given.
    /// </summary>
    /// <exception cref="NotSupportedException">The module has an unreadable layout.</exception>
    public static HfExl3Decoder CreateDecoder(string module, IReadOnlyDictionary<string, SafetensorsTensor> tensors, HfExl3Padding? padding = null,
        (long Outputs, long Inputs)? real = null)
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
        var (outputs, inputs) = real ?? padding?.Trim(module, width, height) ?? (width, height);
        if (outputs > width || inputs > height)
        {
            throw new NotSupportedException($"{name}: EXL3 module [{height}, {width}] is narrower than its real shape [{inputs}, {outputs}].");
        }

        return new HfExl3Decoder(trellis, (int)height, (int)width, bits, half, codebook, suh, svh) { Inputs = (int)inputs, Outputs = (int)outputs };
    }

    // exllamav3's slices X.slice.i; DeepSeek-V4 checkpoints of older exllamav3 versions name the wo_a groups wo_a.i.
    [GeneratedRegex(@"^(.+?)(?:\.slice|(?<=\.wo_a))\.(\d+)$")]
    private static partial Regex SliceName();

    /// <summary>The dense weight of <paramref name="module"/> joined from its EXL3 slices (<paramref name="slices"/>, in index order).</summary>
    /// <exception cref="NotSupportedException">Slices are missing or have biases, the module is stored whole too, or the slices do not fit together.</exception>
    private static SafetensorsTensor JoinSlices(string module, IReadOnlyList<string> slices, int count, IReadOnlyDictionary<string, SafetensorsTensor> tensors,
        HfExl3Padding padding)
    {
        if (slices.Count != count || tensors.ContainsKey(module + ".weight") || tensors.ContainsKey(module + ".trellis"))
        {
            throw new NotSupportedException($"{module}: EXL3 slices 0 .. {count - 1} expected and no whole module, found {slices.Count} slice(s).");
        }

        if (slices.FirstOrDefault(slice => tensors.ContainsKey(slice + ".bias")) is { } biased)
        {
            throw new NotSupportedException($"{biased}.bias: EXL3 slices with biases are not supported.");
        }

        var stored = slices.Select(slice => tensors[slice + ".trellis"].Shape is var t && t.Length == 3 ? (t[1] * 16, t[0] * 16)
            : throw new NotSupportedException($"{slice}.trellis: [{string.Join(", ", t)}] is not a known layout.")).ToList();
        var (rows, real) = padding.TrimSlices(module, stored);
        var decoders = slices.Select((slice, i) => CreateDecoder(slice, tensors, real: real[i])).ToArray();
        int outputs = rows ? decoders.Sum(d => d.Outputs) : decoders[0].Outputs;
        int inputs = rows ? decoders[0].Inputs : decoders.Sum(d => d.Inputs);
        var starts = new int[decoders.Length];
        for (int i = 1; i < decoders.Length; i++)
        {
            starts[i] = starts[i - 1] + (rows ? decoders[i - 1].Outputs : decoders[i - 1].Inputs);
        }

        Action<long, Span<byte>> decodeRow = rows
            ? (row, destination) =>
            {
                int slice = Array.FindLastIndex(starts, start => start <= row);
                decoders[slice].DecodeRow(row - starts[slice], destination);
            }
            : (row, destination) =>
            {
                for (int i = 0; i < decoders.Length; i++)
                {
                    decoders[i].DecodeRow(row, destination.Slice(starts[i] * 2, decoders[i].Inputs * 2));
                }
            };
        return Dense(module + ".weight", outputs, inputs, decodeRow, tensors[slices[0] + ".trellis"]);
    }

    private static SafetensorsTensor Convert(string module, IReadOnlyDictionary<string, SafetensorsTensor> tensors, HfExl3Padding padding)
    {
        var decoder = CreateDecoder(module, tensors, padding);
        return Dense(module + ".weight", decoder.Outputs, decoder.Inputs, decoder.DecodeRow, tensors[module + ".trellis"]);
    }

    /// <summary>A dense F16 weight [<paramref name="outputs"/>, <paramref name="inputs"/>] decoded row by row (placed at <paramref name="trellis"/>' bytes).</summary>
    private static SafetensorsTensor Dense(string name, int outputs, int inputs, Action<long, Span<byte>> decodeRow, SafetensorsTensor trellis)
    {
        var converted = new WeightInfo
        {
            Name = name,
            Type = DataType.F16,
            Shape = new Shape([(Dim)outputs, (Dim)inputs]),
            Source = new HfRowConvertedSource(outputs, inputs * 2L, decodeRow),
        };
        return new SafetensorsTensor
        {
            Name = name,
            DType = "F16",
            Type = DataType.F16,
            Shape = [outputs, inputs],
            Offset = trellis.Offset,
            ByteLength = converted.ByteSize,
            File = trellis.File,
            Converted = converted,
        };
    }

    /// <summary>The first <paramref name="rows"/> rows and <paramref name="columns"/> columns of a stored tensor (a bias has rows of one value).</summary>
    private static unsafe SafetensorsTensor Trimmed(SafetensorsTensor tensor, long rows, long columns)
    {
        int size = SafetensorsTensor.ElementBytes(tensor.DType);
        long storedRow = (tensor.Shape.Length > 1 ? tensor.Shape[1] : 1) * size;
        long rowBytes = columns * size;
        long[] shape = tensor.Shape.Length > 1 ? [rows, columns] : [rows];
        var type = tensor.Type ?? throw new NotSupportedException($"{tensor.Name}: padded EXL3 tensor of unsupported dtype '{tensor.DType}'.");
        return new SafetensorsTensor
        {
            Name = tensor.Name,
            DType = tensor.DType,
            Type = type,
            Shape = shape,
            Offset = tensor.Offset,
            ByteLength = rows * rowBytes,
            File = tensor.File,
            Converted = rowBytes == storedRow
                ? null // a prefix of the stored bytes
                : new WeightInfo
                {
                    Name = tensor.Name,
                    Type = type,
                    Shape = new Shape(shape.Select(d => (Dim)d)),
                    Source = new HfRowConvertedSource(rows, rowBytes,
                        (row, destination) => new ReadOnlySpan<byte>(tensor.Pointer + row * storedRow, destination.Length).CopyTo(destination)),
                },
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
