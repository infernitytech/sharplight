using System.Text.RegularExpressions;
using Sharplight.Import.Safetensors;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// exllamav3's trellis-quantized row tables (<c>quant/exl3_lib/ngram_codec.py</c>): token embeddings <c>X.trellis</c> + <c>X.signs</c> and
/// hashed n-gram tables <c>X.trellis</c> (or row shards <c>X.shard_i.trellis</c>) + <c>X.head_bias</c> / <c>X.head_offsets</c> /
/// <c>X.head_vocab_sizes</c> / <c>X.layer_multipliers</c>, decoded to the dense F16 <c>X.weight</c> (<c>X.shard_i.weight</c>) of the
/// original checkpoint.
/// </summary>
/// <remarks>
/// A ring is a tail-biting trellis over the MUL1 codebook with an f16 scale: I16 words <c>[scale bits, dim · K / 16 stream words]</c>; stream
/// bits [i K, (i + 1) K) are the low K bits of position i's 16-bit state, whose higher bits are the symbols of the positions before it (cyclic).
/// An n-gram row is one ring of the head width plus the bias of the head that owns the row (the last head whose offset is at most the row),
/// <c>row = f16(mul1(state) · scale + bias)</c>. A token embedding row is the hidden size padded to a multiple of 256, one ring per 256-wide
/// group, each rotated back by the orthonormal Walsh-Hadamard transform and the group's signs, <c>f16(hadamard(mul1(state) · scale) · signs)</c>
/// (float32, butterflies in exllamav3's order), then trimmed to the hidden size. This is the codec's torch reference (<c>dequant_rows</c>), which
/// the CUDA kernel matches.
/// </remarks>
internal static partial class HfExl3Tables
{
    /// <summary>Width of a token embedding group.</summary>
    private const int GroupWidth = 256;

    private static readonly string[] s_ngramAux = [".head_bias", ".head_offsets", ".head_vocab_sizes", ".layer_multipliers"];

    private static readonly Lazy<float[]> s_mul1 = new(() =>
    {
        var values = new float[65536];
        double inverse = (double)BitConverter.UInt16BitsToHalf(0x1EEE);
        double bias = (double)BitConverter.UInt16BitsToHalf(0xC931);
        for (uint s = 0; s < values.Length; s++)
        {
            uint x = s * 0x83DCD12Du;
            uint sum = (x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + (x >> 24);
            values[s] = (float)(Half)((1024 + sum) * inverse + bias);   // exact in double, rounded once
        }

        return values;
    });

    [GeneratedRegex(@"^(.+)\.shard_(\d+)\.trellis$")]
    private static partial Regex ShardName();

    /// <summary>Replaces every quantized table of <paramref name="tensors"/> in <paramref name="result"/> by its dense weight.</summary>
    /// <param name="tensors">The checkpoint tensors.</param>
    /// <param name="result">The resolved tensors: the trellis, sign and n-gram hash tensors are replaced by the dense weights.</param>
    /// <param name="hidden">The real width of a token embedding row stored <c>groups · 256</c> wide (exllamav3 pads it).</param>
    /// <exception cref="NotSupportedException">A table has an unreadable layout.</exception>
    public static void Resolve(IReadOnlyDictionary<string, SafetensorsTensor> tensors, Dictionary<string, SafetensorsTensor> result, Func<long, long> hidden)
    {
        foreach (string name in tensors.Keys.Where(n => n.EndsWith(".trellis", StringComparison.Ordinal)).Order(StringComparer.Ordinal))
        {
            string module = name[..^".trellis".Length];
            var shard = ShardName().Match(name);
            string table = shard.Success ? shard.Groups[1].Value : module;
            if (tensors.ContainsKey(table + ".head_offsets"))
            {
                result.Remove(name);
                result[module + ".weight"] = NGramTable(table, module, tensors);
            }
            else if (!shard.Success && tensors.ContainsKey(module + ".signs"))
            {
                result.Remove(name);
                result.Remove(module + ".signs");
                result[module + ".weight"] = Embedding(module, tensors, hidden);
            }
        }

        foreach (string name in tensors.Keys.Where(n => n.EndsWith(".head_offsets", StringComparison.Ordinal)))
        {
            string table = name[..^".head_offsets".Length];
            if (!tensors.Keys.Any(n => n.StartsWith(table + ".", StringComparison.Ordinal) && n.EndsWith(".trellis", StringComparison.Ordinal)))
            {
                continue;
            }

            foreach (string suffix in s_ngramAux)
            {
                result.Remove(table + suffix);
            }
        }
    }

    /// <summary>The dense token embedding [rows, hidden] of <c>module.trellis</c> [rows, G (1 + 16 K)] with <c>module.signs</c> F16 [G, 256].</summary>
    private static unsafe SafetensorsTensor Embedding(string module, IReadOnlyDictionary<string, SafetensorsTensor> tensors, Func<long, long> hidden)
    {
        var trellis = tensors[module + ".trellis"];
        var signs = tensors[module + ".signs"];
        if (trellis.DType != "I16" || trellis.Shape.Length != 2 || signs.DType != "F16" || signs.Shape.Length != 2 || signs.Shape[1] != GroupWidth
            || signs.Shape[0] == 0 || trellis.Shape[1] % signs.Shape[0] != 0)
        {
            throw new NotSupportedException($"{module}: EXL3 quantized embedding trellis [{string.Join(", ", trellis.Shape)}] {trellis.DType} with signs "
                + $"[{string.Join(", ", signs.Shape)}] {signs.DType} is not a known layout.");
        }

        int groups = (int)signs.Shape[0];
        int ringWords = (int)(trellis.Shape[1] / groups);
        int bits = RingBits(module, ringWords, GroupWidth);
        long rows = trellis.Shape[0];
        int width = (int)hidden(groups * (long)GroupWidth);
        if (width > groups * GroupWidth || width <= (groups - 1) * GroupWidth)
        {
            throw new NotSupportedException($"{module}: EXL3 quantized embedding of {groups} groups of {GroupWidth} cannot hold {width} features.");
        }

        var signValues = new float[groups * GroupWidth];
        var stored = new ReadOnlySpan<Half>(signs.Pointer, signValues.Length);
        for (int i = 0; i < signValues.Length; i++)
        {
            signValues[i] = (float)stored[i];
        }

        long rowWords = trellis.Shape[1];
        return Dense(module + ".weight", rows, width, trellis, (row, destination) =>
        {
            var words = new ReadOnlySpan<ushort>((ushort*)trellis.Pointer + row * rowWords, (int)rowWords);
            var output = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, Half>(destination);
            Span<float> group = stackalloc float[GroupWidth];
            for (int g = 0; g < groups; g++)
            {
                DecodeRing(words.Slice(g * ringWords, ringWords), bits, group);
                Hadamard(group);
                int count = Math.Min(GroupWidth, width - g * GroupWidth);
                for (int i = 0; i < count; i++)
                {
                    output[g * GroupWidth + i] = (Half)(group[i] * signValues[g * GroupWidth + i]);
                }
            }
        });
    }

    /// <summary>
    /// The dense n-gram rows of <paramref name="part"/> (<paramref name="table"/> itself or one of its row shards), each row decoded with the bias of
    /// the head that owns its index in the whole table.
    /// </summary>
    private static unsafe SafetensorsTensor NGramTable(string table, string part, IReadOnlyDictionary<string, SafetensorsTensor> tensors)
    {
        var trellis = tensors[part + ".trellis"];
        var offsets = tensors[table + ".head_offsets"];
        // exllamav3 reads the row width as the config's head dimension; the bias, written by every conversion, carries it here.
        var bias = tensors.TryGetValue(table + ".head_bias", out var b) ? b
            : throw new NotSupportedException($"{table}: EXL3 n-gram table without head_bias.");
        if (trellis.DType != "I16" || trellis.Shape.Length != 2 || offsets.DType != "I64" || offsets.Shape.Length != 1 || offsets.Shape[0] == 0
            || bias.DType != "F16" || bias.Shape.Length != 2 || bias.Shape[0] != offsets.Shape[0])
        {
            throw new NotSupportedException($"{part}: EXL3 n-gram trellis [{string.Join(", ", trellis.Shape)}] {trellis.DType} with head_offsets "
                + $"[{string.Join(", ", offsets.Shape)}] {offsets.DType} and head_bias [{string.Join(", ", bias.Shape)}] {bias.DType} is not a known layout.");
        }

        int width = (int)bias.Shape[1];
        int ringWords = (int)trellis.Shape[1];
        int bits = RingBits(part, ringWords, width);
        long first = 0;
        if (part != table)
        {
            // All shards but the last hold shard_0's row count (exllamav3 RowTable).
            int index = int.Parse(part[(part.LastIndexOf('_') + 1)..], System.Globalization.CultureInfo.InvariantCulture);
            first = index * (tensors.TryGetValue(table + ".shard_0.trellis", out var zero) ? zero.Shape[0]
                : throw new NotSupportedException($"{table}: EXL3 n-gram shards without shard_0."));
        }

        int heads = (int)offsets.Shape[0];
        var headOffsets = new ReadOnlySpan<long>(offsets.Pointer, heads).ToArray();
        var biases = new float[heads * width];
        var storedBias = new ReadOnlySpan<Half>(bias.Pointer, biases.Length);
        for (int i = 0; i < biases.Length; i++)
        {
            biases[i] = (float)storedBias[i];
        }

        return Dense(part + ".weight", trellis.Shape[0], width, trellis, (row, destination) =>
        {
            long index = first + row;
            int head = Math.Clamp(UpperBound(headOffsets, index) - 1, 0, heads - 1);
            var output = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, Half>(destination);
            Span<float> values = stackalloc float[width];
            DecodeRing(new ReadOnlySpan<ushort>((ushort*)trellis.Pointer + row * ringWords, ringWords), bits, values);
            for (int i = 0; i < width; i++)
            {
                output[i] = (Half)(values[i] + biases[head * width + i]);
            }
        });
    }

    /// <summary>The bits per value K of a ring of <paramref name="words"/> I16 over <paramref name="width"/> values (<c>words = 1 + width K / 16</c>).</summary>
    private static int RingBits(string name, int words, int width)
    {
        long bits = (words - 1) * 16L / width;
        if (bits < 1 || bits > 16 || 1 + width * bits / 16 != words || width * bits % 16 != 0)
        {
            throw new NotSupportedException($"{name}: EXL3 ring of {words} words over {width} values is not 1 + {width} K / 16 words for K = 1..16.");
        }

        return (int)bits;
    }

    /// <summary>Decodes one ring (scale word, then the cyclic K-bit symbol stream) into <c>f32(mul1(state)) · f32(scale)</c>.</summary>
    internal static void DecodeRing(ReadOnlySpan<ushort> ring, int bits, Span<float> values)
    {
        int dim = values.Length;
        float scale = (float)BitConverter.UInt16BitsToHalf(ring[0]);
        var stream = ring[1..];
        int words = stream.Length;
        uint mask = (1u << bits) - 1;
        Span<uint> symbols = dim <= 1024 ? stackalloc uint[dim] : new uint[dim];
        for (int i = 0; i < dim; i++)
        {
            int bit = i * bits;
            uint window = stream[bit >> 4] | ((uint)stream[((bit >> 4) + 1) % words] << 16);
            symbols[i] = (window >> (bit & 15)) & mask;
        }

        var codebook = s_mul1.Value;
        int steps = (15 + bits) / bits;
        for (int i = 0; i < dim; i++)
        {
            uint state = 0;
            for (int j = 0; j < steps; j++)
            {
                state |= symbols[((i - j) % dim + dim) % dim] << (j * bits);
            }

            values[i] = codebook[state & 0xFFFF] * scale;
        }
    }

    /// <summary>The orthonormal Walsh-Hadamard transform of a power-of-two row in float32, in exllamav3's butterfly order.</summary>
    internal static void Hadamard(Span<float> x)
    {
        int n = x.Length;
        for (int h = 1; h < n; h *= 2)
        {
            for (int block = 0; block < n; block += 2 * h)
            {
                for (int k = block; k < block + h; k++)
                {
                    float a = x[k];
                    float b = x[k + h];
                    x[k] = a + b;
                    x[k + h] = a - b;
                }
            }
        }

        float norm = 1f / MathF.Sqrt(n);
        for (int i = 0; i < n; i++)
        {
            x[i] *= norm;
        }
    }

    /// <summary>The number of entries of the ascending <paramref name="values"/> that are at most <paramref name="key"/>.</summary>
    private static int UpperBound(long[] values, long key)
    {
        int low = 0;
        int high = values.Length;
        while (low < high)
        {
            int middle = (low + high) / 2;
            if (values[middle] <= key)
            {
                low = middle + 1;
            }
            else
            {
                high = middle;
            }
        }

        return low;
    }

    /// <summary>A dense F16 weight [<paramref name="rows"/>, <paramref name="width"/>] decoded row by row (placed at <paramref name="trellis"/>' bytes).</summary>
    private static SafetensorsTensor Dense(string name, long rows, int width, SafetensorsTensor trellis, Action<long, Span<byte>> decodeRow)
    {
        var converted = new WeightInfo
        {
            Name = name,
            Type = DataType.F16,
            Shape = new Shape([(Dim)rows, (Dim)width]),
            Source = new HfRowConvertedSource(rows, width * 2L, decodeRow),
        };
        return new SafetensorsTensor
        {
            Name = name,
            DType = "F16",
            Type = DataType.F16,
            Shape = [rows, width],
            Offset = trellis.Offset,
            ByteLength = converted.ByteSize,
            File = trellis.File,
            Converted = converted,
        };
    }
}
