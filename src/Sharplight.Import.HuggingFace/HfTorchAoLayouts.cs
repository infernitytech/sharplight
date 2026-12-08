using System.Text.Json;
using Sharplight.Import.Safetensors;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// torchao checkpoints (<c>quantization_config.quant_method = "torchao"</c>, saved through transformers with safetensors, torchao 0.18): a
/// quantized weight <c>X.weight</c> is stored as the parts of its tensor subclass, <c>X._weight_qdata</c>, <c>X._weight_scale</c> and, for
/// integer weights, <c>X._weight_zero_point</c>:
/// <list type="bullet">
/// <item><c>Int8WeightOnlyConfig</c> / <c>Int8DynamicActivationInt8WeightConfig</c> (<c>Int8Tensor</c>): I8 [N, K] codes, scales [N, K / group size] (per row:
/// [N, 1]), I8 zero points of the same shape; value = (code - zero point) * scale. The codes become unsigned ones with the zero point + 128
/// (<see cref="HfIntegerWeights"/>); activations are not quantized here. torchao stores f32 scales: those of a BF16 model are BF16 values (f16-exact in practice) and keep the integer
/// block type, scales that are not f16 values decode to BF16.</item>
/// <item><c>Float8WeightOnlyConfig</c> / <c>Float8DynamicActivationFloat8WeightConfig</c> (<c>Float8Tensor</c>): F8_E4M3 codes with f32 scales,
/// renamed to <c>X.weight</c> / <c>X.weight_scale</c> for the FP8 path (<see cref="HfFp8Weights"/>).</item>
/// <item><c>IntxWeightOnlyConfig</c> / <c>Int8DynamicActivationIntxWeightConfig</c> (<c>IntxUnpackedToInt8Tensor</c>): as int8, with codes of
/// <c>target_dtype</c>'s 1 to 8 bits (up to 4 bits become <c>q4z_*</c>).</item>
/// <item><c>Int4WeightOnlyConfig</c> / <c>Float8DynamicActivationInt4WeightConfig</c>, packing formats <c>plain</c> (<c>Int4Tensor</c>) and
/// <c>tile_packed_to_4d</c> (<c>Int4TilePackedTo4dTensor</c>, <c>X._weight_scale_and_zero</c>): value = (code - 8) * scale + zero. Symmetric
/// weights become <c>q4z_*</c>, the others <c>q4_1</c> with the bias zero - 8 * scale rounded to f16 (exact for tinygemm qparams, not always for the
/// default <c>plain</c> format and HQQ; #522), BF16 where a scale is no f16 value or a bias exceeds the f16 range.</item>
/// <item><c>Int4WeightOnlyOpaqueTensorConfig</c> (<c>Int4OpaqueTensor</c>, packed for CPUs; <c>PrototypeInt4WeightOnlyConfig</c> since torchao
/// 0.18): the same values, in the nibble order of the CPU the checkpoint was built on, which <see cref="HfTorchAoCpuOrder"/> finds.</item>
/// <item><c>X._weight_act_pre_scale</c> (AWQ / SmoothQuant): folded into the weight, which decodes to BF16.</item>
/// </list>
/// The tensor subclass, its bits and its shape come from the safetensors metadata torchao writes (<c>X.weight</c> -&gt; <c>{"_type", "_data"}</c>).
/// The preshuffled int4, NF4 and other opaque CPU tensors (which torchao cannot save as safetensors), <c>Int4OpaqueTensor</c> for dynamic int8
/// activations (da8w4), <c>Int4PlainInt32Tensor</c> (XPU / NPU) and the pre-0.9 <c>AffineQuantizedTensor</c> layouts are not read.
/// </summary>
internal static unsafe class HfTorchAoLayouts
{
    private const string Codes = "._weight_qdata";

    /// <summary>The checkpoint tensors with Float8 weights renamed to the FP8 scale layout (the others unchanged).</summary>
    /// <param name="tensors">The checkpoint tensors.</param>
    public static IReadOnlyDictionary<string, SafetensorsTensor> RenameFloat8(IReadOnlyDictionary<string, SafetensorsTensor> tensors)
    {
        var result = new Dictionary<string, SafetensorsTensor>(StringComparer.Ordinal);
        bool any = false;
        foreach (var (name, tensor) in tensors)
        {
            string? stem = name.EndsWith(Codes, StringComparison.Ordinal) ? name[..^Codes.Length] : null;
            if (stem is not null && tensor.DType == "F8_E4M3" && tensors.ContainsKey(stem + "._weight_scale"))
            {
                result[stem + ".weight"] = HfQuantoLayouts.Renamed(tensor, stem + ".weight");
                any = true;
            }
            else if (name.EndsWith("._weight_scale", StringComparison.Ordinal) && tensors.TryGetValue(name[..^"._weight_scale".Length] + Codes, out var codes)
                && codes.DType == "F8_E4M3")
            {
                result[name[..^"._weight_scale".Length] + ".weight_scale"] = HfQuantoLayouts.Renamed(tensor, name[..^"._weight_scale".Length] + ".weight_scale");
            }
            else
            {
                result[name] = tensor;
            }
        }

        return any ? result : tensors;
    }

    /// <summary>The layouts of the integer torchao modules among <paramref name="tensors"/>; their tensors are added to <paramref name="consumed"/>.</summary>
    /// <param name="tensors">The checkpoint tensors.</param>
    /// <param name="consumed">Receives the tensors the layouts replace.</param>
    /// <exception cref="NotSupportedException">The tensor subclass is not read, or its scales do not fit the weight.</exception>
    public static List<HfIntegerLayout> Find(IReadOnlyDictionary<string, SafetensorsTensor> tensors, HashSet<string> consumed)
    {
        var layouts = new List<HfIntegerLayout>();
        var opaque = new List<Parts>();
        var descriptions = new Descriptions(tensors.Values.Select(tensor => tensor.File).Distinct());
        foreach (var (name, data) in tensors)
        {
            if (!name.EndsWith(Codes, StringComparison.Ordinal) || data.DType == "F8_E4M3")
            {
                continue;
            }

            string stem = name[..^Codes.Length];
            tensors.TryGetValue(stem + "._weight_scale", out var scale);
            tensors.TryGetValue(stem + "._weight_zero_point", out var zero);
            tensors.TryGetValue(stem + "._weight_scale_and_zero", out var scaleAndZero);
            tensors.TryGetValue(stem + "._weight_act_pre_scale", out var preScale);
            var parts = new Parts(stem, data, scale, zero, scaleAndZero, preScale, descriptions.For(stem + ".weight"));
            var layout = parts.Type switch
            {
                "Int4OpaqueTensor" => null,   // below, all together
                "Int8Tensor" => Unpacked(parts, 8),
                "IntxUnpackedToInt8Tensor" => Unpacked(parts, parts.TargetBits),
                "Int4Tensor" => Plain4(parts),
                "Int4TilePackedTo4dTensor" => TilePacked4(parts),
                _ => throw new NotSupportedException($"{stem}: torchao {parts.Type} weights ({data.DType} [{string.Join(", ", data.Shape)}]) are not read."),
            };
            consumed.UnionWith(new[] { data, scale, zero, scaleAndZero, preScale }.OfType<SafetensorsTensor>().Select(part => part.Name));
            if (layout is null)
            {
                opaque.Add(parts);
            }
            else
            {
                layouts.Add(layout);
            }
        }

        layouts.AddRange(Opaque4(opaque));
        return layouts;
    }

    /// <summary>
    /// The descriptions (<c>{"_type", "_data"}</c>) of the tensor subclasses, which torchao writes into the safetensors metadata under the
    /// parameter names. transformers may rename the tensors of a model while saving it and leave these names as they are (Gemma 3: tensor
    /// <c>language_model.model.layers.0...</c>, metadata <c>model.language_model.layers.0...</c>): a name without an entry takes the one that
    /// shares most trailing name components, then most components at all, unless two of those differ.
    /// </summary>
    private sealed class Descriptions
    {
        private readonly Dictionary<string, string> _byName = new(StringComparer.Ordinal);
        private readonly Dictionary<string, List<string[]>> _byModule = new(StringComparer.Ordinal);

        public Descriptions(IEnumerable<SafetensorsFile> files)
        {
            foreach (var (name, text) in files.SelectMany(file => file.Metadata))
            {
                if (!name.EndsWith(".weight", StringComparison.Ordinal) || text.Contains("\"_type\": \"Tensor\"", StringComparison.Ordinal)
                    || !_byName.TryAdd(name, text))
                {
                    continue;
                }

                string[] components = name.Split('.');
                if (!_byModule.TryGetValue(components[^2], out var names))
                {
                    _byModule[components[^2]] = names = [];
                }

                names.Add(components);
            }
        }

        public JsonElement For(string parameter)
        {
            if ((_byName.GetValueOrDefault(parameter) ?? Closest(parameter.Split('.'))) is not { } text)
            {
                return default;
            }

            try
            {
                using var document = JsonDocument.Parse(text);
                return document.RootElement.Clone();
            }
            catch (JsonException)
            {
                return default;
            }
        }

        private string? Closest(string[] components)
        {
            if (components.Length < 2 || !_byModule.TryGetValue(components[^2], out var candidates))
            {
                return null;
            }

            (int Trailing, int Shared) Score(string[] candidate)
            {
                int trailing = 0;
                while (trailing < Math.Min(candidate.Length, components.Length) && candidate[^(trailing + 1)] == components[^(trailing + 1)])
                {
                    trailing++;
                }

                return (trailing, candidate.Intersect(components, StringComparer.Ordinal).Count());
            }

            var best = candidates.GroupBy(Score).MaxBy(group => group.Key)!.Select(name => _byName[string.Join('.', name)]).Distinct(StringComparer.Ordinal).ToList();
            return best.Count == 1 ? best[0] : null;
        }
    }

    /// <summary>The stored parts of one quantized weight and torchao's description of it.</summary>
    private sealed record Parts(string Stem, SafetensorsTensor Data, SafetensorsTensor? Scale, SafetensorsTensor? Zero, SafetensorsTensor? ScaleAndZero,
        SafetensorsTensor? PreScale, JsonElement Description)
    {
        /// <summary>The tensor subclass: as described, else recognized by its parts.</summary>
        public string Type => Description.StringOrNull("_type")
            ?? (ScaleAndZero is not null ? Data.DType == "I32" && Data.Shape.Length == 4 ? "Int4TilePackedTo4dTensor"
                : Data is { DType: "U8", Shape.Length: 2 } ? "Int4OpaqueTensor" : "opaque int4"
                : Data.DType != "I8" || Data.Shape.Length != 2 || Scale is null ? "unknown"
                : Zero is { DType: "BF16" or "F16" or "F32", Shape.Length: 2 } && Zero.Shape[0] != Data.Shape[0] && Zero.Shape[1] == Data.Shape[0] ? "Int4Tensor"
                : "Int8Tensor");

        /// <summary>The bits of <c>target_dtype</c> (torch.int1 ... torch.int8); 8 when not described.</summary>
        public int TargetBits => Attribute("target_dtype") is { ValueKind: JsonValueKind.Object } target
            && target.StringOrNull("_data") is { } name && name.StartsWith("int", StringComparison.Ordinal)
            && int.TryParse(name.AsSpan(3), out int bits) && bits is >= 1 and <= 8 ? bits : 8;

        /// <summary>The [N, K] shape of the weight as described, or null.</summary>
        public long[]? Shape => Longs("shape");

        /// <summary>The block size [1, group size] as described, or null.</summary>
        public long[]? BlockSize => Longs("block_size");

        /// <summary>How the activations are quantized (<c>act_mapping_type</c> of an <c>Int4OpaqueTensor</c>), or null.</summary>
        public string? ActivationMapping => Attribute("act_mapping_type") is { ValueKind: JsonValueKind.String } value ? value.GetString() : null;

        /// <summary>The factors per input column (<c>act_pre_scale</c>), or null.</summary>
        /// <param name="columns">The weight's columns.</param>
        public float[]? ColumnScales(long columns)
        {
            if (PreScale is null)
            {
                return null;
            }

            long count = Count(PreScale);
            if (count != columns && count != 1)
            {
                throw Misfit(PreScale, $"{columns} columns");
            }

            var scales = new float[columns];
            for (long k = 0; k < columns; k++)
            {
                scales[k] = HfPackedBits.Float(PreScale, count == 1 ? 0 : k);
            }

            return scales;
        }

        public NotSupportedException Misfit(SafetensorsTensor part, string what)
            => new($"{Stem}: torchao {part.Name} [{string.Join(", ", part.Shape)}] does not fit the weight ({what}).");

        private JsonElement? Attribute(string name) => Description.ValueKind == JsonValueKind.Object
            && Description.TryGetProperty("_data", out var data) && data.ValueKind == JsonValueKind.Object && data.TryGetProperty(name, out var value) ? value : null;

        private long[]? Longs(string name) => Attribute(name) is { ValueKind: JsonValueKind.Array } value
            ? [.. value.EnumerateArray().Select(d => d.GetInt64())] : null;
    }

    private static long Count(SafetensorsTensor tensor) => tensor.Shape.Aggregate(1L, (a, d) => a * d);

    /// <summary>Int8Tensor and IntxUnpackedToInt8Tensor: one byte per code, scales and zero points [N, K / group size].</summary>
    private static HfIntegerLayout Unpacked(Parts parts, int bits)
    {
        var (stem, data) = (parts.Stem, parts.Data);
        if (data.DType != "I8" || data.Shape.Length != 2 || parts.Scale is not { } scale)
        {
            throw new NotSupportedException($"{stem}: torchao {parts.Type} weights with {data.DType} [{string.Join(", ", data.Shape)}] codes are not read.");
        }

        var zero = parts.Zero;
        long rows = data.Shape[0];
        long columns = data.Shape[1];
        long scaleCount = Count(scale);
        long groups = scaleCount / rows;
        if (scaleCount % rows != 0 || groups == 0 || columns % groups != 0)
        {
            throw parts.Misfit(scale, $"{rows} x {columns}");
        }

        if (zero is not null && Count(zero) != scaleCount)
        {
            throw parts.Misfit(zero, $"{rows} x {columns}");
        }

        bool floatZeros = zero is not null && zero.DType != "I8";
        nint codes = (nint)data.Pointer;
        nint zeros = zero is null || floatZeros ? 0 : (nint)zero.Pointer;
        int middle = 1 << (bits - 1);
        return new HfIntegerLayout
        {
            Name = stem + ".weight",
            Origin = data,
            Bits = bits,
            Rows = rows,
            Columns = columns,
            GroupSize = columns / groups,
            ScalesFitHalf = HfPackedBits.FitsHalf(scale) && (!floatZeros || AllFitHalf(scaleCount, i => HfPackedBits.Float(zero!, i) + (double)middle)),
            ColumnScales = parts.ColumnScales(columns),
            DecodeRow = (n, rowCodes, rowScales, rowZeros) =>
            {
                sbyte* row = (sbyte*)codes + n * columns;
                for (long k = 0; k < columns; k++)
                {
                    int code = row[k] + middle;
                    if ((uint)code >= (uint)(2 * middle))
                    {
                        throw new InvalidDataException($"{stem}: torchao code {row[k]} is outside the int{bits} range.");
                    }

                    rowCodes[(int)k] = (byte)code;
                }

                for (long g = 0; g < groups; g++)
                {
                    rowScales[(int)g] = HfPackedBits.Float(scale, n * groups + g);
                    rowZeros[(int)g] = middle + (floatZeros ? HfPackedBits.Float(zero!, n * groups + g)
                        : zeros == 0 ? 0 : *((sbyte*)zeros + n * groups + g));
                }
            },
        };
    }

    /// <summary>Int4Tensor (packing format <c>plain</c>): signed nibbles [N, K / 2], the first in the low nibble, scales and zeros [K / group size, N].</summary>
    private static HfIntegerLayout Plain4(Parts parts)
    {
        var (stem, data) = (parts.Stem, parts.Data);
        if (data.DType is not ("I8" or "U8") || data.Shape.Length != 2 || parts.Scale is not { Shape.Length: 2 } scale)
        {
            throw new NotSupportedException($"{stem}: torchao Int4Tensor weights with {data.DType} [{string.Join(", ", data.Shape)}] codes are not read.");
        }

        long rows = data.Shape[0];
        long columns = data.Shape[1] * 2;
        long groups = scale.Shape[0];
        if (scale.Shape[1] != rows || groups == 0 || columns % groups != 0)
        {
            throw parts.Misfit(scale, $"{rows} x {columns}");
        }

        if (parts.Zero is { } zero && Count(zero) != groups * rows)
        {
            throw parts.Misfit(zero, $"{rows} x {columns}");
        }

        nint packed = (nint)data.Pointer;
        return Tinygemm(parts, rows, columns, columns / groups,
            (n, g) => HfPackedBits.Float(scale, g * rows + n),
            (n, g) => parts.Zero is { } z ? HfPackedBits.Float(z, g * rows + n) : 0f,
            (n, rowCodes) =>
            {
                byte* row = (byte*)packed + n * (columns / 2);
                for (int k = 0; k < rowCodes.Length; k++)
                {
                    rowCodes[k] = (byte)(((row[k >> 1] >> ((k & 1) * 4)) & 0xF) ^ 8);   // the signed code plus 8
                }
            });
    }

    /// <summary>
    /// Int4TilePackedTo4dTensor (packing format <c>tile_packed_to_4d</c>, the CUDA tinygemm layout): I32 [N' / 8, K' / 128, 32, 4], unsigned
    /// nibbles of tiles of 8 rows by 128 columns (N', K': N and K padded to multiples of 8 and 1024); <c>scale_and_zero</c> [K' / group size, N', 2].
    /// Within a tile, word w of lane l holds in nibble i the code of row l / 4, column 32 w + 8 (i mod 4) + i / 4 + 2 (l mod 4).
    /// </summary>
    private static HfIntegerLayout TilePacked4(Parts parts)
    {
        const int Lanes = 32, Words = 4, TileRows = 8, TileColumns = 128;
        var (stem, data) = (parts.Stem, parts.Data);
        if (data.DType != "I32" || data.Shape is not [_, _, Lanes, Words] || parts.ScaleAndZero is not { } scaleAndZero)
        {
            throw new NotSupportedException($"{stem}: torchao Int4TilePackedTo4dTensor weights with {data.DType} [{string.Join(", ", data.Shape)}] codes are not read.");
        }

        long paddedRows = data.Shape[0] * TileRows;
        long tiles = data.Shape[1];
        long paddedColumns = tiles * TileColumns;
        if (parts.Shape is not { Length: 2 } shape)
        {
            throw new NotSupportedException($"{stem}: torchao Int4TilePackedTo4dTensor weights are padded; the safetensors metadata must give their shape.");
        }

        long rows = shape[0];
        long columns = shape[1];
        long groups = scaleAndZero.Shape[0];
        if (rows > paddedRows || columns > paddedColumns || scaleAndZero.Shape is not [_, _, 2] || scaleAndZero.Shape[1] != paddedRows || groups == 0
            || paddedColumns % groups != 0 || columns % (paddedColumns / groups) != 0)
        {
            throw parts.Misfit(scaleAndZero, $"{rows} x {columns}");
        }

        nint packed = (nint)data.Pointer;
        return Tinygemm(parts, rows, columns, paddedColumns / groups,
            (n, g) => HfPackedBits.Float(scaleAndZero, (g * paddedRows + n) * 2),
            (n, g) => HfPackedBits.Float(scaleAndZero, (g * paddedRows + n) * 2 + 1),
            (n, rowCodes) =>
            {
                uint* tileRow = (uint*)packed + n / TileRows * tiles * Lanes * Words;
                int firstLane = (int)(n % TileRows) * 4;
                for (int k = 0; k < rowCodes.Length; k++)
                {
                    int column = k % TileColumns;
                    int lane = firstLane + column % 8 / 2;
                    int nibble = column % 32 / 8 + 4 * (column & 1);
                    uint word = tileRow[k / TileColumns * (Lanes * Words) + lane * Words + column / 32];
                    rowCodes[k] = (byte)((word >> (4 * nibble)) & 0xF);
                }
            });
    }

    /// <summary>
    /// Int4OpaqueTensor (<c>_convert_weight_to_int4pack_for_cpu</c>): U8 [N, K / 2] unsigned nibbles in a CPU's order
    /// (<see cref="HfTorchAoCpuOrder"/>), <c>scale_and_zero</c> [K / group size, N, 2].
    /// </summary>
    private static IEnumerable<HfIntegerLayout> Opaque4(List<Parts> weights)
    {
        if (weights.Count == 0)
        {
            return [];
        }

        var packed = weights.ConvertAll(OpaqueWeight);
        if (HfTorchAoCpuOrder.Detect(packed) is not { } order)
        {
            throw new NotSupportedException($"{weights[0].Stem}: torchao Int4OpaqueTensor weights are packed in the order of the CPU they were built on, "
                + "and the codes of this checkpoint do not fit their scales in any known order clearly better than in the others.");
        }

        return weights.Zip(packed, (parts, weight) => Tinygemm(parts, weight.Rows, weight.Columns, weight.GroupSize,
            (n, g) => weight.ScaleAndZero(n, g).Scale,
            (n, g) => weight.ScaleAndZero(n, g).Zero,
            (n, rowCodes) => order.Read((byte*)weight.Packed, weight.Rows, weight.Columns, n, 0, rowCodes)));
    }

    private static HfTorchAoCpuOrder.Weight OpaqueWeight(Parts parts)
    {
        var (stem, data) = (parts.Stem, parts.Data);
        if (parts.ActivationMapping is { } activations)
        {
            throw new NotSupportedException($"{stem}: torchao Int4OpaqueTensor weights for dynamic int8 activations ({activations}) are not read.");
        }

        if (data.DType != "U8" || data.Shape.Length != 2 || parts.ScaleAndZero is not { } scaleAndZero)
        {
            throw new NotSupportedException($"{stem}: torchao Int4OpaqueTensor weights with {data.DType} [{string.Join(", ", data.Shape)}] codes are not read.");
        }

        long rows = data.Shape[0];
        long columns = data.Shape[1] * 2;
        long groups = scaleAndZero.Shape[0];
        if (scaleAndZero.Shape is not [_, _, 2] || scaleAndZero.Shape[1] != rows || groups == 0 || columns % groups != 0 || rows % 2 != 0
            || (parts.Shape is { } shape && !shape.SequenceEqual([rows, columns])))
        {
            throw parts.Misfit(scaleAndZero, $"{rows} x {columns}");
        }

        return new HfTorchAoCpuOrder.Weight((nint)data.Pointer, rows, columns, columns / groups,
            (n, g) => (HfPackedBits.Float(scaleAndZero, (g * rows + n) * 2), HfPackedBits.Float(scaleAndZero, (g * rows + n) * 2 + 1)));
    }

    private delegate float GroupValue(long row, long group);

    private delegate void RowCodes(long row, Span<byte> codes);

    /// <summary>
    /// A 4-bit weight in tinygemm's form, value = (unsigned code - 8) * scale + zero: without zeros (symmetric) an integer layout with the zero
    /// point 8, else an affine one, which keeps its codes where the scales are exactly f16 values and every bias zero - 8 * scale is finite in f16.
    /// The bias is rounded to f16 (#522): where it is no f16 value (mslk's f32 qparams of the default <c>plain</c> format rounded to BF16, HQQ's
    /// qparams) q4_1 differs from the exact formula by at most half an f16 ulp of the bias per group, while decoding to BF16 rounds every value
    /// (relative 2^-9) at 3x the memory. Measured on a 772 x 256 HQQ g64 weight: mean error 7.9e-6 (q4_1) against 4.9e-5 (BF16).
    /// </summary>
    private static HfIntegerLayout Tinygemm(Parts parts, long rows, long columns, long groupSize, GroupValue scale, GroupValue zero, RowCodes decode)
    {
        long groups = columns / groupSize;
        if (parts.BlockSize is { } block && block[^1] != groupSize)
        {
            throw new NotSupportedException($"{parts.Stem}: torchao block size [{string.Join(", ", block)}] does not fit groups of {groupSize}.");
        }

        long count = rows * groups;
        bool affine = !Enumerable.Range(0, checked((int)count)).All(i => zero(i / groups, i % groups) == 0);
        return new HfIntegerLayout
        {
            Name = parts.Stem + ".weight",
            Origin = parts.Data,
            Bits = 4,
            Rows = rows,
            Columns = columns,
            GroupSize = groupSize,
            Affine = affine,
            CodeOffset = affine ? 8 : 0,
            ColumnScales = parts.ColumnScales(columns),
            ScalesFitHalf = AllFitHalf(count, i => scale(i / groups, i % groups))
                && (!affine || AllInHalfRange(count, i => zero(i / groups, i % groups) - 8d * scale(i / groups, i % groups))),
            DecodeRow = (n, rowCodes, rowScales, rowZeros) =>
            {
                decode(n, rowCodes);
                for (int g = 0; g < groups; g++)
                {
                    rowScales[g] = scale(n, g);
                    rowZeros[g] = affine ? zero(n, g) : 8;
                }
            },
        };
    }

    private static bool AllInHalfRange(long count, Func<long, double> value)
    {
        for (long i = 0; i < count; i++)
        {
            if (!Half.IsFinite((Half)value(i)))
            {
                return false;
            }
        }

        return true;
    }

    private static bool AllFitHalf(long count, Func<long, double> value)
    {
        for (long i = 0; i < count; i++)
        {
            double v = value(i);
            if ((double)(Half)v != v)
            {
                return false;
            }
        }

        return true;
    }
}
