using System.Buffers.Binary;
using System.Text.Json;
using Sharplight.Import.Safetensors;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// MLX affine-quantized checkpoints (<c>mlx.core.quantize</c>, as mlx-lm writes them: a <c>quantization</c> object
/// <c>{"group_size", "bits"}</c> without a method, optionally with per-module overrides): <c>X.weight</c> U32 [..., K * bits / 32]
/// holds the codes of each row as a little-endian bit stream, <c>X.scales</c> and <c>X.biases</c> [..., K / group_size] the group
/// affine parameters; value = scale * code + bias. 2 to 4-bit weights (<see cref="DataType.Q4_1"/>) and 5-bit weights (<see cref="DataType.Q5_1"/>) with groups of a multiple of 32 and
/// scales and biases that are exact f16 values keep their codes (d = scale, m = bias per 32-value block), bit for bit; 2 to 4-bit weights
/// in groups of 64 (mlx-lm's default) keep their groups too (<see cref="DataType.Q4_1_G64"/>: one scale and bias per 64 codes, 4.5 bits
/// per weight as in the file instead of Q4_1's 5.0, #2278; <c>SHARPLIGHT_MLX_G64=0</c> reads them as Q4_1). 6 to 8-bit weights
/// in groups of a multiple of 64 keep their codes as bytes (<see cref="DataType.Q8_1_G64"/>: 8.5 bits per weight, the file's size at
/// 8 bits, #2279; <see cref="DataType.Q8_1B_G64"/> where the scales and biases are bf16 values that are no f16 values; <c>SHARPLIGHT_MLX_Q8=0</c> decodes them to BF16); 6-bit ones
/// with f16 scales and biases keep the file's 6.5 bits per weight (<see cref="DataType.Q6_1_G64"/>, #2409; <c>SHARPLIGHT_MLX_Q6=0</c> reads them as
/// <see cref="DataType.Q8_1_G64"/>).
/// 2 to 5-bit weights in groups of a multiple of 64 whose bf16 scales or biases are no f16 values take <see cref="DataType.Q8_1B_G64"/> as well
/// (8.5 bits per weight, #2408; rare: one weight in the published Qwen3 / Gemma 4 4-bit files checked). Other bit
/// widths and group sizes decode to BF16. The FP modes (<c>mxfp4</c>, <c>nvfp4</c>, <c>mxfp8</c>, no biases) are read by
/// <see cref="HfMlxFloatWeights"/>.
/// </summary>
internal static unsafe class HfMlxWeights
{
    /// <summary><c>SHARPLIGHT_MLX_G64=0</c>: group-64 weights of up to 4 bits as Q4_1 (the scale and bias repeated per 32 codes), for A/B runs.</summary>
    private static readonly bool s_group64 = FeatureToggles.ReadBool("SHARPLIGHT_MLX_G64") ?? true;

    /// <summary><c>SHARPLIGHT_MLX_Q8=0</c>: 6 to 8-bit weights (and 2 to 5-bit ones with bf16-only scales) decoded to BF16 (as before #2279), for A/B runs.</summary>
    private static readonly bool s_bytes64 = FeatureToggles.ReadBool("SHARPLIGHT_MLX_Q8") ?? true;

    /// <summary><c>SHARPLIGHT_MLX_Q6=0</c>: 6-bit weights as Q8_1_G64 (one byte per code, as #2279 read them) instead of Q6_1_G64, for A/B runs.</summary>
    private static readonly bool s_packed6 = FeatureToggles.ReadBool("SHARPLIGHT_MLX_Q6") ?? true;

    /// <summary>The checkpoint tensors with MLX-quantized weights converted and their scale and bias tensors removed.</summary>
    /// <param name="config">The checkpoint config (its <c>quantization</c> or method-less <c>quantization_config</c>).</param>
    /// <param name="tensors">The checkpoint tensors.</param>
    /// <exception cref="InvalidDataException">A weight's shape does not match its scales.</exception>
    public static IReadOnlyDictionary<string, SafetensorsTensor> Resolve(HfConfig config, IReadOnlyDictionary<string, SafetensorsTensor> tensors)
    {
        if (Settings(config) is not { } settings)
        {
            return tensors;
        }

        var converted = new Dictionary<string, SafetensorsTensor>(StringComparer.Ordinal);
        var consumed = new HashSet<string>(StringComparer.Ordinal);
        var floatCodes = new Dictionary<string, SafetensorsTensor>(StringComparer.Ordinal);
        foreach (var (name, tensor) in tensors)
        {
            if (tensor.DType != "U32" || !name.EndsWith(".weight", StringComparison.Ordinal))
            {
                continue;
            }

            string stem = name[..^".weight".Length];
            if (!tensors.TryGetValue(stem + ".scales", out var scales))
            {
                continue;
            }

            var module = settings.TryGetProperty(stem, out var own) && own.ValueKind == JsonValueKind.Object ? own : settings;
            string mode = module.StringOrNull("mode") ?? settings.StringOrNull("mode") ?? "affine";
            if (mode != "affine")
            {
                consumed.Add(scales.Name);
                HfMlxFloatWeights.Add(mode, stem, tensor, scales, floatCodes, converted);
                continue;
            }

            if (!tensors.TryGetValue(stem + ".biases", out var biases))
            {
                continue;
            }

            int group = module.Int("group_size", settings.Int("group_size", 64));
            converted[name] = Convert(tensor, scales, biases, group);
            consumed.Add(scales.Name);
            consumed.Add(biases.Name);
        }

        foreach (var (name, tensor) in HfFp4Weights.Resolve(floatCodes))
        {
            converted[name] = tensor;
        }

        if (converted.Count == 0)
        {
            return tensors;
        }

        var result = new Dictionary<string, SafetensorsTensor>(StringComparer.Ordinal);
        foreach (var (name, tensor) in tensors)
        {
            if (!consumed.Contains(name))
            {
                result[name] = converted.TryGetValue(name, out var weight) ? weight : tensor;
            }
        }

        return result;
    }

    /// <summary>The MLX quantization settings of a checkpoint (any <c>mode</c>), or null when it is not MLX-quantized.</summary>
    internal static JsonElement? Settings(HfConfig config)
    {
        foreach (string name in (string[])["quantization", "quantization_config"])
        {
            if (config.TryGetQuantization(name, out var settings)
                && !settings.TryGetProperty("quant_method", out _) && settings.TryGetProperty("bits", out var bits)
                && bits.ValueKind == JsonValueKind.Number)
            {
                return settings;
            }
        }

        return null;
    }

    private static SafetensorsTensor Convert(SafetensorsTensor codes, SafetensorsTensor scales, SafetensorsTensor biases, int group)
    {
        long groups = scales.Shape[^1];
        long columns = groups * group;
        long words = codes.Shape[^1];
        if (group <= 0 || words * 32 % columns != 0 || scales.Shape.Length != codes.Shape.Length)
        {
            throw new InvalidDataException($"{codes.Name}: {words} code words per row do not match {groups} groups of {group} values.");
        }

        int bits = checked((int)(words * 32 / columns));
        long[] shape = [.. codes.Shape[..^1], columns];
        long rows = shape.Aggregate(1L, (a, d) => a * d) / columns;
        nint packed = (nint)codes.Pointer;
        long rowWordBytes = words * 4;
        // Scales and biases as f16 where every one is an f16 value, else as bf16 where the file has them so (a bf16 scale below f16's
        // normal range is no f16 value: Qwen3-8B-8bit has 7 such weights). 2 to 5-bit weights have only the f16 forms; with bf16 scales
        // that are no f16 values (Qwen3-14B-4bit's embed_tokens, #2408) they take the bf16 byte form too, 8.5 bits per weight instead of 16.
        bool half = HfPackedBits.FitsHalf(scales) && HfPackedBits.FitsHalf(biases);
        bool bf16 = scales.DType == "BF16" && biases.DType == "BF16";
        if (s_bytes64 && s_packed6 && bits == 6 && group % 64 == 0 && half)
        {
            return Converted(codes, DataType.Q6_1_G64, shape, rows, (row, destination) =>
            {
                // { f16 scale; f16 bias; ql[32]; qh[16] } per 64 values: code j's low four bits in nibble j / 32 of ql[j % 32], its
                // high two in bits 2 * (j / 16) of qh[j % 16]; a group of 128 or more repeats its scale and bias.
                byte* source = (byte*)packed + row * rowWordBytes;
                for (long b = 0; b < columns / 64; b++)
                {
                    long g = row * groups + b * 64 / group;
                    var block = destination.Slice((int)(b * 52), 52);
                    BinaryPrimitives.WriteHalfLittleEndian(block, (Half)HfPackedBits.Float(scales, g));
                    BinaryPrimitives.WriteHalfLittleEndian(block[2..], (Half)HfPackedBits.Float(biases, g));
                    block[4..].Clear();
                    for (int j = 0; j < 64; j++)
                    {
                        int code = HfPackedBits.Code(source, 1, (b * 64 + j) * 6, 6);
                        block[4 + (j & 31)] |= (byte)((code & 15) << (4 * (j >> 5)));
                        block[36 + (j & 15)] |= (byte)((code >> 4) << (2 * (j >> 4)));
                    }
                }
            });
        }

        if (s_bytes64 && (bits is >= 6 and <= 8 || (bits is >= 2 and <= 5 && !half)) && group % 64 == 0 && (half || bf16))
        {
            return Converted(codes, half ? DataType.Q8_1_G64 : DataType.Q8_1B_G64, shape, rows, (row, destination) =>
            {
                // { f16 scale; f16 bias; 64 codes as bytes } per 64 values; a group of 128 or more repeats its scale and bias.
                byte* source = (byte*)packed + row * rowWordBytes;
                for (long b = 0; b < columns / 64; b++)
                {
                    long g = row * groups + b * 64 / group;
                    var block = destination.Slice((int)(b * 68), 68);
                    if (half)
                    {
                        BinaryPrimitives.WriteHalfLittleEndian(block, (Half)HfPackedBits.Float(scales, g));
                        BinaryPrimitives.WriteHalfLittleEndian(block[2..], (Half)HfPackedBits.Float(biases, g));
                    }
                    else
                    {
                        new ReadOnlySpan<byte>(scales.Pointer + g * 2, 2).CopyTo(block);
                        new ReadOnlySpan<byte>(biases.Pointer + g * 2, 2).CopyTo(block[2..]);
                    }

                    if (bits == 8)
                    {
                        // The bit stream of 8-bit codes is the codes as bytes.
                        new ReadOnlySpan<byte>(source + b * 64, 64).CopyTo(block[4..]);
                        continue;
                    }

                    for (int j = 0; j < 64; j++)
                    {
                        block[4 + j] = (byte)HfPackedBits.Code(source, 1, (b * 64 + j) * bits, bits);
                    }
                }
            });
        }

        bool block32 = bits is >= 2 and <= 5 && group % 32 == 0 && half;
        // Groups of 64 codes of up to 4 bits stay whole: two 32-code runs behind one scale and bias.
        bool block64 = block32 && bits <= 4 && group == 64 && s_group64;
        var type = !block32 ? DataType.BF16 : bits == 5 ? DataType.Q5_1 : block64 ? DataType.Q4_1_G64 : DataType.Q4_1;
        Action<long, Span<byte>> convertRow = block32
            ? (row, destination) =>
            {
                byte* source = (byte*)packed + row * rowWordBytes;
                int at = 0;
                for (long b = 0; b < columns / 32; b++)
                {
                    long g = row * groups + b * 32 / group;
                    if (!block64 || b % 2 == 0)
                    {
                        BinaryPrimitives.WriteHalfLittleEndian(destination[at..], (Half)HfPackedBits.Float(scales, g));
                        BinaryPrimitives.WriteHalfLittleEndian(destination[(at + 2)..], (Half)HfPackedBits.Float(biases, g));
                        at += 4;
                    }

                    // The 32 codes of the run, as Q4_1 / Q5_1 lay them out: value j in the low nibble and j + 16 in the high one of
                    // byte j; Q5_1 keeps the fifth bit of value i in bit i of a 32-bit mask in front of the nibbles.
                    uint high = 0;
                    int qsAt = at + (bits == 5 ? 4 : 0);
                    for (int j = 0; j < 16; j++)
                    {
                        int lo = HfPackedBits.Code(source, 1, (b * 32 + j) * bits, bits);
                        int hi = HfPackedBits.Code(source, 1, (b * 32 + j + 16) * bits, bits);
                        destination[qsAt + j] = (byte)((lo & 0xF) | ((hi & 0xF) << 4));
                        high |= (uint)(lo >> 4 & 1) << j | (uint)(hi >> 4 & 1) << (j + 16);
                    }

                    if (bits == 5)
                    {
                        BinaryPrimitives.WriteUInt32LittleEndian(destination[at..], high);
                    }

                    at = qsAt + 16;
                }
            }
            : (row, destination) =>
            {
                byte* source = (byte*)packed + row * rowWordBytes;
                for (long k = 0; k < columns; k++)
                {
                    long g = row * groups + k / group;
                    float value = HfPackedBits.Float(scales, g) * HfPackedBits.Code(source, 1, k * bits, bits) + HfPackedBits.Float(biases, g);
                    BinaryPrimitives.WriteUInt16LittleEndian(destination[(int)(k * 2)..], BFloat16.FromFloat(value));
                }
            };

        return Converted(codes, type, shape, rows, convertRow);
    }

    private static SafetensorsTensor Converted(SafetensorsTensor codes, DataType type, long[] shape, long rows, Action<long, Span<byte>> convertRow)
    {
        var weight = new WeightInfo
        {
            Name = codes.Name,
            Type = type,
            Shape = new Shape(shape.Select(d => (Dim)d)),
            Source = new HfRowConvertedSource(rows, type.ByteSize(shape[^1]), convertRow),
        };
        return new SafetensorsTensor
        {
            Name = codes.Name,
            DType = codes.DType,
            Type = type,
            Shape = shape,
            Offset = codes.Offset,
            ByteLength = weight.ByteSize,
            File = codes.File,
            Converted = weight,
        };
    }
}
