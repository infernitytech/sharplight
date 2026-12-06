using System.Text.Json;
using Sharplight.Import.Safetensors;
using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// AWQ checkpoints (AutoAWQ; <c>quantization_config.quant_method = "awq"</c>, 4-bit codes, value = (code - zero) * scale):
/// <list type="bullet">
/// <item><c>gemm</c> (the default): <c>X.qweight</c> I32 [K, N / 8] and <c>X.qzeros</c> I32 [groups, N / 8], codes packed along N
/// in the interleaved order 0, 2, 4, 6, 1, 3, 5, 7 (nibble i of a word holds column 8w + order[i]); <c>X.scales</c> F16 [groups, N].</item>
/// <item><c>gemv</c>: <c>X.qweight</c> I32 [N, K / 8] packed along K in order, <c>X.qzeros</c> I32 [N, W] (group g in nibble g % 8
/// of word g / 8), <c>X.scales</c> F16 [N, 8 W] (padded past the last group).</item>
/// <item><c>exllama</c> (AutoAWQ's <c>WQLinear_Exllama</c>, transformers' <c>AwqConfig(version="exllama")</c>): the files hold the
/// <c>gemm</c> layout (the module registers GEMM-shaped buffers), read as such. Its <c>post_init</c> (<c>unpack_reorder_pack</c>) repacks
/// them for the ExLlama kernel into the GPTQ layout: <c>X.qweight</c> I32 [K / 8, N] packed along K in order, <c>X.qzeros</c> I32
/// [groups, N / 8] packed along N in order and stored minus one (the kernel adds one back); a checkpoint saved after that repack is
/// recognised by <c>qweight</c>'s second dimension being N and read in that layout.</item>
/// </list>
/// <c>gemv_fast</c> (<see cref="HfAwqGemvFastLayouts"/>) and <c>marlin</c> (<see cref="HfMarlinLayouts"/>) are read by their own classes.
/// </summary>
internal static unsafe class HfAwqLayouts
{
    /// <summary>The nibble that holds column c % 8 of a GEMM-packed word (AutoAWQ's AWQ_REVERSE_ORDER).</summary>
    private static readonly int[] s_reverseOrder = [0, 4, 1, 5, 2, 6, 3, 7];

    /// <summary>The packing version of an AWQ configuration (lower case; <c>gemm</c> when it names none).</summary>
    /// <param name="settings">The <c>quantization_config</c>.</param>
    public static string Version(JsonElement settings) => (settings.StringOrNull("version") ?? "gemm").ToLowerInvariant();

    /// <summary>The layouts of the AWQ modules among <paramref name="tensors"/>; their tensors are added to <paramref name="consumed"/>.</summary>
    /// <exception cref="NotSupportedException">The packing version or bit width is not read.</exception>
    public static List<HfIntegerLayout> Find(JsonElement settings, IReadOnlyDictionary<string, SafetensorsTensor> tensors, HashSet<string> consumed)
    {
        int bits = settings.Int("bits", settings.Int("w_bit", 4));
        string version = (settings.StringOrNull("version") ?? "gemm").ToLowerInvariant();
        if (bits != 4 || version is not ("gemm" or "gemv" or "exllama"))
        {
            throw new NotSupportedException($"AWQ {version} with {bits}-bit codes is not supported (gemm, gemv and exllama, 4-bit).");
        }

        int groupSize = settings.Int("group_size", settings.Int("q_group_size", 128));
        var layouts = new List<HfIntegerLayout>();
        foreach (var (name, qweight) in tensors)
        {
            if (!name.EndsWith(".qweight", StringComparison.Ordinal) || qweight.DType != "I32" || qweight.Shape.Length != 2)
            {
                continue;
            }

            string stem = name[..^".qweight".Length];
            if (!tensors.TryGetValue(stem + ".qzeros", out var qzeros) || !tensors.TryGetValue(stem + ".scales", out var scales))
            {
                continue;
            }

            consumed.UnionWith([name, qzeros.Name, scales.Name]);
            if (version == "exllama" && scales.Shape.Length == 2 && qweight.Shape[1] == scales.Shape[1])
            {
                layouts.Add(ExllamaLayout(stem, qweight, qzeros, scales, groupSize));
                continue;
            }

            bool gemm = version is "gemm" or "exllama";
            long rows = gemm ? qweight.Shape[1] * 8 : qweight.Shape[0];
            long columns = gemm ? qweight.Shape[0] : qweight.Shape[1] * 8;
            long group = groupSize <= 0 ? columns : groupSize;
            long groups = (columns + group - 1) / group;
            nint codes = (nint)qweight.Pointer;
            nint zeroWords = (nint)qzeros.Pointer;
            long zeroRowWords = qzeros.Shape[1];
            long scaleRow = scales.Shape[1];
            layouts.Add(new HfIntegerLayout
            {
                Name = stem + ".weight",
                Origin = qweight,
                Bits = 4,
                IntegerZero = true,
                Rows = rows,
                Columns = columns,
                GroupSize = group,
                ScalesFitHalf = HfPackedBits.FitsHalf(scales),
                DecodeRow = gemm
                    ? (n, rowCodes, rowScales, rowZeros) =>
                    {
                        int shift = 4 * s_reverseOrder[n % 8];
                        long word = n / 8;
                        for (long k = 0; k < columns; k++)
                        {
                            rowCodes[(int)k] = (byte)((*((uint*)codes + k * (rows / 8) + word) >> shift) & 0xF);
                        }

                        for (long g = 0; g < groups; g++)
                        {
                            rowScales[(int)g] = HfPackedBits.Float(scales, g * rows + n);
                            rowZeros[(int)g] = (*((uint*)zeroWords + g * zeroRowWords + word) >> shift) & 0xF;
                        }
                    }
                    : (n, rowCodes, rowScales, rowZeros) =>
                    {
                        for (long k = 0; k < columns; k++)
                        {
                            rowCodes[(int)k] = (byte)HfPackedBits.Code((byte*)codes + n * (columns / 8) * 4, 1, k * 4, 4);
                        }

                        for (long g = 0; g < groups; g++)
                        {
                            rowScales[(int)g] = HfPackedBits.Float(scales, n * scaleRow + g);
                            rowZeros[(int)g] = HfPackedBits.Code((byte*)zeroWords + n * zeroRowWords * 4, 1, g * 4, 4);
                        }
                    },
            });
        }

        return layouts;
    }

    /// <summary>
    /// A module in the layout AutoAWQ's ExLlama <c>post_init</c> repacks GEMM weights into (<c>unpack_reorder_pack</c>): codes packed
    /// along K in order ([K / 8, N]), zero points packed along N in order and stored minus one.
    /// </summary>
    private static HfIntegerLayout ExllamaLayout(string stem, SafetensorsTensor qweight, SafetensorsTensor qzeros, SafetensorsTensor scales, int groupSize)
    {
        long rows = qweight.Shape[1];
        long columns = qweight.Shape[0] * 8;
        long group = groupSize <= 0 ? columns : groupSize;
        long groups = (columns + group - 1) / group;
        if (scales.Shape[0] != groups || qzeros.Shape.Length != 2 || qzeros.Shape[0] != groups || qzeros.Shape[1] * 8 != rows)
        {
            throw new InvalidDataException($"{stem}: AWQ exllama weight [{rows}, {columns}] does not match qzeros [{string.Join(", ", qzeros.Shape)}] / scales [{string.Join(", ", scales.Shape)}].");
        }

        nint codes = (nint)qweight.Pointer;
        nint zeroWords = (nint)qzeros.Pointer;
        long zeroRowWords = qzeros.Shape[1];
        return new HfIntegerLayout
        {
            Name = stem + ".weight",
            Origin = qweight,
            Bits = 4,
            IntegerZero = true,
            Rows = rows,
            Columns = columns,
            GroupSize = group,
            ScalesFitHalf = HfPackedBits.FitsHalf(scales),
            DecodeRow = (n, rowCodes, rowScales, rowZeros) =>
            {
                for (long k = 0; k < columns; k++)
                {
                    rowCodes[(int)k] = (byte)HfPackedBits.Code((byte*)codes + n * 4, rows, k * 4, 4);
                }

                for (long g = 0; g < groups; g++)
                {
                    rowScales[(int)g] = HfPackedBits.Float(scales, g * rows + n);
                    rowZeros[(int)g] = HfPackedBits.Code((byte*)zeroWords + g * zeroRowWords * 4, 1, n * 4, 4) + 1;
                }
            },
        };
    }
}
