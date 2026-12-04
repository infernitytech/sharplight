using System.Buffers;
using System.Buffers.Binary;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Import.HuggingFace;

/// <summary>
/// The output head of a quantized checkpoint as <see cref="DataType.Q8_0"/> (<see cref="HuggingFaceImportOptions.QuantizeOutputHead"/>, #1314):
/// quantized checkpoints (W4A16, FP8, NVFP4, GPTQ, ...) usually keep <c>lm_head</c> (or the tied embedding) in 16 bits, which then takes a
/// large share of every decode step (Gemma 4 E4B W4A16: a 1.34 GB bf16 head, 8.9 of 28 ms per token on an Apple M6). As llama.cpp's
/// converted GGUFs do, the head is stored as Q8_0 blocks (llama.cpp's reference quantizer, <c>quantize_row_q8_0_ref</c>), converted row by row
/// while read. A tied embedding becomes Q8_0 for its lookups too.
/// </summary>
internal static class HfQuantizedHead
{
    private const string Head = "lm_head.weight";
    private const string TiedEmbedding = "token_embedding.weight";

    /// <summary>
    /// <paramref name="weights"/> with the head re-encoded where it applies: enabled, the head (<c>lm_head.weight</c>, else the tied
    /// <c>token_embedding.weight</c>) an F32 / F16 / BF16 matrix with rows of whole 32-value blocks in natural column order, and some other
    /// matrix weight block-quantized.
    /// </summary>
    public static IReadOnlyDictionary<string, WeightInfo> Apply(IReadOnlyDictionary<string, WeightInfo> weights, HuggingFaceImportOptions options)
    {
        if (!(ProcessOverrides.QuantizedOutputHead ?? options.QuantizeOutputHead))
        {
            return weights;
        }

        string name = weights.ContainsKey(Head) ? Head : TiedEmbedding;
        if (!weights.TryGetValue(name, out var head) || !Applies(head)
            || !weights.Any(pair => pair.Key != name && pair.Value.Type.IsQuantized && pair.Value.Shape.Rank >= 2))
        {
            return weights;
        }

        var result = weights.ToDictionary(StringComparer.Ordinal);
        result[name] = Encode(head);
        return result;
    }

    private static bool Applies(WeightInfo w)
        => (w.Type == DataType.BF16 || w.Type == DataType.F16 || w.Type == DataType.F32) && w.Shape.Rank == 2 && !w.Shape[1].IsSymbolic
           && !w.Shape[0].IsSymbolic && w.Shape[1].Fixed % 32 == 0 && w.InputOrder is null && w.Codebook is null;

    private static WeightInfo Encode(WeightInfo head)
    {
        long rows = head.Shape[0].Fixed;
        int columns = checked((int)head.Shape[1].Fixed);
        var from = head.Type;
        int sourceRowBytes = checked((int)from.ByteSize(columns));
        var source = head.Source;
        void Convert(long row, Span<byte> destination)
        {
            byte[] bytes = ArrayPool<byte>.Shared.Rent(sourceRowBytes);
            float[] values = ArrayPool<float>.Shared.Rent(columns);
            try
            {
                source.Read(row * sourceRowBytes, bytes.AsSpan(0, sourceRowBytes));
                Decode(from, bytes.AsSpan(0, sourceRowBytes), values.AsSpan(0, columns));
                QuantizeQ8_0(values.AsSpan(0, columns), destination);
            }
            finally
            {
                ArrayPool<byte>.Shared.Return(bytes);
                ArrayPool<float>.Shared.Return(values);
            }
        }

        return new WeightInfo
        {
            Name = head.Name, Type = DataType.Q8_0, Shape = head.Shape, Source = new HfRowConvertedSource(rows, DataType.Q8_0.ByteSize(columns), Convert),
            Activations = head.Activations,
        };
    }

    private static void Decode(DataType type, ReadOnlySpan<byte> bytes, Span<float> values)
    {
        for (int i = 0; i < values.Length; i++)
        {
            values[i] = type == DataType.F32
                ? BinaryPrimitives.ReadSingleLittleEndian(bytes[(4 * i)..])
                : type == DataType.F16
                    ? (float)BinaryPrimitives.ReadHalfLittleEndian(bytes[(2 * i)..])
                    : BitConverter.Int32BitsToSingle(BinaryPrimitives.ReadUInt16LittleEndian(bytes[(2 * i)..]) << 16);
        }
    }

    /// <summary>llama.cpp's <c>quantize_row_q8_0_ref</c>: d = amax / 127 per 32 values (stored as f16), q = round(x / d) away from zero.</summary>
    internal static void QuantizeQ8_0(ReadOnlySpan<float> values, Span<byte> destination)
    {
        for (int b = 0; b < values.Length / 32; b++)
        {
            var x = values.Slice(32 * b, 32);
            var block = destination.Slice(34 * b, 34);
            float amax = 0f;
            foreach (float v in x)
            {
                amax = MathF.Max(amax, MathF.Abs(v));
            }

            float d = amax / 127f;
            float id = d != 0f ? 1f / d : 0f;
            BinaryPrimitives.WriteHalfLittleEndian(block, (Half)d);
            for (int i = 0; i < 32; i++)
            {
                block[2 + i] = (byte)(sbyte)MathF.Round(x[i] * id, MidpointRounding.AwayFromZero);
            }
        }
    }
}
