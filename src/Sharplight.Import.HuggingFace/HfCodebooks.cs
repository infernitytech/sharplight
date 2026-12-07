using Sharplight.Models;

namespace Sharplight.Import.HuggingFace;

/// <summary>Vector-quantizer codebooks of the Mimi-family codecs (Mimi, Moshi, Qwen3-TTS tokenizer).</summary>
internal static class HfCodebooks
{
    /// <summary>A codebook from its EMA statistics: embedding_sum / max(cluster_usage, 1e-5) (the package's EuclideanCodebook), as f32 bytes.</summary>
    public static byte[] FromEma(WeightInfo sum, WeightInfo usage)
    {
        var values = WeightValues.ReadFloats(sum);
        var counts = WeightValues.ReadFloats(usage);
        long width = sum.Shape[1].Fixed;
        for (int row = 0; row < counts.Length; row++)
        {
            float divisor = MathF.Max(counts[row], 1e-5f);
            for (long i = 0; i < width; i++)
            {
                values[(row * width) + i] /= divisor;
            }
        }

        return WeightValues.ToBytes(values);
    }
}
