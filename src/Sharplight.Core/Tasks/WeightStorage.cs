using System.Text.Json.Serialization;

namespace Sharplight.Tasks;

/// <summary>
/// How a load stores F32 matrices (rank ≥ 2 weights, e.g. of Hugging Face checkpoints saved in float32; <see cref="TaskLoadOptions.WeightStorage"/>).
/// Norms, biases and quantized or 16-bit weights are never changed, nor are prebuilt <c>.slm</c> definitions. In JSON (hosting files) the
/// names, case-insensitive: <c>stored</c>, <c>half</c>, <c>halfOnGpu</c>.
/// </summary>
[JsonConverter(typeof(JsonStringEnumConverter<WeightStorage>))]
public enum WeightStorage
{
    /// <summary>The default: keep the stored types.</summary>
    Stored,

    /// <summary>
    /// Store F32 matrices as F16: half the memory and f16 matrix units on GPUs, at a cosine similarity to the F32 result of ~0.99999 for
    /// text embedders.
    /// </summary>
    Half,

    /// <summary>
    /// <see cref="Half"/> when the first device is a GPU, otherwise <see cref="Stored"/> (what the hosting loader and <c>AddTextEmbedder</c> /
    /// <c>AddTextReranker</c> use for text embedding and reranking models).
    /// </summary>
    HalfOnGpu,
}
