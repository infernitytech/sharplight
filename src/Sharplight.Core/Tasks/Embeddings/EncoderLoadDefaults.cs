using Sharplight.Models;
using Sharplight.Tasks;

namespace Sharplight.Embeddings;

/// <summary>
/// The load settings of the packed-sequence encoder kinds (text embedding, reranking, multi-vector and sparse embedding, text, zero-shot and
/// token classification, entity extraction, span scoring, biological sequence models): batches of up to <see cref="MaxBatchTokens"/> tokens, which also bounds the
/// longest input, and F32 matrices stored as F16 on GPUs (<see cref="TaskLoadOptions.WeightStorage"/> = <see cref="WeightStorage.HalfOnGpu"/>). Applied by the
/// task-client registrations and <see cref="TaskLoadOptions.ForKind"/> (the hosting loader, Studio), and by package precompilation.
/// </summary>
internal static class EncoderLoadDefaults
{
    /// <summary>Most tokens of all sequences of a batch together (and so the longest input).</summary>
    public const int MaxBatchTokens = 8192;

    /// <summary>Whether models of <paramref name="kind"/> load with these defaults.</summary>
    /// <param name="kind">The task kind (<see cref="ModelKinds"/>).</param>
    public static bool Applies(string? kind) => kind is ModelKinds.TextEmbedding or ModelKinds.TextReranking or ModelKinds.MultiVectorEmbedding
        or ModelKinds.SparseEmbedding or ModelKinds.TextClassification or ModelKinds.ZeroShotClassification or ModelKinds.TokenClassification
        or ModelKinds.EntityExtraction or ModelKinds.SpanScoring or ModelKinds.BioSequence or ModelKinds.ProteinStructure;

    /// <summary>Sets <paramref name="options"/> to the defaults (before caller settings are applied).</summary>
    /// <param name="options">The options to set.</param>
    public static void Apply(TaskLoadOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        options.MaxBatchTokens = MaxBatchTokens;
        options.WeightStorage = WeightStorage.HalfOnGpu;
    }

    /// <summary>The longest input of a packed-sequence model: the model's limit (or <paramref name="requested"/> when positive), at most <paramref name="maxBatchTokens"/>.</summary>
    /// <param name="def">The model.</param>
    /// <param name="requested">A shorter limit, or 0.</param>
    /// <param name="maxBatchTokens">Tokens per batch.</param>
    public static int ResolveMaxLength(ModelDefinition def, int requested, int maxBatchTokens)
    {
        int model = def.Property(WellKnown.ContextLength, 512);
        if (def.SourceMetadata.TryGetValue(CanonicalKeys.TokenizerMaxLength, out var ml))
        {
            model = Math.Min(model, Convert.ToInt32(ml, System.Globalization.CultureInfo.InvariantCulture));
        }

        int limit = requested > 0 ? requested : model;
        return Math.Min(limit, maxBatchTokens);
    }
}
