using Sharplight.Graph;

namespace Sharplight.Architectures;

/// <summary>
/// The mix of token rows with media rows (<see cref="Models.InputRole.Embeddings"/> where <see cref="Models.InputRole.EmbeddingMask"/> is 1)
/// as selects instead of <c>tok·(1 − mask) + emb·mask</c>: rows with mask 0 never read the embeddings input, so a step may upload only the
/// embedding rows up to its last media row and leave the rest of the device buffer stale, also non-finite (#1336; the decoder checks the form
/// with <see cref="Llm.Serving.MaskedEmbeddingRows.AreGated"/>). With a 0 / 1 mask both forms give the same values.
/// </summary>
internal static class MediaRows
{
    /// <summary>mask ? <paramref name="media"/> : <paramref name="tokens"/>: media rows replace their token rows.</summary>
    public static Value Replace(GraphBuilder b, Value tokens, Value media, Value mask, string? name = null)
        => b.Emit1("Where", [mask, media, tokens], null, name);

    /// <summary>mask ? <paramref name="tokens"/> + <paramref name="media"/> : <paramref name="tokens"/>: media rows are added to their token rows.</summary>
    public static Value Add(GraphBuilder b, Value tokens, Value media, Value mask, string? name = null)
        => b.Emit1("Where", [mask, b.Add(tokens, media), tokens], null, name);

    /// <summary>mask ? <paramref name="rows"/> : 0, broadcast over the rows' width (the zeros come from the mask, which every step uploads).</summary>
    public static Value Gate(GraphBuilder b, Value rows, Value mask, string? name = null)
        => b.Emit1("Where", [mask, rows, b.Scale(mask, 0f)], null, name);
}
