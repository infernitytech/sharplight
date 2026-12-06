using Sharplight.Models;

namespace Sharplight.Architectures;

/// <summary>The hyper-parameters of a Caduceus DNA language model (<c>caduceus.*</c>, documented on <see cref="CaduceusAdapter"/>).</summary>
internal sealed record CaduceusParameters
{
    /// <summary>The canonical architecture id.</summary>
    public const string Architecture = "caduceus";

    /// <summary>BiMamba blocks.</summary>
    public required int LayerCount { get; init; }

    /// <summary>The model width (d_model; an RCPS model's hidden state has twice as many channels).</summary>
    public required int HiddenSize { get; init; }

    /// <summary>The RMS norms' epsilon.</summary>
    public required float NormEps { get; init; }

    /// <summary>Whether each block also runs a Mamba over the reversed sequence (BiMamba).</summary>
    public required bool Bidirectional { get; init; }

    /// <summary>Whether the two directions are multiplied (<c>ew_multiply</c>) instead of added.</summary>
    public required bool MultiplyDirections { get; init; }

    /// <summary>Whether the model shares parameters between the strand and its reverse complement (RCPS, the Caduceus-PS checkpoints).</summary>
    public required bool ReverseComplement { get; init; }

    /// <summary>The complement of every token id (RCPS), one entry per vocabulary row.</summary>
    public required int[] ComplementMap { get; init; }

    /// <summary>The longest sequence in tokens.</summary>
    public required int ContextLength { get; init; }

    /// <summary>Reads the keys of <paramref name="source"/>.</summary>
    /// <exception cref="InvalidDataException">An RCPS model without a complement map, or a map that does not cover the vocabulary.</exception>
    public static CaduceusParameters From(ModelSource source)
    {
        long vocabulary = source.Weight("token_embedding.weight")?.Shape[0].Fixed
            ?? throw new InvalidDataException("caduceus: the model has no token_embedding.weight.");
        bool rcps = source.Arch("rcps", false);
        int[] complement = source.Arch<int[]?>("complement_map", null) ?? [];
        if (rcps && complement.Length != vocabulary)
        {
            throw new InvalidDataException($"caduceus: an RCPS model needs caduceus.complement_map with one entry per vocabulary row ({vocabulary}), not {complement.Length}.");
        }

        if (complement.Any(c => c < 0 || c >= vocabulary))
        {
            throw new InvalidDataException("caduceus: caduceus.complement_map holds an id outside the vocabulary.");
        }

        return new CaduceusParameters
        {
            LayerCount = source.Arch<int>("layer_count"),
            HiddenSize = source.Arch<int>("hidden_size"),
            NormEps = source.Arch("norm_eps", 1e-5f),
            Bidirectional = source.Arch("bidirectional", true),
            MultiplyDirections = source.Arch("bidirectional.strategy", "add") == "ew_multiply",
            ReverseComplement = rcps,
            ComplementMap = complement,
            ContextLength = source.Arch("context_length", 131072),
        };
    }
}
