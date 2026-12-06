namespace Sharplight.Llm.Serving;

/// <summary>
/// The plan of a model's speculative draft head (<see cref="LlmModel.PlanDraftHead"/>): its multi-sequence decoder and the draft properties
/// the model declares. A multi-token-prediction head (<see cref="BlockSize"/> 0) proposes one draft token per pass; a block drafter (DFlash,
/// DSpark) proposes a block of drafts in one pass.
/// </summary>
public sealed record DraftHeadPlan
{
    /// <summary>The draft head's decoder.</summary>
    public required MultiSequenceDecoderSpec Decoder { get; init; }

    /// <summary>Drafts proposed per sequence and step.</summary>
    public required int DraftTokens { get; init; }

    /// <summary>The head's vocabulary in target token ids (<see cref="Models.WellKnown.DraftTokenMap"/>), or null when it is the target's.</summary>
    public int[]? TokenMap { get; init; }

    /// <summary>The head's first draft is anchored on the target's last token (<see cref="Models.WellKnown.DraftAnchored"/>).</summary>
    public bool Anchored { get; init; }

    /// <summary>Rows of a block drafter's block (<see cref="Models.WellKnown.DraftBlockSize"/>); 0 for a multi-token-prediction head.</summary>
    public int BlockSize { get; init; }

    /// <summary>A block drafter's mask token (<see cref="Models.WellKnown.DraftMaskToken"/>).</summary>
    public int MaskToken { get; init; }

    /// <summary>A block drafter's convolution taps (<see cref="Models.WellKnown.DraftConvTaps"/>).</summary>
    public int ConvTaps { get; init; }

    /// <summary>A block drafter's lattice candidates (<see cref="Models.WellKnown.DraftLatticeCandidates"/>).</summary>
    public int LatticeCandidates { get; init; }

    /// <summary>A block drafter with a Markov head (<see cref="Models.WellKnown.DraftMarkovHead"/>).</summary>
    public bool MarkovHead { get; init; }

    /// <summary>A block drafter that samples from the anchor row (<see cref="Models.WellKnown.DraftSampleFromAnchor"/>).</summary>
    public bool SampleFromAnchor { get; init; }

    /// <summary>A block drafter with a confidence head (<see cref="Models.WellKnown.DraftConfidence"/>).</summary>
    public bool Confidence { get; init; }
}
