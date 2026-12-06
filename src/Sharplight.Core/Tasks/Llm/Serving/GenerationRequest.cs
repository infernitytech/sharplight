namespace Sharplight.Llm.Serving;

/// <summary>A token-level generation request.</summary>
public sealed record GenerationRequest : GenerationRequestBase
{
    /// <summary>The prompt, already tokenized (not empty, ids inside the vocabulary).</summary>
    public required ReadOnlyMemory<int> PromptTokens { get; init; }
    /// <summary>Maximum generated tokens; 0 or less means as many as the context window allows. Always capped by the room left in the context.</summary>
    public int MaxTokens { get; init; } = 256;
    /// <summary>
    /// The reasoning effort of a model that steers its layers by effort (<see cref="IBatchDecoder.ReasoningEfforts"/>, Raon-1: <c>low</c>,
    /// <c>medium</c>, <c>high</c>, ...; <c>none</c> = thinking off, which the prompt should turn off too); null = the model's default. Every
    /// row of the sequence carries the effort's factor, and cached KV is only shared between requests with the same factor. Ignored by models
    /// that don't steer; an effort the model doesn't know is rejected (<c>invalid_request</c>).
    /// </summary>
    public string? ReasoningEffort { get; init; }
    /// <summary>
    /// Non-text content in the prompt (image or audio placeholders): its hashes are part of the prefix-cache key of the blocks it
    /// overlaps, so prompts with the same placeholder tokens but different content never share them.
    /// </summary>
    public IReadOnlyList<PromptContentKey> PromptContent { get; internal init; } = [];
    /// <summary>
    /// Image or audio content whose embedding rows fill prompt positions in place of their placeholder tokens (non-overlapping). The engine
    /// encodes each content once, right before the prompt chunk that needs it (cached by hash, so a repeated image is not encoded again), and
    /// its hash is part of the prefix-cache key like <see cref="PromptContent"/>. Needs a decoder created with media input
    /// (<see cref="IBatchDecoder.EmbeddingWidth"/> &gt; 0). Build image prompts with <see cref="ImagePrompts"/>.
    /// </summary>
    public IReadOnlyList<PromptMedia> PromptMedia { get; internal init; } = [];
    /// <summary>
    /// Rope position ids of the prompt rows, [prompt length, <see cref="IBatchDecoder.PositionAxes"/>] row-major, for models whose image
    /// spans advance the position by less than their rows (M-RoPE); empty: each row's position is its index.
    /// </summary>
    public ReadOnlyMemory<int> PromptPositions { get; internal init; }
    /// <summary>
    /// Rope position of the first generated token (the row after the prompt) when <see cref="PromptPositions"/> is given (not empty); null: the prompt
    /// length. Every later row continues from it.
    /// </summary>
    public int? NextPosition { get; internal init; }
    /// <summary>
    /// Per prompt row, whether it goes through the language model's media weight set (CogVLM's visual experts); empty: the
    /// <see cref="PromptMedia"/> rows do and no other row.
    /// </summary>
    public ReadOnlyMemory<bool> PromptMediaWeights { get; internal init; }
    /// <summary>
    /// Per prompt row, how many of the following prompt rows it also attends to (<see cref="Models.InputRole.AttentionLookahead"/>), for prompts
    /// whose bidirectional blocks include text rows (PaliGemma's image + prompt prefix, <see cref="Vision.MultimodalPrompt.Lookahead"/>); empty: the
    /// rows of each <see cref="PromptMedia"/> see each other where the decoder has bidirectional media rows. Every row of a block depends on the
    /// whole block, so the block's tokens and media are part of the prefix-cache key of its KV blocks, and prompt chunks end before a block that
    /// would not fit (a block longer than a chunk is split, its parts seeing within themselves). Ignored by decoders without bidirectional media rows.
    /// </summary>
    public ReadOnlyMemory<int> PromptLookahead { get; internal init; }
    /// <summary>
    /// Compute the whole prompt instead of reusing cached KV (the request still leaves its blocks for later ones). Set it for requests
    /// that need every prompt position computed, e.g. prompt log-probabilities.
    /// </summary>
    public bool BypassPrefixCache { get; internal init; }
    /// <summary>
    /// Restricts the output to a grammar / regular expression / JSON schema (structured outputs). The engine masks the logits
    /// with the tokens the constraint allows before sampling; end-of-generation tokens are allowed only when the output is complete.
    /// </summary>
    public Structured.IOutputConstraint? Constraint { get; init; }
    /// <summary>
    /// With <see cref="GenerationRequestBase.SkipSpecialTokens"/>: control tokens that are rendered anyway (the markers an output parser reads, see
    /// <see cref="Tokenizers.SpecialTokenSets"/>). Null renders none.
    /// </summary>
    public IReadOnlySet<int>? KeepSpecialTokens { get; init; }
    /// <summary>
    /// Receives the final hidden states of the generated tokens as they are fed, and the end of the request (#1058: MiniCPM-o's own voice reads them). Needs a
    /// decoder that exposes hidden states (<see cref="IBatchDecoder.HiddenSize"/> &gt; 0); steps of such requests download their rows.
    /// </summary>
    public IHiddenStateSink? HiddenStates { get; internal init; }
}
