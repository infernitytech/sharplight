namespace Sharplight.Llm.Serving.Speculative;

/// <summary>
/// Proposes draft tokens for speculative decoding. Each engine step, the engine asks for drafts of the decoding sequences
/// (<see cref="Propose"/>), feeds every sequence's pending token plus its drafts to the target model in one forward pass with a
/// logits row per position, keeps the longest prefix of drafts that the target's own sampling reproduces, and rolls the target
/// context back over the rest. Output is therefore distributed exactly as without speculation.
/// <para>
/// Implementations: <see cref="NgramSpeculator"/> (prompt lookup, no extra model), <see cref="MtpSpeculator"/> (the target
/// model's own multi-token-prediction head, fed the target's hidden states through <see cref="Observe"/>) and <see cref="BlockDraftSpeculator"/>
/// (a block drafter that proposes every draft of a step in one pass). A small draft model of
/// the same family fits the same contract.
/// </para>
/// <para>
/// Drafts are point proposals: the engine verifies them by sampling each position from the target's own distribution and
/// keeping drafts while they equal the sample, which is speculative rejection sampling for a deterministic draft (accept with
/// probability p(draft), otherwise sample from p restricted to the other tokens), so output is distributed as without
/// speculation for every sampling setting.
/// </para>
/// Called only from the engine's scheduler thread.
/// </summary>
internal interface ISpeculator : IDisposable
{
    /// <summary>Most draft tokens proposed per sequence and step.</summary>
    public int MaxDraftTokens { get; }

    /// <summary>
    /// Fills <see cref="SpeculationRequest.Draft"/> of each request with up to <see cref="SpeculationRequest.MaxTokens"/> tokens
    /// that likely follow <see cref="SpeculationRequest.Context"/> and sets <see cref="SpeculationRequest.Count"/>.
    /// </summary>
    public void Propose(IReadOnlyList<SpeculationRequest> requests);

    /// <summary>The sequence in <paramref name="slot"/> ended; drop any per-slot state.</summary>
    public void Release(int slot);

    /// <summary>
    /// Whether the speculator wants the target's hidden states (<see cref="Observe"/>); the engine then has the decoder capture
    /// them (<see cref="IBatchDecoder.CaptureHiddenStates"/>), and speculation needs a decoder that exposes them.
    /// </summary>
    public bool UsesHiddenStates => false;

    /// <summary>
    /// After a step, the rows the target kept for the sequence in <paramref name="slot"/>: positions <paramref name="position"/>
    /// onwards, their hidden states (<paramref name="hidden"/>, rows of <see cref="IBatchDecoder.HiddenSize"/>) and the token that
    /// follows each position (<paramref name="successors"/>; the last one is the token the next step feeds). Called only when
    /// <see cref="UsesHiddenStates"/>, and not for every step: positions may jump (rows the speculator never saw).
    /// </summary>
    public void Observe(int slot, int position, ReadOnlySpan<int> successors, ReadOnlySpan<float> hidden)
    {
    }

    /// <summary>
    /// <see cref="Observe"/> with the hidden states left in <paramref name="decoder"/>'s output: those of input <paramref name="input"/> of its
    /// last step, one row per successor. A speculator that can take them on the device (#950) does so and returns true; false (default): the
    /// engine reads them back and calls <see cref="Observe"/>.
    /// </summary>
    public bool TryObserveOnDevice(int slot, int position, ReadOnlySpan<int> successors, IBatchDecoder decoder, int input) => false;

    /// <summary>
    /// The sequence now in <paramref name="slot"/> has image or audio rows, M-RoPE positions or media weights (<paramref name="layout"/>), or
    /// plain token rows (null). A draft model that runs the target's rows itself applies the layout to its inputs
    /// (<see cref="PromptLayout.Apply"/>), so its rows see the same embeddings and positions; others ignore it (their drafts only get worse).
    /// Called when a sequence gets a slot, before any <see cref="Observe"/> of it.
    /// </summary>
    public void SetLayout(int slot, PromptLayout? layout)
    {
    }

    /// <summary>Device memory the speculator holds (a draft model's own weights, KV cache and buffers); 0 for speculators without one.</summary>
    public long DeviceMemoryBytes => 0;
}
