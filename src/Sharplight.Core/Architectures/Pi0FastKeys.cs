namespace Sharplight.Architectures;

/// <summary>
/// The hyper-parameter keys below <c>pi0_fast.</c> (<see cref="Pi0FastAdapter"/>). The cameras, state / action widths, statistics, prompt limit and
/// SigLIP settings use <see cref="Pi0Keys"/>' names; the language model's are the canonical decoder's (<c>decoder.*</c>).
/// </summary>
internal static class Pi0FastKeys
{
    /// <summary>The number of actions one prediction returns (LeRobot's <c>n_action_steps</c>, the horizon <c>detokenize_actions</c> decodes).</summary>
    public const string Horizon = "horizon";

    /// <summary>The most tokens one prediction generates (<c>max_decoding_steps</c>).</summary>
    public const string MaxDecodingSteps = "max_decoding_steps";

    /// <summary>The FAST tokenizer's BPE tokens by id (JSON array of strings in the byte-level alphabet).</summary>
    public const string FastVocabulary = "fast.vocabulary";

    /// <summary>The FAST tokenizer's coefficient scale.</summary>
    public const string FastScale = "fast.scale";

    /// <summary>The FAST tokenizer's smallest quantized coefficient.</summary>
    public const string FastMinToken = "fast.min_token";

    /// <summary>The top text-vocabulary ids skipped below the action tokens (<c>fast_skip_tokens</c>): action token a is text token <c>text vocab − 1 − skip − a</c>.</summary>
    public const string FastSkipTokens = "fast.skip_tokens";

    /// <summary>The text tokenizer's base vocabulary size (<c>tokenizer.vocab_size</c>, without added tokens).</summary>
    public const string TextVocabSize = "text_vocab_size";
}
