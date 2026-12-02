namespace Sharplight.Audio;

/// <summary>
/// The graph contract of the <see cref="Models.ModelKinds.MusicGeneration"/> kind (MusicGen): a text encoder component (<see cref="Models.ModelComponentRoles.TextEncoder"/>,
/// graph <see cref="TextGraph"/>: tokens in, the conditioning rows out), a tokenizer, a decoder component (<see cref="Models.ModelComponentRoles.Decoder"/>) with the
/// cached one-step graphs <see cref="StepGraph"/> (conditioned) and <see cref="UnconditionalStepGraph"/> (the unconditional branch of classifier-free guidance), and a
/// codec decoder component (<see cref="Models.ModelComponentRoles.Vocoder"/>) with <see cref="AudioCodecGraphs.DecodeGraph"/>. A step takes one code per codebook
/// (<see cref="CodeInput"/><c>(q)</c> i32 <c>[1]</c>) and returns <see cref="LogitsOutput"/> f32 <c>[codebooks, vocabulary]</c>.
/// </summary>
/// <remarks>
/// Melody models (decoder config <see cref="ConditioningKey"/> = <see cref="PrependedConditioning"/>, MusicGen melody) have no cross-attention: their conditioning
/// rows are prepended to the decoder's sequence. Their text encoder component also has <see cref="ChromaGraph"/> (one-hot chroma rows in, conditioning rows out), and
/// their step graphs take <c>T</c> rows of <see cref="PrefixInput"/> f32 <c>[T, width]</c> (added to the code embeddings), <see cref="CodeScaleInput"/> f32
/// <c>[T, 1]</c> (multiplies the code embeddings) and <see cref="LastRowInput"/> i32 <c>[1]</c> (the row whose logits are returned): a pass with the conditioning
/// rows as prefix and code scale 0 fills the KV cache (positions from 0), then every step is one row with prefix 0 and code scale 1. The unconditional step graph
/// gets the null conditioning (chroma bin 0 everywhere, zero text rows of the prompt's length).
/// </remarks>
internal static class MusicGenerationGraphs
{
    /// <summary>Text graph: <see cref="TokensInput"/> i32 <c>[T]</c> in, <see cref="ConditionOutput"/> f32 <c>[T, width]</c> out.</summary>
    public const string TextGraph = "text_encode";

    /// <summary>The conditioned step graph (cross-attention over <see cref="ConditionInput"/>).</summary>
    public const string StepGraph = "decode";

    /// <summary>The unconditioned step graph.</summary>
    public const string UnconditionalStepGraph = "decode_unconditional";

    /// <summary>The token input of the text graph.</summary>
    public const string TokensInput = "tokens";

    /// <summary>The conditioning output of the text graph.</summary>
    public const string ConditionOutput = "condition";

    /// <summary>The conditioning input of the conditioned step graph, f32 <c>[E, width]</c> over the encoder symbol.</summary>
    public const string ConditionInput = "condition";

    /// <summary>The logits output of the step graphs.</summary>
    public const string LogitsOutput = "logits";

    /// <summary>The chroma graph of melody models: <see cref="ChromaInput"/> f32 <c>[F, bins]</c> in, <see cref="ConditionOutput"/> f32 <c>[F, width]</c> out.</summary>
    public const string ChromaGraph = "chroma_encode";

    /// <summary>The one-hot chroma input of <see cref="ChromaGraph"/>.</summary>
    public const string ChromaInput = "chroma";

    /// <summary>The prefix rows input of the melody step graphs.</summary>
    public const string PrefixInput = "prefix";

    /// <summary>The code scale input of the melody step graphs.</summary>
    public const string CodeScaleInput = "code_scale";

    /// <summary>The row index input of the melody step graphs (the row whose logits are returned).</summary>
    public const string LastRowInput = "last_row";

    /// <summary>The decoder's configuration key of the conditioning form: absent (cross-attention) or <see cref="PrependedConditioning"/>.</summary>
    public const string ConditioningKey = "conditioning";

    /// <summary>The <see cref="ConditioningKey"/> value of the melody models.</summary>
    public const string PrependedConditioning = "prepended";

    /// <summary>The text encoder's configuration key of the chroma bins (melody models).</summary>
    public const string ChromaBinsKey = "chromaBins";

    /// <summary>The text encoder's configuration key of the chroma's conditioning rows (the chroma is repeated or cut to them).</summary>
    public const string ChromaRowsKey = "chromaRows";

    /// <summary>The text encoder's configuration key of the sample rate of the chroma extractor.</summary>
    public const string ChromaSampleRateKey = "chromaSampleRate";

    /// <summary>The text encoder's configuration key of the FFT size of the chroma extractor.</summary>
    public const string ChromaFftSizeKey = "chromaFftSize";

    /// <summary>The text encoder's configuration key of the hop of the chroma extractor.</summary>
    public const string ChromaHopKey = "chromaHop";

    /// <summary>The text encoder's configuration key of the most melody samples the chroma extractor reads.</summary>
    public const string ChromaMaxSamplesKey = "chromaMaxSamples";

    /// <summary>The name of the step graphs' code input of codebook <paramref name="q"/>.</summary>
    /// <param name="q">The codebook.</param>
    public static string CodeInput(int q) => $"code_{q}";

    /// <summary>The decoder's configuration key of the number of codebooks.</summary>
    public const string CodebooksKey = "codebooks";

    /// <summary>The decoder's configuration key of the number of codes of a codebook (the start and padding code is that value).</summary>
    public const string VocabularyKey = "vocabulary";

    /// <summary>The decoder's configuration key of the most steps.</summary>
    public const string MaxStepsKey = "maxSteps";

    /// <summary>The decoder's configuration key of the default guidance scale.</summary>
    public const string GuidanceKey = "guidance";

    /// <summary>The decoder's configuration key of the sample rate of the generated audio.</summary>
    public const string SampleRateKey = "sampleRate";

    /// <summary>The decoder's configuration key of the code frames per second.</summary>
    public const string FrameRateKey = "frameRate";

    /// <summary>
    /// The decoder's configuration key of the audio channels (default 1). With 2 the codebooks alternate left and right (<c>L0, R0, L1, R1, ...</c>), each pair shares
    /// one delay of the delay pattern, and the codec decodes the even codebooks into the left and the odd ones into the right channel.
    /// </summary>
    public const string ChannelsKey = "channels";

    /// <summary>The text encoder's configuration key of the most tokens.</summary>
    public const string MaxTokensKey = "maxTokens";

    /// <summary>The text encoder's configuration key of the width of the conditioning rows.</summary>
    public const string ConditionWidthKey = "conditionWidth";
}
