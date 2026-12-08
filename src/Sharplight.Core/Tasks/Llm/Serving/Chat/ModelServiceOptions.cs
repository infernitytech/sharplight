using Sharplight.Video;

namespace Sharplight.Llm.Serving.Chat;

/// <summary>Settings of a <see cref="ModelService"/>: reported model name, defaults and chat-template / tool-format overrides.</summary>
public sealed class ModelServiceOptions
{
    /// <summary>Name reported by the APIs.</summary>
    public string ModelName { get; set; } = "sharplight";
    /// <summary>Completion length when a request gives none (0 = until the context is full).</summary>
    public int DefaultMaxTokens { get; set; } = 1024;
    /// <summary>Tool-call formats to parse; null = detected from the chat template.</summary>
    public IReadOnlyList<IToolCallFormat>? ToolFormats { get; set; }
    /// <summary>Overrides the model's own chat template (Jinja source).</summary>
    public string? ChatTemplate { get; set; }
    /// <summary>
    /// Replaces the model's recommended sampling (<see cref="ModelService.RecommendedSampling"/>): what servers use for the sampling fields a request
    /// leaves out. Null = the model's own (<see cref="LlmModel.RecommendedSampling"/>).
    /// </summary>
    public SamplingDefaults? RecommendedSampling { get; set; }
    /// <summary>
    /// Decodes the encoded image files of image parts (<see cref="ImageData.Bytes"/>, e.g. PNG or JPEG) for a model served with image input;
    /// null: PNG only (<see cref="Sharplight.Images.PngCodec"/>; other formats fail with an error naming <c>services.AddImageCodecs()</c>). Hosts with a
    /// general image decoder set it: <c>Sharplight.Hosting</c> sets it to the registered <see cref="Runtime.IImageDecoder"/>, if any.
    /// </summary>
    public Func<ImageData, Vision.RgbImage>? ImageDecoder { get; set; }
    /// <summary>
    /// The model's own voice (#1058), or null when it has none: MiniCPM-o 4.5 with its TTS and token2wav models beside the text GGUF (hosting finds and sets it).
    /// Requests use it through <see cref="ChatRequest.Speech"/>. The service does not own it.
    /// </summary>
    public IChatSpeechOutput? SpeechOutput { get; set; }
    /// <summary>
    /// Spoken answers (<see cref="ChatRequest.Speech"/>) whose voice speaks while the text is generated: the longest the language model yields the device to
    /// the voice's first audio (#1424; on one GPU the decode steps otherwise slow the voice's first chunk). Zero never holds. Null (default): 1 s. An answer's
    /// own <see cref="ChatSpokenAnswer.FirstAudioHold"/> wins; the feature toggle <c>SHARPLIGHT_SPOKEN_FIRST_AUDIO_HOLD_MS</c> overrides both for the process.
    /// </summary>
    public TimeSpan? SpokenFirstAudioHold { get; set; }
    /// <summary>
    /// Most tokens an image part of <see cref="ImageDetail.Auto"/> detail becomes (#2115; larger images are scaled down), capped by the vision encoder's
    /// compiled bound (<see cref="LlmLoadOptions.ImageTokens"/>). Null (default): the compiled bound. Hosts that compile a large bound for document pages
    /// (requests with <see cref="ImageDetail.High"/>) set it to keep ordinary chat images (phone photos) at a smaller prefill and KV cost.
    /// </summary>
    public int? DefaultImageTokens { get; set; }
    /// <summary>Most tokens an image part of <see cref="ImageDetail.Low"/> detail becomes (#2115; default 256, capped by the compiled bound).</summary>
    public int LowDetailImageTokens { get; set; } = 256;
    /// <summary>
    /// Decodes the encoded files of audio parts (<see cref="AudioData.Bytes"/>, e.g. MP3) for a model served with audio input; null: WAV only
    /// (<see cref="Audio.WavFile"/>). Parts with decoded <see cref="AudioData.Samples"/> need no decoder.
    /// </summary>
    public Func<AudioData, Audio.AudioBuffer>? AudioDecoder { get; set; }
    /// <summary>
    /// Decodes the encoded files of video parts (<see cref="VideoData.Bytes"/>, e.g. MP4) into frames sampled for the model (and the audio track) for a model
    /// served with video input; null: only parts with decoded <see cref="VideoData.Frames"/> are accepted.
    /// </summary>
    public Func<VideoData, VideoClip>? VideoDecoder { get; set; }
    /// <summary>
    /// Default of <see cref="Structured.OutputFormat.AddsPromptHint"/>: requests with a JSON response format append its instruction
    /// (<see cref="Structured.OutputFormat.PromptHint"/>) to the system prompt (default true; the grammar enforces the format either way).
    /// </summary>
    public bool ResponseFormatHint { get; set; } = true;

    /// <summary>A shallow copy (the options are a bindable class, so callers adjust the copy instead of the shared instance).</summary>
    internal ModelServiceOptions Copy() => (ModelServiceOptions)MemberwiseClone();
}
