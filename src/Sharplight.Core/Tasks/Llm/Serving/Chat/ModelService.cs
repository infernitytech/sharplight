using System.Text;
using System.Text.Json;
using Sharplight.Llm.Structured;
using Sharplight.Runtime;
using Sharplight.Templating;
using Sharplight.Tokenizers;
using Sharplight.Video;

namespace Sharplight.Llm.Serving.Chat;

/// <summary>
/// The chat layer on top of an <see cref="IGenerationEngine"/>: renders messages (with tools) through the model's Jinja chat
/// template, submits the requests and turns the generated text into content / reasoning / tool-call events.
/// Thread-safe; many requests may be started concurrently (the engine queues or batches them).
/// </summary>
/// <example>
/// <code>
/// using var engine = model.CreateEngine(new ChatModelOptions { MaxConcurrentRequests = 1 });
/// var service = new ModelService(engine, new ModelServiceOptions { ModelName = "qwen3" });
/// var request = new ChatRequest
/// {
///     Messages = [new ChatTurn("user", "Name three primary colours.")],
///     MaxTokens = 128,
/// };
/// var result = await service.StartChat(request).CompleteAsync();
/// Console.WriteLine(result.Choices[0].Content);
/// </code>
/// </example>
public sealed class ModelService
{
    private readonly ChatTemplate? _template;
    private readonly ChatTemplate? _audioTemplate;
    private readonly IReadOnlyList<IToolCallFormat> _formats;
    private readonly string? _bos;
    /// <summary>The template can emit a <c>&lt;think&gt;</c> block (structured output leaves it free).</summary>
    private readonly bool _reasoningTemplate;
    private readonly ReasoningMarkers _reasoning;
    private readonly bool _harmony;   // OpenAI harmony output (gpt-oss): channels and recipients instead of think / tool markup
    /// <summary>Compiled output constraints by request shape (format, tools, flags); cleared when it reaches <see cref="MaxCachedConstraints"/>.</summary>
    private readonly System.Collections.Concurrent.ConcurrentDictionary<string, GrammarConstraint> _constraints = new(StringComparer.Ordinal);
    private const int MaxCachedConstraints = 64;
    private readonly ImagePrompts? _images;
    private readonly AudioPrompts? _audio;
    private readonly string? _templateSource;
    /// <summary>Every special token of the vocabulary with its text (built on first use).</summary>
    private (int Id, string Text)[]? _specialTokens;
    /// <summary>Special tokens chat outputs keep with <see cref="GenerationRequestBase.SkipSpecialTokens"/> (built on first use).</summary>
    private IReadOnlySet<int>? _chatProtocolTokens;
    private IReadOnlySet<int>? _markupTokens;
    private bool _markupTokensKnown;

    /// <summary>The engine requests are submitted to.</summary>
    public IGenerationEngine Engine { get; }
    /// <summary>The service settings.</summary>
    public ModelServiceOptions Options { get; }
    /// <summary>The tokenizer of the served model.</summary>
    public ITokenizer Tokenizer => Engine.Tokenizer;
    /// <summary>Name reported by the APIs.</summary>
    public string ModelName => Options.ModelName;
    /// <summary>Whether image parts are accepted: the engine's decoder takes media rows and an image prompt builder was given.</summary>
    public bool SupportsImages => _images is not null;
    /// <summary>Whether audio parts are accepted: the engine's decoder takes media rows and an audio prompt builder was given.</summary>
    public bool SupportsAudio => _audio is not null;
    /// <summary>Whether video parts are accepted: image input is (<see cref="SupportsImages"/>) and the vision tower takes video (<see cref="Vision.VisionParameters.TakesVideo"/>).</summary>
    public bool SupportsVideo => _images?.Encoder.Parameters.TakesVideo == true;
    /// <summary>
    /// Whether the audio tracks of video parts are heard (Qwen2.5-Omni's audio in video): video and audio input are accepted and the model interleaves a track
    /// with the frames' rows; otherwise tracks are ignored.
    /// </summary>
    public bool SupportsAudioInVideo => SupportsVideo && _audio is not null && _images!.Encoder.Parameters.TakesAudioInVideo;
    /// <summary>False when the model has no chat template and a plain <c>Role: text</c> transcript is used.</summary>
    public bool HasChatTemplate => _template is not null;
    /// <summary>
    /// The sampling the model's release recommends (<see cref="ModelServiceOptions.RecommendedSampling"/>, else <see cref="LlmModel.RecommendedSampling"/>), or null.
    /// The HTTP server applies it to the sampling fields a request leaves out (#1407); <see cref="Submit(ChatRequest, CancellationToken)"/> itself uses the request's <see cref="GenerationRequestBase.Sampling"/> as given.
    /// </summary>
    public SamplingDefaults? RecommendedSampling => Options.RecommendedSampling ?? Engine.RecommendedSampling;

    /// <summary>
    /// Creates the chat layer over <paramref name="engine"/> (<see cref="LlmModel.CreateEngine"/>): the model's chat template and, for an engine
    /// built with image or audio input, its image and audio prompts come with the engine. The caller keeps ownership of the engine.
    /// </summary>
    /// <param name="engine">The scheduler that runs the generations.</param>
    /// <param name="options">Name, defaults and overrides (<see cref="ModelServiceOptions.ChatTemplate"/> replaces the model's template); library defaults when null.</param>
    public ModelService(IGenerationEngine engine, ModelServiceOptions? options = null)
        : this(engine, engine.ChatTemplate, options, engine.Media?.Images, engine.Media?.Audio)
    {
    }

    /// <summary>Creates the chat layer over an engine built without a model (tests); <see cref="ModelServiceOptions.ChatTemplate"/> overrides <paramref name="chatTemplate"/>.</summary>
    /// <param name="engine">The scheduler that runs the generations.</param>
    /// <param name="chatTemplate">The Jinja chat template, or null for a plain transcript.</param>
    /// <param name="options">Name and defaults; library defaults when null.</param>
    /// <param name="images">Image prompts for an engine that takes media rows, or null to reject image parts. The caller keeps ownership.</param>
    /// <param name="audio">Audio prompts for an engine that takes media rows, or null to reject audio parts. The caller keeps ownership.</param>
    internal ModelService(IGenerationEngine engine, string? chatTemplate, ModelServiceOptions? options, ImagePrompts? images = null, AudioPrompts? audio = null)
    {
        Engine = engine;
        _images = images;
        _audio = audio;
        Options = options ?? new();
        var src = Options.ChatTemplate ?? chatTemplate;
        string? Tok(int? id) => id is int i ? engine.Tokenizer.TokenString(i) : null;
        _bos = Tok(engine.Tokenizer.BosId);
        if (!string.IsNullOrWhiteSpace(src))
        {
            _template = new ChatTemplate(src, _bos, Tok(engine.Tokenizer.EosId));
        }

        // A model whose prompts with audio render with their own template (MiniCPM-o 2.6, #847); an explicit template override wins.
        if (Options.ChatTemplate is null && audio?.ChatTemplate is { } audioTemplate)
        {
            _audioTemplate = new ChatTemplate(audioTemplate, _bos, Tok(engine.Tokenizer.EosId));
        }

        _templateSource = src;
        _harmony = ChatOutputParser.IsHarmonyTemplate(src);
        _formats = Options.ToolFormats ?? (_harmony ? [ToolCallFormats.Hermes] : ToolCallFormats.ForTemplate(src));
        _reasoningTemplate = ReasoningMarkers.Find(src) is not null;
        _reasoning = ReasoningMarkers.ForTemplate(src);
    }

    // ---- prompt -----------------------------------------------------------------------------------------------------

    internal ChatPrompt BuildPrompt(ChatRequest r)
    {
        var images = r.Messages.SelectMany(m => m.Parts ?? []).Where(p => p.Type == "image").ToList();
        if (images.Count > 0 && _images is null)
        {
            throw new EngineException("Image inputs are not supported by this serving configuration.", "invalid_request");
        }

        var recordings = r.Messages.SelectMany(m => m.Parts ?? []).Where(p => p.Type == "audio").ToList();
        if (recordings.Count > 0 && _audio is null)
        {
            throw new EngineException("Audio inputs are not supported by this serving configuration.", "invalid_request");
        }

        // A spoken answer may render with its own template (MiniCPM-o 2.6's TTS template, #1162), and so may a prompt with audio (the same template, #847).
        var chatTemplate = r.Speech?.Template ?? (recordings.Count > 0 ? _audioTemplate : null) ?? _template;
        var videos = r.Messages.SelectMany(m => m.Parts ?? []).Where(p => p.Type == "video").ToList();
        if (videos.Count > 0 && (!SupportsVideo || chatTemplate?.TakesImageParts != true))
        {
            throw new EngineException("Video inputs are not supported by this serving configuration.", "invalid_request");
        }

        bool useTools = r.Tools.Count > 0 && r.ToolChoice.Mode != ToolChoiceMode.None;
        var tools = useTools ? r.Tools.Where(t => r.ToolChoice.Mode != ToolChoiceMode.Function || t.Name == r.ToolChoice.FunctionName).Select(ToDefinition).ToList() : null;
        if (useTools && tools!.Count == 0)
        {
            tools = [.. r.Tools.Select(ToDefinition)];
        }

        // A message with audio becomes text the way MiniCPM-o's chat() writes it: its parts joined by newlines, each recording as the audio marker.
        // Templates that render audio parts themselves (Gemma 4: <|audio|> per part) get the parts, unless they take no image parts either.
        bool flattenAudio = recordings.Count > 0 && (_audio!.FlattensTurns || chatTemplate?.TakesImageParts != true);
        var msgs = r.Messages.Select(t => flattenAudio && t.Parts?.Any(p => p.Type == "audio") == true ? FlattenAudioTurn(t) : t).Select(ToMessage).ToList();
        if (images.Count > 0 && chatTemplate?.TakesImageParts != true)
        {
            // A template that takes string content only (InternVL's chatml) gets the image placeholder inside the text, where the parts were (#136).
            string imageToken = _images!.Encoder.Parameters.ImageToken;
            msgs = [.. msgs.Select(m => m.FlattenParts(imageToken))];
        }

        if (chatTemplate?.TakesMidConversationSystem == false)
        {
            // System messages inside the conversation (Anthropic's mid-conversation-tool-changes beta, OpenAI system / developer turns, #1408) go
            // into the leading system prompt, in order, for templates that raise on them or drop them.
            msgs = [.. Templating.ChatMessage.FoldSystemMessages(msgs)];
        }

        if (r.Speech?.SystemPrompt is { } speechSystem && !msgs.Any(m => m.Role == "system"))
        {
            // A spoken answer needs the model's speech system prompt (Qwen2.5-Omni's "You are Qwen, a virtual human ..."), unless the caller wrote their own.
            msgs.Insert(0, new Templating.ChatMessage("system", speechSystem));
        }

        if (r.ResponseFormat?.PromptHint is { } hint && (r.ResponseFormat.AddsPromptHint ?? Options.ResponseFormatHint))
        {
            int sys = msgs.FindIndex(m => m.Role == "system");
            if (sys >= 0)
            {
                msgs[sys] = msgs[sys] with { Content = (msgs[sys].Content ?? "") + "\n\n" + hint };
            }
            else
            {
                msgs.Insert(0, new Templating.ChatMessage("system", hint));
            }
        }
        Dictionary<string, object?>? ctx = null;
        foreach (var kv in r.Speech?.TemplateContext ?? new Dictionary<string, object?>())
        {
            (ctx ??= [])[kv.Key] = kv.Value;
        }

        if (recordings.Count > 0)
        {
            foreach (var kv in _audio!.TemplateContext)
            {
                (ctx ??= [])[kv.Key] = kv.Value;
            }
        }

        if (r.TemplateContext is not null)
        {
            foreach (var kv in r.TemplateContext)
            {
                (ctx ??= [])[kv.Key] = kv.Value;
            }
        }

        // Thinking is one option (#1082): ChatRequest.Reasoning wins over an enable_thinking in the template context.
        // ChatReasoning.Default (#2652) leaves enable_thinking as the template context has it.
        if (r.Reasoning is { Enabled: bool enabled })
        {
            (ctx ??= [])["enable_thinking"] = enabled;
        }

        // The request's effort also reaches templates that read a reasoning_effort variable (Qwen4, gpt-oss, Qwen3.8, DeepSeek-V4, #1394), unless
        // chat_template_kwargs set it. Thinking off stays enable_thinking=false alone: templates spell it differently (Qwen4 "off", Hy3 "no_think")
        // and Qwen4 rejects enable_thinking=false next to any other effort.
        bool effortAdded = false;
        if (chatTemplate is not null && r.Reasoning is { Enabled: true, Effort: { } effort } && ctx?.ContainsKey("reasoning_effort") != true)
        {
            (ctx ??= [])["reasoning_effort"] = effort;
            effortAdded = true;
        }

        string text;
        if (chatTemplate is null)
        {
            if (r.ContinueFinalMessage)
            {
                throw new EngineException("This model has no chat template, so it cannot continue the final message.", "invalid_request");
            }

            text = FallbackPrompt(msgs);
        }
        else
        {
            try
            {
                text = Render(chatTemplate, msgs, r.ContinueFinalMessage, ctx, tools);
            }
            catch (TemplateRaisedException) when (effortAdded)
            {
                // The template rejects that effort (Qwen3.8 takes xhigh / medium / low only, Qwen4 xhigh / high / low): render with the template's
                // default effort as before #1394, rather than failing a request that names an OpenAI effort. Model-side steering still gets it.
                ctx!.Remove("reasoning_effort");
                text = Render(chatTemplate, msgs, r.ContinueFinalMessage, ctx, tools);
            }
        }
        bool startsInReasoning = ChatOutputParser.PromptEndsInReasoning(text, _reasoning.Start);
        bool defaultThinks = r.Reasoning is { Enabled: null, MaxTokens: not null } && chatTemplate is not null
            && (startsInReasoning || _reasoningTemplate && ThinksByDefault(chatTemplate, msgs, r.ContinueFinalMessage, ctx, tools, text));
        if (images.Count > 0)
        {
            // Templates that write plain placeholder text for an image (Kimi K3) get the tower's image token in its place (#167).
            text = _images!.Encoder.Parameters.WithImageTokens(text);
        }

        return new ChatPrompt(text, Encode(text), startsInReasoning)
        {
            DefaultThinks = defaultThinks,
            ContinuesText = r.ContinueFinalMessage,
            Images = [.. images.Select(p => DecodeImage(p.Image))],
            ImageTokens = [.. images.Select(p => ImageTokensFor(p.Image))],
            Audio = [.. recordings.Select(p => DecodeAudio(p.Audio))],
            Videos = [.. videos.Select(p => DecodeVideo(p.Video))],
        };
    }

    /// <summary>
    /// Whether a template thinks by default (#2652): the prompt rendered with <c>enable_thinking</c> on is <paramref name="prompt"/> (Qwen3, or a
    /// template that does not read the flag and lets the model decide). A template that adds a thinking switch only when asked (Gemma 4's
    /// <c>&lt;|think|&gt;</c>) does not; neither does one that rejects the flag.
    /// </summary>
    private static bool ThinksByDefault(ChatTemplate template, List<Templating.ChatMessage> msgs, bool continueFinal, Dictionary<string, object?>? ctx,
        IReadOnlyList<ToolDefinition>? tools, string prompt)
    {
        var on = ctx is null ? new Dictionary<string, object?>() : new Dictionary<string, object?>(ctx);
        on["enable_thinking"] = true;
        try
        {
            return Render(template, msgs, continueFinal, on, tools) == prompt;
        }
        catch (Exception e) when (e is TemplateRaisedException or EngineException)
        {
            return false;
        }
    }

    /// <summary>
    /// The prompt of a chat request: a new assistant turn after the messages, or the last (assistant) message continued (#2281,
    /// <see cref="ChatRequest.ContinueFinalMessage"/>; a request that cannot be continued fails with code <c>invalid_request</c>).
    /// </summary>
    private static string Render(ChatTemplate template, List<Templating.ChatMessage> msgs, bool continueFinal, Dictionary<string, object?>? ctx,
        IReadOnlyList<ToolDefinition>? tools)
    {
        if (!continueFinal)
        {
            return template.Render(msgs, addGenerationPrompt: true, ctx, tools);
        }

        try
        {
            return template.RenderContinuation(msgs, ctx, tools);
        }
        catch (Exception e) when (e is ArgumentException or InvalidOperationException)
        {
            throw new EngineException(e.Message, "invalid_request");
        }
    }

    /// <summary>
    /// The frames of a video part, its audio track at the audio tower's rate when the model hears it (<see cref="SupportsAudioInVideo"/> and <see cref="VideoData.UseAudio"/>), else without it.
    /// </summary>
    /// <exception cref="EngineException">The part has no frames and no decoder takes its file, or decoding fails (code <c>invalid_request</c>).</exception>
    private VideoClip DecodeVideo(VideoData? video)
    {
        VideoClip frames;
        if (video?.Frames is { } given)
        {
            frames = given;
        }
        else if (video?.Bytes is not { Length: > 0 })
        {
            throw new EngineException("Video parts must carry the video inline (decoded frames or file bytes).", "invalid_request");
        }
        else if (Options.VideoDecoder is not { } decode)
        {
            throw new EngineException("Video files are not decoded by this serving configuration; send decoded frames.", "invalid_request");
        }
        else
        {
            try
            {
                frames = decode(SupportsAudioInVideo ? video : video with { UseAudio = false });
            }
            catch (Exception e) when (e is not EngineException and not OutOfMemoryException)
            {
                throw new EngineException($"The video could not be decoded ({video.MediaType ?? "unknown type"}): {e.Message}", "invalid_request");
            }
        }

        // ConvertTo always makes a new object: a track already mono at the tower's rate is kept as it is (the clip stays the same).
        var track = SupportsAudioInVideo && video?.UseAudio != false && frames.Audio is { FrameCount: > 0 } audio
            ? audio.SampleRate == _audio!.SampleRate && audio.Channels == 1 ? audio : audio.ConvertTo(_audio.SampleRate, 1)
            : null;
        return ReferenceEquals(track, frames.Audio) ? frames : frames with { Audio = track };
    }

    /// <summary>
    /// A turn with audio parts as one text: images as the tower's image token, recordings as <see cref="AudioPrompts.Marker"/>; joined by newlines where
    /// the layout flattens turns (MiniCPM-o's <c>chat</c>), else as they come (what a template would have written for the parts).
    /// </summary>
    private ChatTurn FlattenAudioTurn(ChatTurn t)
    {
        var pieces = t.Parts!.Select(p => p.Type switch
        {
            "text" => p.Text ?? "",
            "audio" => _audio!.Marker,
            "video" => _images!.Encoder.Parameters.VideoToken,
            _ => _images!.Encoder.Parameters.ImageToken,
        });
        return t with { Content = string.Join(_audio!.FlattensTurns ? "\n" : "", pieces), Parts = null };
    }

    /// <summary>The samples of an audio part.</summary>
    /// <exception cref="EngineException">The part has no inline recording, or it cannot be decoded (code <c>invalid_request</c>).</exception>
    private Audio.AudioBuffer DecodeAudio(AudioData? audio)
    {
        if (audio?.Samples is { } samples)
        {
            return samples;
        }

        if (audio?.Bytes is not { Length: > 0 })
        {
            throw new EngineException("Audio parts must carry the recording inline (base64 data).", "invalid_request");
        }

        try
        {
            if (Options.AudioDecoder is { } decode)
            {
                return decode(audio);
            }

            if (audio.Format is { } format && !format.Contains("wav", StringComparison.OrdinalIgnoreCase))
            {
                throw new EngineException($"Audio format '{format}' is not supported; send WAV.", "invalid_request");
            }

            using var stream = new MemoryStream(audio.Bytes.ToArray(), writable: false);
            return Sharplight.Audio.WavFile.Read(stream);
        }
        catch (Exception e) when (e is not EngineException and not OutOfMemoryException)
        {
            throw new EngineException($"The audio could not be decoded ({audio.Format ?? "unknown format"}): {e.Message}", "invalid_request");
        }
    }

    /// <summary>The request with the prompt's audio markers expanded into the recordings' placeholder rows (unchanged without audio).</summary>
    /// <exception cref="EngineException">The template rendered a different number of audio markers than there are recordings.</exception>
    private GenerationRequest WithAudio(GenerationRequest request, ChatPrompt prompt)
    {
        if (prompt.Audio.Count == 0 && !prompt.Videos.Any(v => v.Audio is not null))
        {
            return request;
        }

        try
        {
            request = _audio!.WithAudio(request, prompt.Audio);
            request = _audio.WithVideoAudio(request, [.. prompt.Videos.Where(v => v.Audio is not null).Select(v => v.Audio!)]);
        }
        catch (ArgumentException e)
        {
            throw new EngineException(e.Message, "invalid_request");
        }

        return _audio.StopTokenIds.Count == 0 ? request : request with { StopTokenIds = [.. request.StopTokenIds, .. _audio.StopTokenIds] };
    }

    /// <summary>The tokens of a rendered prompt (BOS added unless the template wrote it).</summary>
    private int[] Encode(string text)
    {
        bool addSpecial = Tokenizer.AddBos && _bos is not null && !text.StartsWith(_bos, StringComparison.Ordinal);
        return Tokenizer.Encode(text, addSpecial, parseSpecial: true);
    }

    /// <summary>
    /// The token budget of an image part (#2115): its <see cref="ImageData.MaxTokens"/>, else its <see cref="ImageData.Detail"/> level
    /// (<see cref="ModelServiceOptions.LowDetailImageTokens"/>, <see cref="ModelServiceOptions.DefaultImageTokens"/>); null = the encoder's compiled bound.
    /// </summary>
    /// <exception cref="EngineException">A budget is not positive (code <c>invalid_request</c>).</exception>
    private int? ImageTokensFor(ImageData? image)
    {
        int? tokens = image?.MaxTokens ?? (image?.Detail ?? ImageDetail.Auto) switch
        {
            ImageDetail.Low => Options.LowDetailImageTokens,
            ImageDetail.High => null,
            _ => Options.DefaultImageTokens,
        };
        if (tokens is <= 0)
        {
            throw new EngineException($"An image's token budget must be positive, got {tokens}.", "invalid_request");
        }

        return tokens;
    }

    /// <summary>The pixels of an image part.</summary>
    /// <exception cref="EngineException">The part has no inline image, or it cannot be decoded (code <c>invalid_request</c>).</exception>
    private Vision.RgbImage DecodeImage(ImageData? image)
    {
        if (image?.Bytes is not { Length: > 0 })
        {
            throw new EngineException("Image parts must carry the image inline (base64 data); image URLs are not fetched.", "invalid_request");
        }

        if (Options.ImageDecoder is null && !Sharplight.Images.PngCodec.IsPng(image.Bytes.Span))
        {
            throw new EngineException(
                $"The image ({image.MediaType ?? "unknown type"}) can't be decoded: without an image decoder only PNG images are read. "
                + Runtime.ImageDecoderExtensions.MissingDecoderMessage, "invalid_request");
        }

        try
        {
            return Options.ImageDecoder is { } decode ? decode(image) : Sharplight.Images.PngCodec.Decode(image.Bytes.Span);
        }
        catch (Exception e) when (e is not EngineException and not OutOfMemoryException)
        {
            throw new EngineException($"The image could not be decoded ({image.MediaType ?? "unknown type"}): {e.Message}", "invalid_request");
        }
    }

    /// <summary>The request with the prompt's image placeholders expanded into the images' rows (unchanged without images).</summary>
    /// <exception cref="EngineException">The template rendered a different number of image placeholders than there are images.</exception>
    private GenerationRequest WithImages(GenerationRequest request, ChatPrompt prompt)
    {
        if (prompt.Images.Count == 0 && prompt.Videos.Count == 0)
        {
            return request;
        }

        try
        {
            var audioRows = prompt.Videos.Select(v => v.Audio is { } track ? _audio!.RowsFor(track) : 0).ToList();
            return _images!.WithImages(request, prompt.Images, prompt.Videos, audioRows, prompt.ImageTokens);
        }
        catch (ArgumentException e)
        {
            throw new EngineException(e.Message, "invalid_request");
        }
    }

    /// <summary>Number of prompt tokens the request would occupy after template rendering.</summary>
    /// <exception cref="EngineException">The request contains images and the model is served without image input.</exception>
    public int CountTokens(ChatRequest r)
    {
        var prompt = BuildPrompt(r);
        // The architecture's layout, which may add text around an image's rows (begin / end tokens, Kimi K3.1's size text).
        return WithAudio(WithImages(new GenerationRequest { PromptTokens = prompt.Tokens }, prompt), prompt).PromptTokens.Length;
    }

    private static string FallbackPrompt(List<Templating.ChatMessage> msgs)
    {
        var sb = new StringBuilder();
        foreach (var m in msgs)
        {
            sb.Append(char.ToUpperInvariant(m.Role[0])).Append(m.Role[1..]).Append(": ").Append(m.Content).Append('\n');
        }

        return sb.Append("Assistant:").ToString();
    }

    private static ToolDefinition ToDefinition(ToolSpec t)
    {
        IReadOnlyDictionary<string, object?>? pars = null;
        if (!string.IsNullOrWhiteSpace(t.ParametersJson) && JsonClr.Parse(t.ParametersJson) is JinjaDict d)
        {
            pars = d.ToDictionary(kv => (string)kv.Key, kv => kv.Value);
        }

        return new ToolDefinition(t.Name, t.Description, pars);
    }

    private static Templating.ChatMessage ToMessage(ChatTurn t)
    {
        string? content = t.Content;
        IReadOnlyList<Templating.ChatContentPart>? parts = null;
        if (t.Parts is { Count: > 0 } ps)
        {
            if (ps.All(p => p.Type == "text"))
            {
                content = string.Concat(ps.Select(p => p.Text));
            }
            else
            {
                parts = [.. ps.Select(p => p.Type switch
                {
                    "text" => Templating.ChatContentPart.FromText(p.Text ?? ""),
                    "audio" => Templating.ChatContentPart.Audio(),
                    "video" => Templating.ChatContentPart.Video(),
                    _ => Templating.ChatContentPart.Image(),
                })];
            }
        }
        var calls = t.ToolCalls?.Select(c => new ChatToolCall(c.Id, c.Name, JsonClr.ParseObject(c.ArgumentsJson))).ToList();
        return new Templating.ChatMessage(t.Role, content ?? (parts is null && calls is null ? "" : null), parts, t.Reasoning, calls, t.Name, t.ToolCallId);
    }

    // ---- running ----------------------------------------------------------------------------------------------------

    /// <summary>Submits a chat request (N independent choices). Admission errors are thrown here, before any output exists.</summary>
    /// <param name="r">The conversation and settings.</param>
    /// <param name="cancellationToken">Cancels all choices.</param>
    /// <exception cref="EngineException">The request was not admitted (see <see cref="IGenerationEngine.Submit"/>).</exception>
    public ChatRun Submit(ChatRequest r, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(r);
        if (r.Speech is not null && r.N != 1)
        {
            throw new EngineException("A spoken answer needs n = 1.", "invalid_request");
        }

        var prompt = BuildPrompt(r);
        bool useTools = r.Tools.Count > 0 && r.ToolChoice.Mode != ToolChoiceMode.None;
        var names = r.Tools.Select(t => t.Name).ToList();
        var (constraint, maxTokens) = WithReasoningBudget(r, prompt, BuildConstraint(r, prompt), useTools);
        var template = EngineRequest(r, prompt.Tokens, maxTokens) with
        {
            Constraint = constraint,
            ReasoningEffort = ReasoningEffort(r),
            KeepSpecialTokens = r.SkipSpecialTokens ? KeptSpecialTokens(ChatProtocolTokens, r.StopStrings) : null,
            MinTokens = AnswersToolResults(r) ? Math.Max(1, r.MinTokens) : r.MinTokens,
        };
        template = WithAudio(WithImages(template, prompt), prompt);
        if (r.Speech is { } speech)
        {
            template = template with
            {
                HiddenStates = speech,
                BypassPrefixCache = template.BypassPrefixCache || speech.IncludesPrompt,
                StopTokenIds = [.. template.StopTokenIds, .. speech.StopTokens.Select(Tokenizer.TokenId).OfType<int>().Where(id => !template.StopTokenIds.Contains(id))],
            };
            speech.ServiceFirstAudioHold = Options.SpokenFirstAudioHold;
            speech.SetPrompt(template);
        }

        var parserOptions = new ChatOutputParserOptions
        {
            ToolCallFormats = useTools ? _formats : [],
            ToolNames = useTools ? names : [],
            StartsInReasoning = prompt.StartsInReasoning,
            ContinuesText = prompt.ContinuesText,
            ReasoningStart = _reasoning.Start,
            ReasoningEnd = _reasoning.End,
            ToolCallsEndReasoning = _reasoning.EndsAtToolCall,
            Harmony = _harmony,
            // The grammar lets a JSON answer come inside a Markdown fence (#753, OutputFormat.AddChatAnswerTo).
            StripJsonFence = r.ResponseFormat?.IsJson ?? false,
        };
        return Start(template, r.N, () => new ChatOutputParser(parserOptions), cancellationToken);
    }

    /// <summary>
    /// Whether the answer follows tool results (the last message is a tool turn and is not continued): such an answer does not end before its first
    /// token (#2639). Right after a tool result Gemma 4 E4B with thinking off puts up to ~30 % of its first token on end tokens (<c>&lt;|tool_response&gt;</c>,
    /// <c>&lt;turn|&gt;</c>, <c>&lt;eos&gt;</c>; llama.cpp's logits agree), which left an empty answer under the tool card in ~8 % of the
    /// answers at its recommended sampling. An answer of no tokens after a tool result is never the one asked for.
    /// </summary>
    private static bool AnswersToolResults(ChatRequest r) => !r.ContinueFinalMessage && r.Messages.Count > 0 && r.Messages[^1].Role == "tool";

    /// <summary>
    /// Applies <see cref="ChatReasoning.MaxTokens"/> (#2642): wraps the request's constraint in a <see cref="ReasoningBudgetConstraint"/> that
    /// forces the reasoning end marker at the budget and ends the answer after the block at <see cref="ChatRequest.MaxTokens"/> (or
    /// <see cref="ModelServiceOptions.DefaultMaxTokens"/>) tokens with finish reason Length (#2668; not with
    /// <see cref="ChatReasoning.AnswerTakesUnusedBudget"/>), and raises the engine's token limit to budget + markers + answer limit, so the
    /// answer keeps its limit. Without a budget, with a
    /// <see cref="ChatReasoning.Default"/> budget on a template that does not think by default (<see cref="ChatPrompt.DefaultThinks"/>, #2652), or
    /// for a model without reasoning markers (no reasoning block in the template, Harmony), both stay as they are.
    /// </summary>
    private (IOutputConstraint? Constraint, int MaxTokens) WithReasoningBudget(ChatRequest r, ChatPrompt prompt, IOutputConstraint? constraint, bool useTools)
    {
        if (r.Reasoning is not { MaxTokens: int budget } reasoning || reasoning.Enabled is null && !prompt.DefaultThinks || _harmony || !(_reasoningTemplate || prompt.StartsInReasoning)
            || r.ContinueFinalMessage && !prompt.StartsInReasoning)
        {
            return (constraint, r.MaxTokens);
        }

        var endTokens = MarkerTokens(_reasoning.End);
        if (endTokens.Length == 0)
        {
            return (constraint, r.MaxTokens);
        }

        IReadOnlyList<string> otherEnds = useTools && _reasoning.EndsAtToolCall ? [.. _formats.Select(f => f.StartMarker).OfType<string>()] : [];
        int answer = r.MaxTokens > 0 ? r.MaxTokens : Options.DefaultMaxTokens;
        var wrapped = new ReasoningBudgetConstraint(Tokenizer, _reasoning, endTokens, budget, prompt.StartsInReasoning, otherEnds, constraint,
            reasoning.AnswerTakesUnusedBudget ? 0 : Math.Max(0, answer));
        // The markers the model writes itself count too: the start marker unless the prompt opened the block.
        int markers = endTokens.Length + (prompt.StartsInReasoning ? 0 : MarkerTokens(_reasoning.Start).Length);
        return (wrapped, (int)Math.Min(int.MaxValue, (long)budget + markers + answer));
    }

    /// <summary>The tokens of a reasoning marker: its control token when it is one, else its encoding.</summary>
    private int[] MarkerTokens(string marker)
        => Tokenizer.TokenId(marker) is int id && Tokenizer.IsSpecial(id) ? [id] : Tokenizer.Encode(marker, addSpecial: false, parseSpecial: true);

    /// <summary>
    /// The reasoning effort a chat request steers by: its own, else <c>none</c> when its prompt turns thinking off (as the remote code and vLLM
    /// steer such a request), else null (the model's default).
    /// </summary>
    private static string? ReasoningEffort(ChatRequest r)
    {
        if (r.Reasoning is { Enabled: bool enabled } reasoning)
        {
            return enabled ? reasoning.Effort : ReasoningEffortSteering.None;
        }

        // Without Reasoning (or with ChatReasoning.Default), a template context that turns thinking off steers like ChatReasoning.Off.
        return r.TemplateContext?.TryGetValue("enable_thinking", out var et) == true && et is false ? ReasoningEffortSteering.None : null;
    }

    /// <summary>The engine request of a chat or completion request: its shared settings (<see cref="GenerationRequestBase"/>) and the prompt.</summary>
    private static GenerationRequest EngineRequest(GenerationRequestBase r, ReadOnlyMemory<int> prompt, int maxTokens) => new()
    {
        PromptTokens = prompt, MaxTokens = maxTokens, Sampling = r.Sampling, StopStrings = r.StopStrings, StopTokenIds = r.StopTokenIds,
        StopAtEog = r.StopAtEog, MinTokens = r.MinTokens, SkipSpecialTokens = r.SkipSpecialTokens, Priority = r.Priority, Tenant = r.Tenant,
        CachePartition = r.CachePartition, CacheSalt = r.CacheSalt, Timeout = r.Timeout, QueueTimeout = r.QueueTimeout, Logprobs = r.Logprobs,
        TopLogprobs = r.TopLogprobs, TextDiffusion = r.TextDiffusion,
    };

    /// <summary>Text of the placeholder user turn that marks where a warm-up prefix ends (<see cref="WarmUpAsync"/>).</summary>
    private const string PrefixEndMarker = "SHARPLIGHT_PREFIX_END_7f3a9c";

    /// <summary>
    /// Prefills the prompt prefix that requests starting with <paramref name="prefix"/>'s messages share into the prefix cache, without an answer:
    /// typically the system message (with the response format's instruction when <see cref="ChatRequest.ResponseFormat"/> is set) before the
    /// first user message. Later requests with the same messages, response format, hint and thinking settings, followed by their own turns,
    /// reuse the computed KV instead of prefilling it again (whole KV blocks, or the whole prefix on the slot that ran the warm-up). The
    /// response format's grammar is compiled too, so the first such request does not wait for it.
    /// </summary>
    /// <param name="prefix">
    /// The shared messages (those before the first user message, or ending with a complete assistant turn) and the settings that change the
    /// rendered prompt: <see cref="ChatRequest.ResponseFormat"/> (with its <see cref="OutputFormat.AddsPromptHint"/>), <see cref="ChatRequest.Reasoning"/>,
    /// <see cref="ChatRequest.TemplateContext"/>, tools, and
    /// the cache partition / salt. Sampling and length settings are ignored; image parts are not allowed.
    /// </param>
    /// <param name="cancellationToken">Cancels the warm-up.</param>
    /// <returns>The prefilled tokens, how many of them were cached already, and the time it took.</returns>
    /// <exception cref="EngineException">The prefix cannot be rendered or was not admitted, or the engine failed while prefilling it.</exception>
    /// <exception cref="DeviceLostException">
    /// The model's device was lost, before or while prefilling (#668): the model must be reloaded before it serves again (a new exception
    /// whose inner exception is the engine's <see cref="GenerationChunk.Failure"/>).
    /// </exception>
    /// <exception cref="OperationCanceledException">The warm-up was cancelled.</exception>
    public async Task<ChatWarmUpResult> WarmUpAsync(ChatRequest prefix, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(prefix);
        cancellationToken.ThrowIfCancellationRequested();
        // Rendered with a placeholder user turn after the prefix, as a real request renders it: the prefix is the text before the placeholder.
        var probe = new ChatRequest
        {
            Messages = [.. prefix.Messages, new ChatTurn("user", PrefixEndMarker)],
            Tools = prefix.Tools, ToolChoice = prefix.ToolChoice, ResponseFormat = prefix.ResponseFormat, Reasoning = prefix.Reasoning,
            TemplateContext = prefix.TemplateContext,
        };
        var full = BuildPrompt(probe);
        if (full.Images.Count > 0 || full.Audio.Count > 0 || full.Videos.Count > 0)
        {
            throw new EngineException("A warm-up prefix cannot contain images, audio or video.", "invalid_request");
        }

        int end = full.Text.IndexOf(PrefixEndMarker, StringComparison.Ordinal);
        if (end < 0)
        {
            throw new EngineException("The chat template does not render a user message's text verbatim, so the shared prefix cannot be found.", "invalid_request");
        }

        // Tokens of the prefix alone may merge differently at its end than inside a whole prompt: keep the part both tokenizations share.
        var own = Encode(full.Text[..end]);
        int common = 0;
        while (common < own.Length && common < full.Tokens.Length && own[common] == full.Tokens[common])
        {
            common++;
        }

        if (common == 0)
        {
            throw new EngineException("The warm-up prefix is empty.", "invalid_request");
        }

        // The grammar of the format is compiled and cached for the requests that follow.
        _ = BuildConstraint(probe, full);
        var request = new GenerationRequest
        {
            PromptTokens = full.Tokens[..common], Sampling = SamplingOptions.Greedy, MaxTokens = 1, PromptOnly = true, Priority = prefix.Priority, Tenant = prefix.Tenant,
            CachePartition = prefix.CachePartition, CacheSalt = prefix.CacheSalt, Timeout = prefix.Timeout, QueueTimeout = prefix.QueueTimeout,
            ReasoningEffort = ReasoningEffort(prefix),
        };
        var handle = Engine.Submit(request, cancellationToken);
        await foreach (var chunk in handle.ReadAllAsync(CancellationToken.None).ConfigureAwait(false))
        {
            if (chunk.Finish is not { } finish)
            {
                continue;
            }

            switch (finish)
            {
                case FinishReason.Cancelled:
                    cancellationToken.ThrowIfCancellationRequested();
                    throw new EngineException("The warm-up was cut off: the model was unloaded or its engine stopped.", "shutting_down");
                case FinishReason.Timeout:
                    throw new EngineException("The warm-up ran out of time.", "timeout");
                case FinishReason.Error when DeviceLostException.Find(chunk.Failure) is { } lost:
                    // Kept as a device loss (#691) so hosts (the C API's SHARPLIGHT_ERROR_DEVICE_LOST) know to reload the model.
                    throw lost.Again();
                case FinishReason.Error:
                    throw new EngineException("The warm-up failed: " + (chunk.Failure?.Message ?? "unknown error"), "engine_error");
                default:
                    return new ChatWarmUpResult(common, chunk.Usage?.CachedTokens ?? 0, chunk.Timings ?? default);
            }
        }

        throw new EngineException("The warm-up ended without a result.", "engine_error");
    }

    /// <summary>Submits a raw text completion request.</summary>
    /// <exception cref="EngineException">The request was not admitted (see <see cref="IGenerationEngine.Submit"/>).</exception>
    public ChatRun Submit(CompletionRequest r, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(r);
        var tokens = !r.PromptTokens.IsEmpty ? r.PromptTokens : Tokenizer.Encode(r.Prompt ?? "", addSpecial: true, parseSpecial: true);
        var template = EngineRequest(r, tokens, r.MaxTokens) with
        {
            KeepSpecialTokens = r.SkipSpecialTokens ? KeptSpecialTokens(MarkupTokens, r.StopStrings) : null,
            Constraint = r.ResponseFormat is { } format ? Compile("completion|" + format.CacheKey, b => format.AddTo(b), null) : null,
        };
        return Start(template, r.N, null, cancellationToken);
    }

    // ---- special tokens ---------------------------------------------------------------------------------------------

    /// <summary>
    /// The control tokens a chat output keeps when it hides special tokens: those the chat template writes (turn, channel and tool-call
    /// markers, harmony headers) and the output parser's own markers, so <see cref="ChatOutputParser"/> still sees them. A control token
    /// the template never writes (Gemma 4's image-end <c>&lt;image|&gt;</c>, which only the image processor inserts) is hidden (#677). Special tokens
    /// that are content markup (DeepSeek-OCR's <c>&lt;td&gt;</c> / <c>&lt;tr&gt;</c>, <see cref="SpecialTokenSets.Markup"/>, #2181) are kept as well.
    /// </summary>
    internal IReadOnlySet<int> ChatProtocolTokens => _chatProtocolTokens ??= ProtocolTokens();

    /// <summary>The special tokens that are content markup (<see cref="SpecialTokenSets.Markup"/>, #2181), or null when the vocabulary has none.</summary>
    private IReadOnlySet<int>? MarkupTokens => _markupTokensKnown ? _markupTokens : SetMarkupTokens();

    private IReadOnlySet<int>? SetMarkupTokens()
    {
        _markupTokens = SpecialTokenSets.WithMarkup(_specialTokens ??= SpecialTokenSets.Of(Tokenizer), null);
        _markupTokensKnown = true;
        return _markupTokens;
    }

    private IReadOnlySet<int> ProtocolTokens()
    {
        var texts = new List<string?> { _templateSource, ChatOutputParserOptions.DefaultReasoningStart, ChatOutputParserOptions.DefaultReasoningEnd, _reasoning.Start, _reasoning.End };
        texts.AddRange(_formats.SelectMany(f => new[] { f.StartMarker, f.EndMarker }));
        return KeptSpecialTokens(MarkupTokens, texts) ?? new HashSet<int>();
    }

    /// <summary><paramref name="baseSet"/> plus the special tokens whose text occurs in one of <paramref name="texts"/> (e.g. stop strings).</summary>
    private IReadOnlySet<int>? KeptSpecialTokens(IReadOnlySet<int>? baseSet, IReadOnlyList<string?> texts)
        => texts.All(string.IsNullOrEmpty) ? baseSet : SpecialTokenSets.Referenced(_specialTokens ??= SpecialTokenSets.Of(Tokenizer), baseSet, texts);

    // ---- structured output ------------------------------------------------------------------------------------------

    /// <summary>
    /// The output constraint of a chat request, or null when it has none: the response format and/or the tool-call syntax
    /// with each tool's parameter schema, after an optional (free) reasoning block. Forced tool calls are always
    /// constrained; with <see cref="ToolChoiceMode.Auto"/> and strict tools the grammar starts at the format's start marker.
    /// </summary>
    internal IOutputConstraint? BuildConstraint(ChatRequest r, ChatPrompt prompt)
    {
        bool useTools = r.Tools.Count > 0 && r.ToolChoice.Mode != ToolChoiceMode.None;
        var tools = useTools && r.ToolChoice.Mode == ToolChoiceMode.Function ? r.Tools.Where(t => t.Name == r.ToolChoice.FunctionName).ToList() : r.Tools;
        if (tools.Count == 0)
        {
            tools = r.Tools;
        }

        bool forced = useTools && r.ToolChoice.Mode is ToolChoiceMode.Required or ToolChoiceMode.Function;
        bool strict = useTools && r.ToolChoice.Mode == ToolChoiceMode.Auto && r.Tools.Any(t => t.Strict);
        // A named function is called exactly once (#2725); "required" and strict tools may make several calls.
        bool oneCall = useTools && r.ToolChoice.Mode == ToolChoiceMode.Function;
        var format = r.ResponseFormat;
        // Only a template-specific format tells which syntax the model writes by itself (an unknown template lists all of them, and the parser
        // reads each): strict tools are enforced in that syntax only. A forced call has to be made whatever the template says, so a template
        // that names no syntax gets the first listed one (#2320: SmolLM2's template renders no tools; its forced call was free text).
        var callFormat = _formats.Count == 1 || (forced && _formats.Count > 1) ? _formats[0] : null;
        if (format is null && !(callFormat is not null && (forced || strict)))
        {
            return null;
        }

        if (format is null && !forced)
        {
            // Strict tools, free answer: the grammar takes over at the call's start marker.
            if (callFormat!.StartMarker is not { } marker)
            {
                return null;
            }

            return Compile("strict|" + ToolsKey(callFormat, tools), b => ToolCallGrammar.Calls(b, callFormat, tools, afterStartMarker: true)!,
                new GrammarConstraintOptions { Trigger = marker, TriggerOptional = true, SpecialTokens = ToolCallGrammar.Markers });
        }

        string key = $"chat|{format?.CacheKey}|{forced}|{oneCall}|{strict}|{prompt.StartsInReasoning}|{(callFormat is not null && (forced || strict) ? ToolsKey(callFormat, tools) : "")}";
        return Compile(key, b =>
        {
            var calls = callFormat is not null && (forced || strict) ? ToolCallGrammar.Calls(b, callFormat, tools, afterStartMarker: false, oneCall) : null;
            var body = forced && calls is not null ? calls
                : calls is not null ? GrammarExpr.Choice(format!.AddChatAnswerTo(b), calls)
                : format!.AddChatAnswerTo(b);
            // Gemma 4 may start a call before it closes its thought channel (#703): the reasoning then ends at the end marker or at the
            // call's start marker, whichever comes first.
            GrammarExpr Reasoning(GrammarExpr afterEnd) =>
                calls is not null && _reasoning.EndsAtToolCall && callFormat!.StartMarker is { } start && start != _reasoning.End
                    ? b.UntilAny([(_reasoning.End, afterEnd), (start, ToolCallGrammar.Calls(b, callFormat, tools, afterStartMarker: true, oneCall)!)])
                    : GrammarExpr.Seq(b.Until(_reasoning.End), afterEnd);
            // Templates such as Qwen's write "\n\n" after the end marker; any other blank lets a model that would rather write prose
            // stall before the forced answer (#987: Gemma 4 12B spent 80 blanks of the former JSON whitespace allowance).
            var afterReasoning = GrammarExpr.Seq(GrammarExpr.Repeat(GrammarExpr.Literal("\n"), 0, 2), body);
            if (prompt.StartsInReasoning)
            {
                return Reasoning(afterReasoning);
            }

            if (_reasoningTemplate)
            {
                return GrammarExpr.Choice(body, GrammarExpr.Seq(GrammarExpr.Literal(_reasoning.Start), Reasoning(afterReasoning)));
            }

            return body;
        }, new GrammarConstraintOptions { SpecialTokens = [.. ToolCallGrammar.Markers, .. _reasoning.ControlTokens] });
    }

    private static string ToolsKey(IToolCallFormat format, IReadOnlyList<ToolSpec> tools)
        => format.Name + string.Concat(tools.Select(t => $"|{t.Name}\u0001{t.ParametersJson}"));

    /// <summary>
    /// The constraint for the grammar built by <paramref name="root"/>, bound to the tokenizer. Constraints are cached by
    /// <paramref name="key"/>: a repeated schema or tool set keeps its compiled grammar and its shared token-mask cache.
    /// Invalid formats are request errors.
    /// </summary>
    private GrammarConstraint Compile(string key, Func<GrammarBuilder, GrammarExpr> root, GrammarConstraintOptions? options)
    {
        if (_constraints.TryGetValue(key, out var cached))
        {
            return cached;
        }

        try
        {
            var builder = new GrammarBuilder();
            JsonSchemaCompiler.DefineCommonRules(builder);
            builder.Add("root", root(builder));
            var constraint = new GrammarConstraint(builder.Build("root"), Tokenizer, options);
            if (_constraints.Count >= MaxCachedConstraints)
            {
                _constraints.Clear();
            }

            _constraints[key] = constraint;
            return constraint;
        }
        // InvalidOperationException: a schema value of the wrong JSON kind (e.g. "type": 17) read as another kind.
        catch (Exception e) when (e is FormatException or ArgumentException or NotSupportedException or JsonException or InvalidOperationException)
        {
            throw new EngineException("Invalid structured output format: " + e.Message, "invalid_request");
        }
    }

    /// <summary>Submits <paramref name="n"/> copies of <paramref name="template"/> (distinct seeds when seeded).</summary>
    private ChatRun Start(GenerationRequest template, int n, Func<ChatOutputParser>? parser, CancellationToken cancellationToken)
    {
        n = Math.Max(1, n);
        int maxTokens = template.MaxTokens > 0 ? template.MaxTokens : Options.DefaultMaxTokens;
        var handles = new List<GenerationHandle>(n);
        try
        {
            for (int i = 0; i < n; i++)
            {
                var sampling = template.Sampling.Seed is long s && i > 0 ? template.Sampling with { Seed = s + i } : template.Sampling;
                handles.Add(Engine.Submit(template with { Sampling = sampling, MaxTokens = maxTokens }, cancellationToken));
            }
        }
        catch
        {
            foreach (var h in handles)
            {
                h.Cancel();
            }

            throw;
        }
        return new ChatRun(handles, parser, template.PromptTokens.Length);
    }
}
