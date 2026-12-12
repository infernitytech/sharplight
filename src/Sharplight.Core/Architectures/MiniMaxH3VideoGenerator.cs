using System.Runtime.CompilerServices;
using Sharplight.Audio;
using Sharplight.ImageGeneration;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Tokenizers;
using Sharplight.Video;
using Sharplight.VideoGeneration;
using Sharplight.Vision;

namespace Sharplight.Architectures;

/// <summary>
/// The MiniMax H3 pipeline: a prompt — and, by checkpoint, a first and / or last frame (<c>fl2va</c>) or reference pictures, videos and
/// sound (<c>ref2va</c>) — in, a video with a stereo sound track out (<see cref="VideoClip.Audio"/>). It follows the reference
/// pipeline (diffusers 0.43 <c>modular_pipelines/minimax_h3</c>):
/// <list type="bullet">
/// <item>Keyframes, reference pictures and the labels of reference sound are presented to the text encoder before the prompt
/// (<see cref="MiniMaxH3Presentation"/>; pictures through its vision tower), the prompt verbatim (no template, no special tokens, no
/// padding); the text encoder and the denoiser are built for that length (<see cref="VideoDiffusionGraphs.ContextLengthDimension"/>) and kept until a request needs
/// another.</item>
/// <item>Keyframes and reference pictures / videos are prepared (<see cref="MiniMaxH3Media"/>), encoded by the video VAE, sampled from
/// its posterior, noised to t = 0.999 and given to the denoiser as conditioning rows; reference sound is encoded by the audio VAE (the
/// posterior mean). <see cref="MiniMaxH3Layout"/> places every row.</item>
/// <item>The checkpoints are guidance-distilled: one denoiser evaluation per step, no negative prompt. Video and audio step down their
/// own sigma schedules (<see cref="MiniMaxH3Stepper"/>).</item>
/// <item>The video VAE decodes the latents in chunks and tiles (<see cref="MiniMaxH3VideoVae"/>), the audio VAE each stereo channel.</item>
/// </list>
/// Models whose weights take much of the device hold one stage at a time: the text encoder is released before denoising, the denoiser
/// before decoding. The frames of a reference video are not presented to the text encoder yet (its sound track's label is).
/// </summary>
internal sealed class MiniMaxH3VideoGenerator : IVideoGenerator
{
    /// <summary>The most reference pictures of a request (the released checkpoint's documented limit).</summary>
    public const int MaxReferenceImages = 9;

    /// <summary>The most reference videos of a request.</summary>
    public const int MaxReferenceVideos = 3;

    /// <summary>The most reference audio clips of a request.</summary>
    public const int MaxReferenceAudio = 3;

    /// <summary>The most references of a request.</summary>
    public const int MaxReferences = 12;

    /// <summary>The seed the reference samples every conditioning posterior with, whatever the request's seed.</summary>
    public const long PosteriorSeed = 42;

    private const double HoldOneStageFraction = 0.4;

    private readonly TaskModel _model;
    private readonly ITokenizer _tokenizer;
    private readonly MiniMaxH3VideoVaeHyperParameters _vae;
    private readonly bool _references;
    private readonly float _shift;
    private readonly float _audioShift;
    private readonly int _latentChannels;
    private readonly int _patch;
    private readonly int _audioChannels;
    private readonly int _audioSampleRate;
    private readonly int _audioHop;
    private readonly int[] _audioRates;
    private readonly int _defaultWidth;
    private readonly int _defaultHeight;
    private readonly int _defaultFrames;
    private readonly int _defaultSteps;
    private readonly bool _holdOneStage;
    private readonly Dictionary<string, (string Key, CompiledModel Compiled)> _compiled = new(StringComparer.Ordinal);
    private (string Prompt, float[] Hidden, int[] Tags)? _lastPrompt;
    private bool _disposed;

    /// <summary>Creates the pipeline for a model (the model stays owned by the caller).</summary>
    /// <param name="model">A MiniMax H3 model with its text encoder and both VAEs.</param>
    public MiniMaxH3VideoGenerator(TaskModel model)
    {
        _model = model;
        var description = model.Description;
        _tokenizer = model.CreateTokenizer(ModelComponentRoles.Tokenizer);
        _vae = MiniMaxH3VideoVaeHyperParameters.Read(model.Definition);
        _references = description.ConfigValue(MiniMaxH3Adapter.VariantKey, MiniMaxH3Adapter.FirstLastFrameVariant) == MiniMaxH3Adapter.ReferenceVariant;
        var scheduler = description.Component(ModelComponentRoles.Scheduler);
        _shift = scheduler.ConfigValue(DiffusionConfigKeys.Shift, 12f);
        _audioShift = scheduler.ConfigValue(MiniMaxH3Adapter.AudioShiftKey, 3f);
        var transformer = description.Component(ModelComponentRoles.Transformer);
        _latentChannels = transformer.ConfigValue(DiffusionConfigKeys.LatentChannels, 24);
        _patch = transformer.ConfigValue(DiffusionConfigKeys.PatchSize, 2);
        if (_latentChannels != _vae.LatentChannels)
        {
            throw new InvalidDataException($"The MiniMax H3 transformer denoises {_latentChannels} latent channels; the video VAE has {_vae.LatentChannels}.");
        }

        var audio = description.Component(ModelComponentRoles.AudioVae);
        _audioChannels = audio.ConfigValue(DiffusionConfigKeys.LatentChannels, 32);
        _audioSampleRate = audio.ConfigValue(AudioGenerationGraphs.SampleRateKey, 32000);
        _audioHop = audio.ConfigValue(AudioGenerationGraphs.SamplesPerFrameKey, 800);
        _audioRates = [.. audio.ConfigValue(MiniMaxH3Adapter.AudioVaeRatesKey, "").Split(',', StringSplitOptions.RemoveEmptyEntries)
            .Select(rate => int.Parse(rate, System.Globalization.CultureInfo.InvariantCulture))];
        _defaultWidth = description.ConfigValue(DiffusionConfigKeys.Width, 1376);
        _defaultHeight = description.ConfigValue(DiffusionConfigKeys.Height, 768);
        _defaultFrames = description.ConfigValue(VideoConfigKeys.Frames, 124);
        _defaultSteps = description.ConfigValue(DiffusionConfigKeys.Steps, 8);
        // As VideoDiffusionGenerator: unless the weights take little of the device, hold one stage at a time.
        long weightBytes = model.Definition.Weights.Values.Sum(w => w.ByteSize);
        long deviceBytes = model.Options.Devices.Sum(slot => slot.MemoryLimit ?? slot.Device.GetMemoryInfo().Capacity);
        _holdOneStage = deviceBytes > 0 && weightBytes > deviceBytes * HoldOneStageFraction;
        Metadata = TaskClientMetadata.For(model.Definition);
    }

    /// <inheritdoc/>
    public TaskClientMetadata Metadata { get; }

    /// <inheritdoc/>
    public VideoGenerationDefaults Defaults => new(_defaultWidth, _defaultHeight, _defaultFrames, MiniMaxH3Layout.FramesPerSecond, _defaultSteps, 1f, Samplers.Euler, null);

    /// <inheritdoc/>
    public VideoGenerationCapabilities Capabilities => new()
    {
        SupportsImage = !_references,
        SupportsLastImage = !_references,
        SupportsLastImageAlone = !_references,
        MaxReferences = _references ? MaxReferences : 0,
        MaxReferenceImages = _references ? MaxReferenceImages : 0,
        MaxReferenceVideos = _references ? MaxReferenceVideos : 0,
        MaxReferenceAudio = _references ? MaxReferenceAudio : 0,
        GeneratesAudio = true,
        UsesGuidance = false,
        FixedSampler = true,
        SizeMultiple = SizeMultiple,
        FrameStep = MiniMaxH3Layout.FramesPerChunk,
        FrameBase = MinFrames,
    };

    /// <summary>The short edge reference pictures are encoded at (the released checkpoint's <c>reference_image_short_edge</c>).</summary>
    internal int ReferenceImageShortEdge { get; set; } = 2048;

    /// <summary>The short edge of the canvas a reference video is put on (<c>canvas_short_edge</c>).</summary>
    internal int CanvasShortEdge { get; set; } = 768;

    /// <summary>The area budget of that canvas (<c>canvas_max_pixels</c>).</summary>
    internal long CanvasMaxPixels { get; set; } = 768 * 1344;

    /// <summary>
    /// Tests: explicit noise by stream — <c>audio</c> (rows [2 · T, C]), <c>posterior:i</c> and <c>condition:i</c> (the posterior sample
    /// and the noise augmentation of visual condition i, [C, T, h, w]) — with the value count asked for; <see langword="null"/> results
    /// fall back to the seeded noise. The video's noise is <see cref="VideoGenerationOptions.InitialNoise"/>.
    /// </summary>
    internal Func<string, int, float[]?>? Noise { get; set; }

    /// <summary>
    /// Tests: the intermediate tensors of a run as they are made — <c>context</c> (the text encoder's states [rows, D] in the presentation's
    /// order), <c>condition_rows</c> / <c>audio_condition_rows</c> (the
    /// conditioning rows as the denoiser takes them), <c>prediction:i</c> / <c>audio_prediction:i</c> (evaluation i, noise − data) and <c>latent</c> / <c>audio_latent</c> (the
    /// denoised latents before decoding). The arrays are the run's own; copy what is kept.
    /// </summary>
    internal Action<string, float[]>? Inspect { get; set; }

    // The smallest decodable video: one chunk plus the leading frames (7 latent frames).
    private static int MinFrames => MiniMaxH3Layout.FramesPerChunk + MiniMaxH3Layout.LatentsPerChunk;

    private int SizeMultiple => _vae.SpatialDownscale * _patch;

    /// <inheritdoc/>
    public object? GetService(Type serviceType, object? serviceKey = null)
    {
        ArgumentNullException.ThrowIfNull(serviceType);
        return serviceKey is null && serviceType.IsInstanceOfType(_model) ? _model
            : serviceKey is null && serviceType.IsInstanceOfType(this) ? this
            : null;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Compiles nothing: the text encoder and the denoiser are built for a prompt's length and a request's rows, the VAE graphs for its
    /// sizes, so every graph compiles on the request that needs it.
    /// </remarks>
    public Task PrepareAsync(CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return Task.CompletedTask;
    }

    /// <inheritdoc/>
    public async Task<VideoGenerationResult> GenerateAsync(VideoGenerationRequest request, VideoGenerationOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        VideoGenerationResult? result = null;
        await foreach (var update in GenerateStreamingAsync(request, options, cancellationToken).ConfigureAwait(false))
        {
            result = update.Result ?? result;
        }

        return result ?? throw new InvalidOperationException("Video generation produced no result.");
    }

    /// <inheritdoc/>
    public async IAsyncEnumerable<VideoGenerationUpdate> GenerateStreamingAsync(VideoGenerationRequest request, VideoGenerationOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        ObjectDisposedException.ThrowIf(_disposed, this);
        Validate(request);
        var run = Plan(options ?? VideoGenerationOptions.Default);
        yield return new VideoGenerationUpdate(VideoGenerationPhase.Conditioning, 0, 1);
        var conditioning = await Task.Run(() => Condition(request, run, cancellationToken), cancellationToken).ConfigureAwait(false);
        yield return new VideoGenerationUpdate(VideoGenerationPhase.Conditioning, 1, 1);

        var stepper = new MiniMaxH3Stepper(run.Steps, _shift, _audioShift);
        int latentSize = _latentChannels * run.LatentFrames * run.LatentHeight * run.LatentWidth;
        var latents = !run.InitialNoise.IsEmpty ? run.InitialNoise.Span[..latentSize].ToArray() : LatentNoise.Draw(run.Seed, 0, latentSize);
        var audioLatents = DrawNoise("audio", run.Seed, 1, conditioning.Sequence.AudioRows * _audioChannels);
        int evaluations = stepper.Evaluations;
        for (int index = 0; index < evaluations; index++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int step = index;
            var (prediction, audioPrediction) = await Task.Run(() => Denoise(conditioning, stepper.Timesteps(step), latents, audioLatents, cancellationToken), cancellationToken)
                .ConfigureAwait(false);
            Inspect?.Invoke($"prediction:{step}", prediction);
            Inspect?.Invoke($"audio_prediction:{step}", audioPrediction);
            stepper.Step(index, prediction, latents, audioPrediction, audioLatents);
            yield return new VideoGenerationUpdate(VideoGenerationPhase.Denoising, index + 1, evaluations);
        }

        Inspect?.Invoke("latent", latents);
        Inspect?.Invoke("audio_latent", audioLatents);
        if (_holdOneStage)
        {
            Release(VideoDiffusionGraphs.Denoise);
        }

        var frames = await Task.Run(() => DecodeVideo(run, latents, cancellationToken), cancellationToken).ConfigureAwait(false);
        yield return new VideoGenerationUpdate(VideoGenerationPhase.Decoding, frames.Count, frames.Count, Preview: new VideoClip(frames, run.FramesPerSecond));
        AudioBuffer audio;
        try
        {
            audio = await Task.Run(() => DecodeAudio(audioLatents, run.AudioFrames, cancellationToken), cancellationToken).ConfigureAwait(false);
        }
        catch
        {
            foreach (var frame in frames)
            {
                frame.Dispose();
            }

            throw;
        }

        var result = new VideoGenerationResult(new VideoClip(frames, run.FramesPerSecond) { Audio = audio }, run.Seed);
        yield return new VideoGenerationUpdate(VideoGenerationPhase.Completed, frames.Count, frames.Count, result);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        foreach (var (_, compiled) in _compiled.Values)
        {
            compiled.Dispose();
        }

        _compiled.Clear();
    }

    /// <summary>
    /// The device memory a text-only request at the model's default size and frame count holds at its peak (#2469,
    /// <see cref="MiniMaxH3VideoGeneratorFactory.EstimateFootprint"/>): the text encoder and the denoiser at
    /// <see cref="MiniMaxH3Adapter.DefaultContextLength"/> text rows (prompts are not padded or bounded; 128 tokens hold a prompt of about 90
    /// English words, and the rows weigh little against the video's), the video VAE's decoder at its tile size and the audio VAE's decoder.
    /// All are kept between requests unless the model holds one stage at a time; then the largest stage counts. Keyframes and references add
    /// the VAE encoders and the vision tower (released before the denoiser runs) and rows to the denoiser; not counted. Keep in step with
    /// <see cref="GenerateStreamingAsync"/>.
    /// </summary>
    internal ModelFootprint EstimateFootprint()
    {
        var run = Plan(VideoGenerationOptions.Default);
        int textRows = MiniMaxH3Adapter.DefaultContextLength;
        var tags = Enumerable.Repeat(MiniMaxH3Layout.TextTag, textRows).ToArray();
        var (sequence, _, _) = MiniMaxH3Layout.Build(tags, run.LatentFrames, run.LatentHeight, run.LatentWidth, run.AudioFrames, false, false, []);
        List<(string Role, string Graph, IReadOnlyDictionary<string, long>? Dimensions)> stages =
        [
            (ModelComponentRoles.TextEncoder, VideoDiffusionGraphs.TextEncode, new Dictionary<string, long> { [VideoDiffusionGraphs.ContextLengthDimension] = textRows }),
            (ModelComponentRoles.Transformer, VideoDiffusionGraphs.Denoise, DenoiseDimensions(sequence)),
            (ModelComponentRoles.Vae, VideoDiffusionGraphs.VaeDecodeClip, TileDimensions(run.Width, run.Height)),
            (ModelComponentRoles.AudioVae, MiniMaxH3AudioVaeGraphBuilder.DecodeGraph, null),
        ];
        var sum = new GraphFootprint(_model);
        if (_holdOneStage)
        {
            return sum.Largest(stages.Select(stage => new[] { stage })).Total;
        }

        foreach (var (role, graph, dimensions) in stages)
        {
            sum.Hold(role, graph, dimensions);
        }

        return sum.Total;
    }

    private void Validate(VideoGenerationRequest request)
    {
        string name = _model.Definition.Name;
        if (string.IsNullOrWhiteSpace(request.Prompt))
        {
            throw new ArgumentException($"{name} needs a prompt.", nameof(request));
        }

        if (_references && (request.Image is not null || request.LastImage is not null))
        {
            throw new NotSupportedException($"{name} is the reference checkpoint: it takes VideoGenerationRequest.References, not a first or last frame "
                + "(those need the first / last frame checkpoint).");
        }

        var references = request.References;
        if (!_references && references.Count > 0)
        {
            throw new NotSupportedException($"{name} is the first / last frame checkpoint: it does not take reference media (that needs the reference checkpoint).");
        }

        foreach (var (kind, limit) in (ReadOnlySpan<(VideoReferenceKind, int)>)[(VideoReferenceKind.Image, MaxReferenceImages),
            (VideoReferenceKind.Video, MaxReferenceVideos), (VideoReferenceKind.Audio, MaxReferenceAudio)])
        {
            int count = references.Count(reference => reference.Kind == kind);
            if (count > limit)
            {
                throw new ArgumentException($"{name} takes at most {limit} {kind.ToString().ToLowerInvariant()} references, not {count}.", nameof(request));
            }
        }

        if (references.Count > MaxReferences)
        {
            throw new ArgumentException($"{name} takes at most {MaxReferences} references, not {references.Count}.", nameof(request));
        }

        if (references.Count > 0 && references.All(reference => reference.Kind == VideoReferenceKind.Audio))
        {
            throw new ArgumentException($"{name} needs a picture or a video beside reference audio.", nameof(request));
        }
    }

    private MiniMaxH3Run Plan(VideoGenerationOptions options)
    {
        if (options.Sampler is { } sampler && !string.Equals(sampler, Samplers.Euler, StringComparison.OrdinalIgnoreCase))
        {
            throw new NotSupportedException($"{_model.Definition.Name} samples with its own two-schedule Euler steps; the sampler '{sampler}' does not apply.");
        }

        int multiple = SizeMultiple;
        int width = Math.Max(multiple, (options.Width ?? _defaultWidth) / multiple * multiple);
        int height = Math.Max(multiple, (options.Height ?? _defaultHeight) / multiple * multiple);
        int requested = options.Frames ?? _defaultFrames;
        ArgumentOutOfRangeException.ThrowIfLessThan(requested, 1, nameof(options));
        // 5 frames (2 latent frames) cannot be decoded: the smallest video is one chunk after the leading frames.
        int frames = MiniMaxH3Layout.AlignFrames(Math.Max(requested, MinFrames));
        int steps = options.Steps ?? _defaultSteps;
        ArgumentOutOfRangeException.ThrowIfLessThan(steps, 2, nameof(options));
        int latentFrames = MiniMaxH3Layout.LatentFrames(frames);
        int latentHeight = height / _vae.SpatialDownscale;
        int latentWidth = width / _vae.SpatialDownscale;
        int noiseSize = _latentChannels * latentFrames * latentHeight * latentWidth;
        if (!options.InitialNoise.IsEmpty && options.InitialNoise.Length < noiseSize)
        {
            throw new ArgumentException($"InitialNoise has {options.InitialNoise.Length} values; the latent video needs {noiseSize}.", nameof(options));
        }

        return new MiniMaxH3Run
        {
            Width = width,
            Height = height,
            Frames = frames,
            FramesPerSecond = options.FramesPerSecond ?? MiniMaxH3Layout.FramesPerSecond,
            LatentFrames = latentFrames,
            LatentHeight = latentHeight,
            LatentWidth = latentWidth,
            AudioFrames = MiniMaxH3Layout.AudioFrames(frames),
            Steps = steps,
            Seed = options.Seed ?? Random.Shared.NextInt64(1L << 53),
            InitialNoise = options.InitialNoise,
        };
    }

    /// <summary>The request's text states, conditioning rows and row layout. The encoders are released afterwards when the model holds one stage at a time.</summary>
    private MiniMaxH3Conditioning Condition(VideoGenerationRequest request, MiniMaxH3Run run, CancellationToken cancellationToken)
    {
        // 1. The media as the encoders take them: keyframes on the canvas (the first one stretched, a second one cover-cropped),
        // reference pictures at their own short edge.
        var pictures = new List<(byte[] Rgb, int Width, int Height)>();
        if (request.Image is not null)
        {
            pictures.Add((MiniMaxH3Media.Stretch(request.Image, run.Width, run.Height), run.Width, run.Height));
        }

        if (request.LastImage is not null)
        {
            pictures.Add((request.Image is null
                ? MiniMaxH3Media.Stretch(request.LastImage, run.Width, run.Height)
                : MiniMaxH3Media.CoverCrop(request.LastImage, run.Width, run.Height), run.Width, run.Height));
        }

        int keyframes = pictures.Count;
        var presented = pictures.Select(Presented).ToList();
        var videos = new List<VideoClip>();
        foreach (var reference in request.References)
        {
            switch (reference.Kind)
            {
                case VideoReferenceKind.Image:
                    var image = reference.Image!;
                    var (height, width) = MiniMaxH3Media.ReferenceImageSize(image.Width, image.Height, SizeMultiple, ReferenceImageShortEdge);
                    pictures.Add((MiniMaxH3Media.Stretch(image, width, height), width, height));
                    presented.Add(Presented(pictures[^1]));
                    break;
                case VideoReferenceKind.Video:
                    // The clip as diffusers' before_encoder.py normalizes it (24 fps, cut to the generated length, on the canvas of
                    // its own aspect ratio): its frames are presented (sound label first when it has a track) and VAE-encoded.
                    var source = reference.Video!;
                    videos.Add(NormalizeClip(source, run.Frames));
                    presented.Add(MiniMaxH3PresentedReference.OfVideo(videos[^1], source.Audio is not null));
                    break;
                default:
                    // A sound clip is announced by its label.
                    presented.Add(MiniMaxH3PresentedReference.OfAudio());
                    break;
            }
        }

        // 2. The text encoder's states of the presentation: the pictures, videos and sound labels, then the prompt.
        var (hidden, tags) = EncodeText(request.Prompt, presented, cancellationToken);
        Inspect?.Invoke("context", hidden);
        int textWidth = hidden.Length / tags.Length;

        // 3. The conditioning rows, in the layout's order: keyframes, then the references in request order.
        var conditionRows = new List<float>();
        var audioRows = new List<float>();
        var blocks = new List<MiniMaxH3Reference>();
        int visual = 0;
        for (; visual < keyframes; visual++)
        {
            conditionRows.AddRange(EncodePicture(pictures[visual].Rgb, run.Width, run.Height, run.Seed, visual, cancellationToken));
        }

        int picture = keyframes;
        int video = 0;
        double seconds = (double)run.Frames / MiniMaxH3Layout.FramesPerSecond;
        int s = _vae.SpatialDownscale;
        foreach (var reference in request.References)
        {
            cancellationToken.ThrowIfCancellationRequested();
            switch (reference.Kind)
            {
                case VideoReferenceKind.Image:
                    var (rgb, pictureWidth, pictureHeight) = pictures[picture++];
                    conditionRows.AddRange(EncodePicture(rgb, pictureWidth, pictureHeight, run.Seed, visual++, cancellationToken));
                    blocks.Add(new MiniMaxH3Reference(MiniMaxH3ReferenceKind.Image, 1, pictureHeight / s, pictureWidth / s, 0));
                    break;
                case VideoReferenceKind.Video:
                    var clip = videos[video++];
                    var (rows, latentFrames) = EncodeClip(clip, run.Seed, visual++, cancellationToken);
                    conditionRows.AddRange(rows);
                    var soundtrack = reference.Video!.Audio;
                    int soundLatents = soundtrack is null ? 0 : EncodeSound(soundtrack, seconds, audioRows, cancellationToken);
                    blocks.Add(new MiniMaxH3Reference(MiniMaxH3ReferenceKind.Video, latentFrames, clip.Height / s, clip.Width / s, soundLatents));
                    break;
                default:
                    blocks.Add(new MiniMaxH3Reference(MiniMaxH3ReferenceKind.Audio, 0, 0, 0, EncodeSound(reference.Audio!, seconds, audioRows, cancellationToken)));
                    break;
            }
        }

        // The VAE encoders are shaped by this request's media; the next request compiles its own.
        Release(VideoDiffusionGraphs.VaeEncodeFrame);
        Release(VideoDiffusionGraphs.VaeEncodeClip);
        Release(MiniMaxH3AudioVaeGraphBuilder.EncodeGraph);

        var (sequence, positions, textOrder) = MiniMaxH3Layout.Build(tags, run.LatentFrames, run.LatentHeight, run.LatentWidth, run.AudioFrames,
            request.Image is not null, request.LastImage is not null, blocks);
        int patchWidth = _latentChannels * _patch * _patch;
        if (conditionRows.Count != sequence.ConditionRows * patchWidth || audioRows.Count != sequence.AudioConditionRows * _audioChannels)
        {
            throw new InvalidOperationException($"The layout has {sequence.ConditionRows} conditioning video rows and {sequence.AudioConditionRows} conditioning audio rows; "
                + $"the encoded media gave {conditionRows.Count / patchWidth} and {audioRows.Count / _audioChannels}.");
        }

        var context = new float[hidden.Length];
        for (int row = 0; row < textOrder.Length; row++)
        {
            hidden.AsSpan(textOrder[row] * textWidth, textWidth).CopyTo(context.AsSpan(row * textWidth));
        }

        var conditioning = new MiniMaxH3Conditioning(sequence, positions, context, [.. conditionRows], [.. audioRows]);
        Inspect?.Invoke("condition_rows", conditioning.ConditionRows);
        Inspect?.Invoke("audio_condition_rows", conditioning.AudioConditionRows);
        return conditioning;
    }

    private static MiniMaxH3PresentedReference Presented((byte[] Rgb, int Width, int Height) picture)
        => MiniMaxH3PresentedReference.OfPicture(new RgbImage(picture.Width, picture.Height, picture.Rgb));

    /// <summary>
    /// The text encoder's states [rows, D] of a presentation (<see cref="MiniMaxH3Presentation"/>: pictures through the encoder's vision
    /// tower, sound labels, the prompt verbatim) and every row's modality tag. A prompt alone is reused when it is the previous request's.
    /// Models that hold one stage at a time release the denoiser and the decoders before and the encoder after.
    /// </summary>
    private (float[] Hidden, int[] Tags) EncodeText(string prompt, List<MiniMaxH3PresentedReference> presented, CancellationToken cancellationToken)
    {
        if (presented.Count == 0 && _lastPrompt is { } last && last.Prompt == prompt)
        {
            return (last.Hidden, last.Tags);
        }

        if (_holdOneStage)
        {
            Release(VideoDiffusionGraphs.Denoise);
            Release(VideoDiffusionGraphs.VaeDecodeClip);
            Release(MiniMaxH3AudioVaeGraphBuilder.DecodeGraph);
        }

        MiniMaxH3PresentationRows rows;
        if (presented.Any(reference => reference.Picture is not null || reference.Video is not null))
        {
            // The tower runs once per request and makes room for the language model afterwards. It computes f32-accurate products
            // (#2557): with its bf16 weights' inputs rounded to f16 a few picture rows move by up to 20 % (a 2048² picture), and one of
            // them grows into a massive-activation row of the text encoder that f32 arithmetic does not produce (+8 % tower time).
            using var tower = MiniMaxH3Presentation.CreateEncoder(_model.Definition,
                _model.CompileComponentFullPrecision(ModelComponentRoles.TextEncoder, WellKnown.VisionEncodeGraph,
                    MiniMaxH3Presentation.TowerBounds(_model.Definition, presented), cancellationToken));
            rows = MiniMaxH3Presentation.Build(_model.Definition, _tokenizer, prompt, presented, tower);
        }
        else
        {
            rows = MiniMaxH3Presentation.Build(_model.Definition, _tokenizer, prompt, presented, null);
        }

        if (rows.Rows == 0)
        {
            throw new ArgumentException("The prompt has no tokens.", nameof(prompt));
        }

        var encoder = Compiled(ModelComponentRoles.TextEncoder, VideoDiffusionGraphs.TextEncode,
            new Dictionary<string, long> { [VideoDiffusionGraphs.ContextLengthDimension] = rows.Rows }, cancellationToken);
        encoder.SetInput<int>(Input(encoder, VideoDiffusionGraphs.Tokens), rows.Tokens);
        if (rows.Positions is not null)
        {
            // An encoder with its vision tower takes image rows: M-RoPE positions, the tower's rows and their mask.
            encoder.SetInput<int>(Input(encoder, "positions"), rows.Positions);
            encoder.SetInput<float>(Input(encoder, "embeddings"), rows.Embeddings!);
            encoder.SetInput<float>(Input(encoder, "embedding_mask"), rows.Mask!);
        }

        float[] hidden = RunFor(encoder, VideoDiffusionGraphs.Hidden);
        if (_holdOneStage)
        {
            Release(VideoDiffusionGraphs.TextEncode);
        }

        if (presented.Count == 0)
        {
            _lastPrompt = (prompt, hidden, rows.Tags);
        }

        return (hidden, rows.Tags);
    }

    /// <summary>The conditioning rows of one picture (packed 8-bit RGB at an encodable size).</summary>
    private float[] EncodePicture(byte[] rgb, int width, int height, long seed, int index, CancellationToken cancellationToken)
    {
        var pixels = new float[3 * width * height];
        MiniMaxH3Media.WriteFrame(rgb, pixels, 0, 1, width * height);
        return EncodeVisual(pixels, 1, width, height, seed, index, cancellationToken).Rows;
    }

    /// <summary>
    /// A reference video as diffusers' <c>_normalize_video_condition</c> gives it: on the model's frame rate (whole frames dropped or
    /// repeated), cut to the generated length, each frame stretched onto the canvas of the clip's own aspect ratio.
    /// </summary>
    private VideoClip NormalizeClip(VideoClip clip, int limit)
    {
        var (height, width) = MiniMaxH3Media.CanvasSize(clip.Width, clip.Height, SizeMultiple, CanvasShortEdge, CanvasMaxPixels);
        int[] source = MiniMaxH3Media.ResampleFrames(clip.Frames.Count, clip.FramesPerSecond, MiniMaxH3Layout.FramesPerSecond, limit);
        var frames = new RgbImage[source.Length];
        for (int frame = 0; frame < frames.Length; frame++)
        {
            // A repeated source frame shares its stretched pixels.
            frames[frame] = frame > 0 && source[frame] == source[frame - 1]
                ? frames[frame - 1]
                : new RgbImage(width, height, MiniMaxH3Media.Stretch(clip.Frames[source[frame]], width, height));
        }

        return new VideoClip(frames, MiniMaxH3Layout.FramesPerSecond);
    }

    /// <summary>
    /// The conditioning rows of a normalized reference video (<see cref="NormalizeClip"/>): its first 17 · n + 5 frames (so the VAE
    /// encodes without padding unless the clip is shorter than one chunk).
    /// </summary>
    private (float[] Rows, int LatentFrames) EncodeClip(VideoClip clip, long seed, int index, CancellationToken cancellationToken)
    {
        int count = clip.Frames.Count;
        int snapped = (Math.Max(1, (count - MiniMaxH3Layout.LatentsPerChunk) / MiniMaxH3Layout.FramesPerChunk) * MiniMaxH3Layout.FramesPerChunk)
            + MiniMaxH3Layout.LatentsPerChunk;
        int frames = Math.Min(count, snapped);
        int width = clip.Width;
        int height = clip.Height;
        int plane = width * height;
        var pixels = new float[3 * frames * plane];
        for (int frame = 0; frame < frames; frame++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            MiniMaxH3Media.WriteFrame(clip.Frames[frame].Rgb.Span, pixels, frame, frames, plane);
        }

        return EncodeVisual(pixels, frames, width, height, seed, index, cancellationToken);
    }

    /// <summary>
    /// Pixels [3, F, H, W] in [0, 1] as conditioning rows: encoded, sampled from the posterior (the reference's fixed seed, rounded to
    /// f16, normalized), noised to the augmentation level, cut into the transformer's patches.
    /// </summary>
    private (float[] Rows, int LatentFrames) EncodeVisual(float[] pixels, int frames, int width, int height, long seed, int index, CancellationToken cancellationToken)
    {
        string graph = frames == 1 ? VideoDiffusionGraphs.VaeEncodeFrame : VideoDiffusionGraphs.VaeEncodeClip;
        var encoder = Compiled(ModelComponentRoles.Vae, graph, TileDimensions(width, height), cancellationToken);
        var moments = MiniMaxH3VideoVae.Encode(_vae, pixels, frames, height, width, (tile, count, _, _) =>
        {
            cancellationToken.ThrowIfCancellationRequested();
            encoder.SetInput<float>(Input(encoder, count == 1 ? VideoDiffusionGraphs.Image : VideoDiffusionGraphs.Frames), tile);
            return RunFor(encoder, VideoDiffusionGraphs.Moments);
        });
        int s = _vae.SpatialDownscale;
        int latentHeight = height / s;
        int latentWidth = width / s;
        int size = moments.Length / 2;
        int latentFrames = size / (_latentChannels * latentHeight * latentWidth);
        var latent = MiniMaxH3VideoVae.Condition(_vae, moments, Noise?.Invoke($"posterior:{index}", size) ?? LatentNoise.Draw(PosteriorSeed, 0, size));
        MiniMaxH3Stepper.NoiseCondition(latent, DrawNoise($"condition:{index}", seed, 2 + index, size));
        return (MiniMaxH3VideoVae.ConditionRows(latent, _latentChannels, latentFrames, latentHeight, latentWidth, _patch), latentFrames);
    }

    /// <summary>Appends the conditioning rows of reference sound (channel-major: the left channel's latents, then the right's); returns the latents per channel.</summary>
    private int EncodeSound(AudioBuffer audio, double seconds, List<float> rows, CancellationToken cancellationToken)
    {
        var (channels, latents) = MiniMaxH3Media.StereoChannels(audio, _audioSampleRate, seconds, _audioHop);
        var encoder = Compiled(ModelComponentRoles.AudioVae, MiniMaxH3AudioVaeGraphBuilder.EncodeGraph, null, cancellationToken);
        int[] spans = MiniMaxH3AudioVaeGraphBuilder.Spans(latents);
        var encoded = new float[latents * _audioChannels];
        foreach (float[] channel in channels)
        {
            cancellationToken.ThrowIfCancellationRequested();
            encoder.SetInput<float>(Input(encoder, MiniMaxH3AudioVaeGraphBuilder.AudioInput), channel);
            encoder.SetInput<int>(Input(encoder, MiniMaxH3AudioVaeGraphBuilder.SpansInput), spans);
            var parameters = new RunParameters();
            parameters.Symbols[WellKnown.TokenSymbol] = latents;
            encoder.Run(parameters);
            encoder.GetOutput<float>(MiniMaxH3AudioVaeGraphBuilder.LatentInput, encoded);
            rows.AddRange(encoded);
        }

        return latents;
    }

    /// <summary>One denoiser evaluation: the video prediction [C, T, h, w] and the audio prediction [2 · T, C], both noise − data.</summary>
    private (float[] Video, float[] Audio) Denoise(MiniMaxH3Conditioning conditioning, float[] timesteps, float[] latents, float[] audioLatents,
        CancellationToken cancellationToken)
    {
        var sequence = conditioning.Sequence;
        var transformer = Compiled(ModelComponentRoles.Transformer, VideoDiffusionGraphs.Denoise, DenoiseDimensions(sequence), cancellationToken);
        transformer.SetInput<float>(Input(transformer, VideoDiffusionGraphs.Latent), latents);
        transformer.SetInput<float>(Input(transformer, VideoDiffusionGraphs.AudioLatent), audioLatents);
        transformer.SetInput<float>(Input(transformer, VideoDiffusionGraphs.Context), conditioning.Context);
        transformer.SetInput<float>(Input(transformer, VideoDiffusionGraphs.Timestep), timesteps);
        transformer.SetInput<float>(Input(transformer, VideoDiffusionGraphs.Positions), conditioning.Positions);
        if (sequence.ConditionRows > 0)
        {
            transformer.SetInput<float>(Input(transformer, VideoDiffusionGraphs.ConditionRows), conditioning.ConditionRows);
        }

        if (sequence.AudioConditionRows > 0)
        {
            transformer.SetInput<float>(Input(transformer, VideoDiffusionGraphs.AudioConditionRows), conditioning.AudioConditionRows);
        }

        transformer.Run(new RunParameters());
        var video = new float[latents.Length];
        transformer.GetOutput<float>(VideoDiffusionGraphs.Prediction, video);
        var audio = new float[audioLatents.Length];
        transformer.GetOutput<float>(VideoDiffusionGraphs.AudioPrediction, audio);
        return (video, audio);
    }

    /// <summary>The dimensions the denoiser is built with for a request's rows.</summary>
    private Dictionary<string, long> DenoiseDimensions(MiniMaxH3Sequence sequence) => new()
    {
        [VideoDiffusionGraphs.FramesDimension] = sequence.Frames,
        [VideoDiffusionGraphs.Height] = sequence.LatentHeight * _vae.SpatialDownscale,
        [VideoDiffusionGraphs.Width] = sequence.LatentWidth * _vae.SpatialDownscale,
        [VideoDiffusionGraphs.ContextLengthDimension] = sequence.TextRows,
        [VideoDiffusionGraphs.VisionRowsDimension] = sequence.VisionRows,
        [VideoDiffusionGraphs.ConditionRowsDimension] = sequence.ConditionRows,
        [VideoDiffusionGraphs.AudioRowsDimension] = sequence.AudioRows,
        [VideoDiffusionGraphs.AudioConditionRowsDimension] = sequence.AudioConditionRows,
    };

    private List<RgbImage> DecodeVideo(MiniMaxH3Run run, float[] latents, CancellationToken cancellationToken)
    {
        var decoder = Compiled(ModelComponentRoles.Vae, VideoDiffusionGraphs.VaeDecodeClip, TileDimensions(run.Width, run.Height), cancellationToken);
        var pixels = MiniMaxH3VideoVae.Decode(_vae, latents, run.LatentFrames, run.LatentHeight, run.LatentWidth, (tile, _, _, _) =>
        {
            cancellationToken.ThrowIfCancellationRequested();
            decoder.SetInput<float>(Input(decoder, VideoDiffusionGraphs.Latent), tile);
            return RunFor(decoder, VideoDiffusionGraphs.Frames);
        });
        if (_holdOneStage)
        {
            Release(VideoDiffusionGraphs.VaeDecodeClip);
        }

        int frameValues = 3 * run.Width * run.Height;
        var frames = new List<RgbImage>(pixels.Length / frameValues);
        for (int f = 0; f < pixels.Length / frameValues; f++)
        {
            frames.Add(RgbImage.FromPlanar(pixels.AsSpan(f * frameValues, frameValues), run.Width, run.Height, 0f, 1f, _model.BufferPool));
        }

        return frames;
    }

    /// <summary>The stereo sound of the audio rows [2 · T, C] (channel-major), interleaved.</summary>
    private AudioBuffer DecodeAudio(float[] audioLatents, int latents, CancellationToken cancellationToken)
    {
        var decoder = Compiled(ModelComponentRoles.AudioVae, MiniMaxH3AudioVaeGraphBuilder.DecodeGraph, null, cancellationToken);
        int[] edges = BigVganBlocks.Edges(latents, _audioRates);
        int samples = latents * _audioHop;
        const int Channels = 2;
        var interleaved = new float[samples * Channels];
        var channel = new float[samples];
        for (int c = 0; c < Channels; c++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            decoder.SetInput<float>(Input(decoder, MiniMaxH3AudioVaeGraphBuilder.LatentInput), audioLatents.AsSpan(c * latents * _audioChannels, latents * _audioChannels).ToArray());
            decoder.SetInput<int>(Input(decoder, MiniMaxH3AudioVaeGraphBuilder.EdgesInput), edges);
            var parameters = new RunParameters();
            parameters.Symbols[WellKnown.TokenSymbol] = latents;
            decoder.Run(parameters);
            decoder.GetOutput<float>(MiniMaxH3AudioVaeGraphBuilder.AudioOutput, channel);
            for (int i = 0; i < samples; i++)
            {
                interleaved[(i * Channels) + c] = Math.Clamp(channel[i], -1f, 1f);
            }
        }

        if (_holdOneStage)
        {
            Release(MiniMaxH3AudioVaeGraphBuilder.DecodeGraph);
        }

        return new AudioBuffer(interleaved, _audioSampleRate, Channels);
    }

    private float[] DrawNoise(string name, long seed, long stream, int count)
    {
        var noise = Noise?.Invoke(name, count) ?? LatentNoise.Draw(seed, stream, count);
        return noise.Length == count ? noise : throw new ArgumentException($"The {name} noise has {noise.Length} values; {count} are needed.");
    }

    // One spatial tile per VAE graph: the frame up to the tile size.
    private Dictionary<string, long> TileDimensions(int width, int height) => new()
    {
        [VideoDiffusionGraphs.Height] = MiniMaxH3VideoVae.TileLength(_vae, height),
        [VideoDiffusionGraphs.Width] = MiniMaxH3VideoVae.TileLength(_vae, width),
    };

    private static float[] RunFor(CompiledModel compiled, string output)
    {
        var parameters = new RunParameters();
        compiled.Run(parameters);
        var result = new float[compiled.OutputShape(output, parameters).Aggregate(1L, (a, b) => a * b)];
        compiled.GetOutput<float>(output, result);
        return result;
    }

    /// <summary>The graph compiled for these dimensions; one compilation per graph is kept, another size replaces it.</summary>
    private CompiledModel Compiled(string role, string graph, Dictionary<string, long>? dimensions, CancellationToken cancellationToken)
    {
        string key = dimensions is null ? "" : string.Join(',', dimensions.OrderBy(d => d.Key, StringComparer.Ordinal).Select(d => $"{d.Key}={d.Value}"));
        if (_compiled.TryGetValue(graph, out var entry))
        {
            if (entry.Key == key)
            {
                return entry.Compiled;
            }

            Release(graph);
        }

        var compiled = _model.CompileComponent(role, graph, null, dimensions, cancellationToken);
        _compiled[graph] = (key, compiled);
        return compiled;
    }

    private void Release(string graph)
    {
        if (_compiled.Remove(graph, out var entry))
        {
            entry.Compiled.Dispose();
        }
    }

    private static Graph.Value Input(CompiledModel model, string name) => model.Graph.Inputs.Single(i => i.Name == name);
}
