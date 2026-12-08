using System.Net;
using System.Runtime.CompilerServices;
using System.Text.RegularExpressions;
using Sharplight.ImageGeneration;
using Sharplight.Images;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Tokenizers;
using Sharplight.Video;
using Sharplight.Vision;

namespace Sharplight.VideoGeneration;

/// <summary>
/// The built-in video diffusion pipeline: runs any video-generation model whose description follows <see cref="VideoDiffusionGraphs"/>
/// (a masked text encoder, a video transformer, a causal VAE decoder streamed over latent frames, tokenizer and flow scheduler
/// components). The prompt and the negative prompt are encoded once (the padding rows of the conditioning zeroed, as the Wan
/// pipelines do); the seeded noise (or <see cref="VideoGenerationOptions.InitialNoise"/>) is denoised by the sampler with
/// classifier-free guidance on the host (the conditional and the unconditional run one after the other), then decoded latent frame
/// by latent frame, the causal convolutions' caches carried from chunk to chunk. Image-to-video with first-frame conditioning (Wan
/// 2.2 TI2V) encodes the start image as the first latent frame, which replaces that frame in every model input and in the result,
/// with timestep 0 for its tokens. Image-to-video by channel concatenation (Wan 2.2 I2V-A14B, Wan 2.1 I2V / FLF2V) appends a frame mask
/// and the encoded start-image video (with the last image as its last frame for FLF2V) to every transformer input; models with an
/// image encoder (Wan 2.1) also condition the cross-attention on its states of the start (and last) image. Image-to-video by latent
/// concatenation (CogVideoX I2V) appends the encoded start image as latent frame 0, zero frames after it. Denoisers with temporal patches
/// (CogVideoX 1.5) run on the latent frames rounded up to whole patches; the leading extra frames are dropped before decoding. Graphs are
/// compiled on first use, per size.
/// </summary>
internal sealed partial class VideoDiffusionGenerator : IVideoGenerator
{
    /// <summary>Weights above this fraction of the device memory make the generator hold one stage at a time.</summary>
    private const double HoldOneStageFraction = 0.4;

    private readonly TaskModel _model;
    private readonly ITokenizer _tokenizer;
    private readonly NoiseSchedule _schedule;
    private readonly int _contextLength;
    private readonly int _latentChannels;
    private readonly int _spatialDownscale;
    private readonly int _temporalDownscale;
    private readonly int _patchSize;
    private readonly bool _tokenTimesteps;
    private readonly bool _firstFrameConditioning;
    private readonly int _conditionChannels;
    private readonly bool _imageLatentConcat;
    private readonly int _temporalPatch;
    private readonly bool _imageEncoder;
    private readonly string? _promptTemplate;
    private readonly int _promptPrefix;
    private readonly ITokenizer? _secondTokenizer;
    private readonly int _secondContextLength;
    private readonly bool _embeddedGuidance;
    private readonly int _tileFrames;
    private readonly int _decodeChunkFrames;
    private readonly int _tileStride;
    private readonly int _spatialTile;
    private readonly int _spatialTileStride;
    private readonly int _spatialTileWidth;
    private readonly int _spatialTileStrideWidth;
    private readonly double _decodeBytesPerPixel;
    private readonly bool _defaultDynamicGuidance;
    private readonly bool _lastFrameConditioning;
    private readonly int _defaultWidth;
    private readonly int _defaultHeight;
    private readonly int _defaultFrames;
    private readonly double _framesPerSecond;
    private readonly int _defaultSteps;
    private readonly float _defaultGuidance;
    private readonly float _defaultGuidance2;
    private readonly double? _boundaryTimestep;
    private readonly string? _defaultNegative;
    private readonly float[] _rgbFactors;
    private readonly float[] _laterFrameRgbFactors;
    private readonly bool _holdOneStage;
    private readonly bool _wholeVideoDecoder;
    private readonly Dictionary<string, CompiledModel> _compiled = new(StringComparer.Ordinal);
    private (string Prompt, string? Negative, bool Guided, PromptRow[] Rows)? _lastConditioning;
    private bool _disposed;

    /// <summary>Creates the pipeline for a model (the model stays owned by the caller).</summary>
    /// <param name="model">A video-generation model following <see cref="VideoDiffusionGraphs"/>.</param>
    public VideoDiffusionGenerator(TaskModel model)
        : this(model, null)
    {
    }

    /// <summary>Creates the pipeline with other latent preview factors than the VAE component's (tests: tiny VAEs have none).</summary>
    internal VideoDiffusionGenerator(TaskModel model, float[]? rgbFactors)
    {
        _model = model;
        var description = model.Description;
        _tokenizer = model.CreateTokenizer(ModelComponentRoles.Tokenizer);
        _schedule = NoiseSchedule.FromComponent(description.Component(ModelComponentRoles.Scheduler));
        var textEncoder = description.Component(ModelComponentRoles.TextEncoder);
        _contextLength = textEncoder.ConfigValue(DiffusionConfigKeys.ContextLength, 512);
        _promptPrefix = textEncoder.ConfigValue(VideoConfigKeys.PromptPrefixTokens, 0);
        _promptTemplate = textEncoder.Config.TryGetValue(VideoConfigKeys.PromptTemplate, out var template) ? template.GetString() : null;
        if (description.TryGetComponent(DiffusionGraphs.SecondTextEncoderRole, out var secondEncoder))
        {
            _secondTokenizer = model.CreateTokenizer(DiffusionGraphs.SecondTokenizerRole);
            _secondContextLength = secondEncoder.ConfigValue(DiffusionConfigKeys.ContextLength, 77);
        }

        _embeddedGuidance = description.ConfigValue(VideoConfigKeys.EmbeddedGuidance, false);
        var transformer = description.Component(ModelComponentRoles.Transformer);
        _patchSize = transformer.ConfigValue(DiffusionConfigKeys.PatchSize, 2);
        _tokenTimesteps = transformer.ConfigValue(VideoConfigKeys.TokenTimesteps, false);
        _temporalPatch = Math.Max(1, transformer.ConfigValue(VideoConfigKeys.TemporalPatchSize, 1));
        var vae = description.Component(ModelComponentRoles.Vae);
        _latentChannels = vae.ConfigValue(DiffusionConfigKeys.LatentChannels, 16);
        _spatialDownscale = vae.ConfigValue(DiffusionConfigKeys.Downscale, 8);
        _temporalDownscale = vae.ConfigValue(VideoConfigKeys.TemporalDownscale, 4);
        _rgbFactors = rgbFactors ?? (vae.Config.TryGetValue(DiffusionConfigKeys.LatentRgbFactors, out var factors)
            ? [.. factors.EnumerateArray().Select(f => f.GetSingle())]
            : []);
        // A caller's own factors cover every latent frame; the VAE's later-frame map belongs to its own first-frame map.
        _laterFrameRgbFactors = rgbFactors is null && vae.Config.TryGetValue(VideoConfigKeys.LaterFrameRgbFactors, out var later)
            ? [.. later.EnumerateArray().Select(f => f.GetSingle())]
            : _rgbFactors;
        _wholeVideoDecoder = vae.Graphs.Contains(VideoDiffusionGraphs.VaeDecode);
        _tileFrames = vae.ConfigValue(VideoConfigKeys.DecodeTileFrames, 0);
        _decodeChunkFrames = Math.Max(1, vae.ConfigValue(VideoConfigKeys.DecodeChunkFrames, 1));
        _tileStride = vae.ConfigValue(VideoConfigKeys.DecodeTileStride, 0);
        _spatialTile = vae.ConfigValue(VideoConfigKeys.DecodeSpatialTile, 0);
        _spatialTileStride = vae.ConfigValue(VideoConfigKeys.DecodeSpatialTileStride, 0);
        _spatialTileWidth = vae.ConfigValue(VideoConfigKeys.DecodeSpatialTileWidth, _spatialTile);
        _spatialTileStrideWidth = vae.ConfigValue(VideoConfigKeys.DecodeSpatialTileStrideWidth, _spatialTileStride);
        _decodeBytesPerPixel = vae.ConfigValue(VideoConfigKeys.DecodeBytesPerPixel, 0.0);
        _defaultDynamicGuidance = description.ConfigValue(VideoConfigKeys.DynamicGuidance, false);
        _firstFrameConditioning = description.ConfigValue(VideoConfigKeys.FirstFrameConditioning, false) && vae.Graphs.Contains(VideoDiffusionGraphs.VaeEncode);
        // A transformer that takes more channels than the VAE gives is conditioned on a concatenated mask and the encoded video of the
        // start image followed by blank frames (Wan 2.2 I2V-A14B: 16 + 4 + 16 channels).
        int transformerChannels = transformer.ConfigValue(DiffusionConfigKeys.LatentChannels, 16);
        _conditionChannels = vae.Graphs.Contains(VideoDiffusionGraphs.VaeEncodeNext) ? Math.Max(0, transformerChannels - vae.ConfigValue(DiffusionConfigKeys.LatentChannels, 16)) : 0;
        _imageLatentConcat = description.ConfigValue(VideoConfigKeys.ImageLatentConcat, false) && vae.Graphs.Contains(VideoDiffusionGraphs.VaeEncode);
        _imageEncoder = description.TryGetComponent(ModelComponentRoles.VisionEncoder, out var vision) && vision.Graphs.Contains(VideoDiffusionGraphs.ImageEncode);
        _lastFrameConditioning = description.ConfigValue(VideoConfigKeys.LastFrameConditioning, false);
        _defaultWidth = description.ConfigValue(DiffusionConfigKeys.Width, 832);
        _defaultHeight = description.ConfigValue(DiffusionConfigKeys.Height, 480);
        _defaultFrames = description.ConfigValue(VideoConfigKeys.Frames, 81);
        _framesPerSecond = description.ConfigValue(VideoConfigKeys.FramesPerSecond, 16.0);
        _defaultSteps = description.ConfigValue(DiffusionConfigKeys.Steps, 50);
        _defaultGuidance = description.ConfigValue(DiffusionConfigKeys.GuidanceScale, 5f);
        _defaultGuidance2 = description.ConfigValue(VideoConfigKeys.GuidanceScale2, _defaultGuidance);
        _boundaryTimestep = description.TryGetComponent(VideoDiffusionGraphs.SecondTransformerRole, out _)
            ? description.ConfigValue(VideoConfigKeys.BoundaryRatio, 0.875) * _schedule.TrainSteps
            : null;
        _defaultNegative = description.Config.TryGetValue(VideoConfigKeys.NegativePrompt, out var negative) ? negative.GetString() : null;
        // Video activations are large (the VAE decoder at full resolution, attention over tens of thousands of tokens): unless the
        // weights take little of the device, hold either the text encoder or the transformer and VAE (compiled again from the
        // cached kernels; the conditioning of the last prompts is reused, so the encoder only returns for new prompts).
        long weightBytes = model.Definition.Weights.Values.Sum(w => w.ByteSize);
        // What the devices can hold for this process (others' use taken off), not their total memory.
        long deviceBytes = model.Options.Devices.Sum(slot => slot.MemoryLimit ?? slot.Device.GetMemoryInfo().Capacity);
        _holdOneStage = deviceBytes > 0 && weightBytes > deviceBytes * HoldOneStageFraction;
        Metadata = TaskClientMetadata.For(model.Definition);
    }

    /// <inheritdoc/>
    public TaskClientMetadata Metadata { get; }

    private int SizeMultiple => _spatialDownscale * _patchSize;

    /// <summary>Concatenated conditioning takes a last frame, unless the image encoder conditions on the start image alone (Wan 2.1 I2V).</summary>
    private bool SupportsLastImage => _conditionChannels > 0 && (!_imageEncoder || _lastFrameConditioning);

    /// <inheritdoc/>
    public VideoGenerationDefaults Defaults => new(_defaultWidth, _defaultHeight, _defaultFrames, _framesPerSecond, _defaultSteps, _defaultGuidance,
        _schedule.Sampler, _defaultNegative, _defaultDynamicGuidance);

    /// <inheritdoc/>
    public VideoGenerationCapabilities Capabilities => new()
    {
        SupportsImage = _firstFrameConditioning || RequiresImage,
        RequiresImage = RequiresImage,
        SupportsLastImage = SupportsLastImage,
        SizeMultiple = SizeMultiple,
        FrameStep = _temporalDownscale,
    };

    /// <summary>Image-to-video by channel concatenation (Wan) or latent concatenation (CogVideoX): generation needs a start image.</summary>
    private bool RequiresImage => _conditionChannels > 0 || _imageLatentConcat;

    /// <inheritdoc/>
    public object? GetService(Type serviceType, object? serviceKey = null)
        => TaskServices.Resolve(serviceType, serviceKey, _model, this);

    /// <inheritdoc/>
    /// <remarks>
    /// Compile-only (#1474): compiles the text encoders and the (first) denoiser at the model's default size and frame count and runs
    /// nothing through them: a denoising run is far too long for a load. The VAE decoders (whole-video, causal or tiled, chosen per
    /// request), the image encoders of image-to-video, the second expert of two-expert models and graphs for other sizes or frame counts
    /// still compile on the request that needs them. Models that hold one stage at a time (they barely fit the device) compile only the
    /// text encoders, the first stage of a request.
    /// </remarks>
    public Task PrepareAsync(CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return BackgroundCompute.RunAsync(() =>
        {
            Compiled(ModelComponentRoles.TextEncoder, VideoDiffusionGraphs.TextEncode, null, cancellationToken);
            if (_secondTokenizer is not null)
            {
                Compiled(DiffusionGraphs.SecondTextEncoderRole, DiffusionGraphs.TextEncode2, null, cancellationToken);
            }

            if (!_holdOneStage)
            {
                Compiled(ModelComponentRoles.Transformer, VideoDiffusionGraphs.Denoise, null, cancellationToken);
            }

            return true;
        }, cancellationToken);
    }

    /// <summary>
    /// The device memory a request at the model's default size and frame count holds at its peak (#2449,
    /// <see cref="VideoDiffusionGeneratorFactory.EstimateFootprint"/>): the text encoders and the transformers (both experts of two-expert models),
    /// the causal encoder of channel-concatenated conditioning, then the larger of the start image's encoders (released after use) and the VAE
    /// decoders. Whole-video decoders hold a graph per temporal and spatial tile size; a streamed decoder releases its first-chunk graph before the
    /// next-chunk graph and each tile size's graphs before the next size's. A streamed decoder that tiles only when full frames do not fit what
    /// the device has left (<see cref="VideoConfigKeys.DecodeBytesPerPixel"/>) counts its tiles: the least the request needs (CogVideoX's full
    /// 720 × 480 chunk takes ~26 GB). Keep in step with <see cref="GenerateStreamingAsync"/>; models that hold one stage at a time hold less.
    /// </summary>
    internal ModelFootprint EstimateFootprint()
    {
        var run = Plan(VideoGenerationOptions.Default);
        var sum = new GraphFootprint(_model).Hold(ModelComponentRoles.TextEncoder, VideoDiffusionGraphs.TextEncode);
        if (_secondTokenizer is not null)
        {
            sum.Hold(DiffusionGraphs.SecondTextEncoderRole, DiffusionGraphs.TextEncode2);
        }

        sum.Hold(ModelComponentRoles.Transformer, VideoDiffusionGraphs.Denoise, run.Dimensions);
        if (_boundaryTimestep is not null)
        {
            sum.Hold(VideoDiffusionGraphs.SecondTransformerRole, VideoDiffusionGraphs.Denoise2, run.Dimensions);
        }

        if (_conditionChannels > 0)
        {
            sum.Hold(ModelComponentRoles.Vae, VideoDiffusionGraphs.VaeEncode, run.Dimensions);
            if (DenoiseRun(run).LatentFrames > 1)
            {
                sum.Hold(ModelComponentRoles.Vae, VideoDiffusionGraphs.VaeEncodeNext, run.Dimensions);
            }
        }

        var stages = new List<List<(string, string, IReadOnlyDictionary<string, long>?)>>();
        if ((_firstFrameConditioning || _imageLatentConcat) && _conditionChannels == 0)
        {
            stages.Add([(ModelComponentRoles.Vae, VideoDiffusionGraphs.VaeEncode, run.Dimensions)]);
        }

        if (_imageEncoder)
        {
            stages.Add([(ModelComponentRoles.VisionEncoder, VideoDiffusionGraphs.ImageEncode, null)]);
        }

        stages.AddRange(DecodeStages(run));
        return sum.Largest(stages).Total;
    }

    /// <summary>The decoder graphs of <see cref="EstimateFootprint"/>, as stages released one after the other (see there).</summary>
    private IEnumerable<List<(string, string, IReadOnlyDictionary<string, long>?)>> DecodeStages(VideoRun run)
    {
        if (_wholeVideoDecoder)
        {
            // DecodeWhole / DecodeTiled / DecodeVolume: one graph per latent frame count and tile size, all kept.
            var counts = new SortedSet<int>();
            if (_tileFrames > 0 && _tileStride > 0 && run.LatentFrames > _tileFrames)
            {
                for (int start = 0; start < run.LatentFrames; start += _tileStride)
                {
                    counts.Add(Math.Min(_tileFrames + 1, run.LatentFrames - start));
                }
            }
            else
            {
                counts.Add(run.LatentFrames);
            }

            var sizes = run.TiledDecode != false && ExceedsTile(run)
                ? TileLayout(run).SelectMany(row => row).Select(t => (t.Height, t.Width)).Distinct().ToList()
                : [(run.LatentHeight, run.LatentWidth)];
            var stage = new List<(string, string, IReadOnlyDictionary<string, long>?)>();
            foreach (int count in counts)
            {
                foreach (var (height, width) in sizes)
                {
                    stage.Add((ModelComponentRoles.Vae, VideoDiffusionGraphs.VaeDecode, new Dictionary<string, long>
                    {
                        [VideoDiffusionGraphs.FramesDimension] = count,
                        [VideoDiffusionGraphs.Height] = height * _spatialDownscale,
                        [VideoDiffusionGraphs.Width] = width * _spatialDownscale,
                    }));
                }
            }

            yield return stage;
            yield break;
        }

        int firstChunk = run.LatentFrames - _decodeChunkFrames * (Math.Max(run.LatentFrames / _decodeChunkFrames, 1) - 1);
        bool next = run.LatentFrames > firstChunk;
        bool tiled = ExceedsTile(run) && (run.TiledDecode == true || (run.TiledDecode is null && _decodeBytesPerPixel > 0));
        if (!tiled)
        {
            // The first-chunk graph is released after the first chunk, before the next-chunk graph compiles.
            yield return [(ModelComponentRoles.Vae, VideoDiffusionGraphs.VaeDecodeFirst, run.Dimensions)];
            if (next)
            {
                yield return [(ModelComponentRoles.Vae, VideoDiffusionGraphs.VaeDecodeNext, run.Dimensions)];
            }

            yield break;
        }

        // DecodeStreamedTiles: each tile size's two graphs, released before the next size's.
        foreach (var (height, width) in TileLayout(run).SelectMany(row => row).Select(t => (t.Height, t.Width)).Distinct())
        {
            var dimensions = new Dictionary<string, long>
            {
                [VideoDiffusionGraphs.FramesDimension] = run.LatentFrames,
                [VideoDiffusionGraphs.Height] = height * _spatialDownscale,
                [VideoDiffusionGraphs.Width] = width * _spatialDownscale,
                [VideoDiffusionGraphs.DecodeTileDimension] = 1,
            };
            yield return next
                ? [(ModelComponentRoles.Vae, VideoDiffusionGraphs.VaeDecodeFirst, dimensions), (ModelComponentRoles.Vae, VideoDiffusionGraphs.VaeDecodeNext, dimensions)]
                : [(ModelComponentRoles.Vae, VideoDiffusionGraphs.VaeDecodeFirst, dimensions)];
        }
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
        if (request.References.Count > 0)
        {
            throw new NotSupportedException($"{_model.Definition.Name} does not take reference media.");
        }

        if (RequiresImage && request.Image is null)
        {
            throw new ArgumentException($"{_model.Definition.Name} generates from a start image; set VideoGenerationRequest.Image.", nameof(request));
        }

        if (request.Image is not null && !_firstFrameConditioning && !RequiresImage)
        {
            throw new NotSupportedException($"{_model.Definition.Name} generates from text only; it does not take a start image.");
        }

        if (request.LastImage is not null && !SupportsLastImage)
        {
            throw new NotSupportedException($"{_model.Definition.Name} does not take a last frame.");
        }

        if (request.LastImage is null && _lastFrameConditioning)
        {
            throw new ArgumentException($"{_model.Definition.Name} generates between a first and a last frame; set VideoGenerationRequest.LastImage.", nameof(request));
        }

        var run = Plan(options ?? VideoGenerationOptions.Default);
        // The latent video the denoiser runs on: with temporal patches its leading padding frames come first.
        var denoise = DenoiseRun(run);
        int padding = denoise.LatentFrames - run.LatentFrames;
        yield return new VideoGenerationUpdate(VideoGenerationPhase.Conditioning, 0, 1);
        string? negative = request.NegativePrompt ?? _defaultNegative;
        var conditioning = await Task.Run(() => Conditioning(request.Prompt, negative, run.Guided, cancellationToken), cancellationToken).ConfigureAwait(false);
        var firstFrame = request.Image is null || !_firstFrameConditioning ? null : await Task.Run(() => EncodeImage(request.Image, run, cancellationToken), cancellationToken).ConfigureAwait(false);
        var condition = _conditionChannels > 0 ? await Task.Run(() => ConditionVideo(request.Image!, request.LastImage, denoise, cancellationToken), cancellationToken).ConfigureAwait(false)
            : _imageLatentConcat ? await Task.Run(() => ImageLatentCondition(request.Image!, denoise, cancellationToken), cancellationToken).ConfigureAwait(false)
            : null;
        var imageContext = _imageEncoder ? await Task.Run(() => EncodeImageStates(request.Image!, request.LastImage, cancellationToken), cancellationToken).ConfigureAwait(false) : null;
        yield return new VideoGenerationUpdate(VideoGenerationPhase.Conditioning, 1, 1);

        var sampler = Samplers.Create(run.Sampler, _schedule, run.Steps, TokenCount(denoise));
        var latents = !run.InitialNoise.IsEmpty ? run.InitialNoise.Span[..denoise.LatentSize].ToArray() : LatentNoise.Draw(run.Seed, 0, denoise.LatentSize);
        for (int i = 0; i < latents.Length; i++)
        {
            latents[i] *= sampler.InitialNoiseScale;
        }

        int evaluations = sampler.Timesteps.Count;
        long noiseStreams = 1;
        for (int index = 0; index < evaluations; index++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int step = index;
            var prediction = await Task.Run(() => Denoise(denoise, conditioning, sampler, step, latents, firstFrame, condition, imageContext, cancellationToken), cancellationToken).ConfigureAwait(false);
            long noiseStream = noiseStreams++;
            sampler.Step(index, prediction, latents, () => LatentNoise.Draw(run.Seed, noiseStream, latents.Length));
            bool preview = run.PreviewInterval > 0 && _rgbFactors.Length > 0 && (index + 1) % run.PreviewInterval == 0;
            yield return new VideoGenerationUpdate(VideoGenerationPhase.Denoising, index + 1, evaluations,
                Preview: preview ? new VideoClip(Preview(sampler.PredictedOriginal ?? latents, denoise, firstFrame), run.FramesPerSecond / _temporalDownscale) : null);
        }

        if (firstFrame is not null)
        {
            ReplaceFirstFrame(latents, firstFrame, denoise);
        }

        if (padding > 0)
        {
            latents = LatentFrames(latents, padding, run.LatentFrames, denoise);
        }

        if (_holdOneStage)
        {
            Release(CompiledKey(VideoDiffusionGraphs.Denoise, run.Dimensions));
            Release(CompiledKey(VideoDiffusionGraphs.Denoise2, run.Dimensions));
        }

        var frames = new List<RgbImage>(run.Frames);
        if (_wholeVideoDecoder)
        {
            var decoded = await Task.Run(() => DecodeWhole(run, latents, cancellationToken), cancellationToken).ConfigureAwait(false);
            frames.AddRange(decoded);
            yield return new VideoGenerationUpdate(VideoGenerationPhase.Decoding, frames.Count, run.Frames, Preview: new VideoClip(decoded, run.FramesPerSecond));
        }
        else if (TilesStreamedDecode(run))
        {
            var decoded = await Task.Run(() => DecodeStreamedTiles(run, latents, cancellationToken), cancellationToken).ConfigureAwait(false);
            frames.AddRange(decoded);
            yield return new VideoGenerationUpdate(VideoGenerationPhase.Decoding, frames.Count, run.Frames, Preview: new VideoClip(decoded, run.FramesPerSecond));
        }
        else
        {
            var stream = new CausalDecoderStream();
            int chunk = _decodeChunkFrames;
            int firstChunk = run.LatentFrames - chunk * (Math.Max(run.LatentFrames / chunk, 1) - 1);
            for (int latentFrame = 0; latentFrame < run.LatentFrames; latentFrame += latentFrame == 0 ? firstChunk : chunk)
            {
                cancellationToken.ThrowIfCancellationRequested();
                int current = latentFrame;
                int count = latentFrame == 0 ? firstChunk : chunk;
                var decoded = await Task.Run(() => stream.DecodeImages(Decoder(run, current, cancellationToken), LatentFrames(latents, current, count, run), run.Width, run.Height, _model.BufferPool),
                    cancellationToken).ConfigureAwait(false);
                frames.AddRange(decoded);
                if (latentFrame == 0)
                {
                    // The first-frame decoder is not needed again for this video; its activations make room for the next-frame decoder.
                    Release(CompiledKey(VideoDiffusionGraphs.VaeDecodeFirst, run.Dimensions));
                }

                yield return new VideoGenerationUpdate(VideoGenerationPhase.Decoding, frames.Count, run.Frames, Preview: new VideoClip(decoded, run.FramesPerSecond));
            }
        }

        var result = new VideoGenerationResult(new VideoClip(frames, run.FramesPerSecond), run.Seed);
        yield return new VideoGenerationUpdate(VideoGenerationPhase.Completed, run.Frames, run.Frames, result);
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        foreach (var compiled in _compiled.Values)
        {
            compiled.Dispose();
        }

        _compiled.Clear();
    }

    private VideoRun Plan(VideoGenerationOptions options)
    {
        int multiple = SizeMultiple;
        int width = Math.Max(multiple, (options.Width ?? _defaultWidth) / multiple * multiple);
        int height = Math.Max(multiple, (options.Height ?? _defaultHeight) / multiple * multiple);
        int frames = options.Frames ?? _defaultFrames;
        ArgumentOutOfRangeException.ThrowIfLessThan(frames, 1, nameof(options));
        int latentFrames = (frames - 1) / _temporalDownscale + 1;
        int steps = options.Steps ?? _defaultSteps;
        ArgumentOutOfRangeException.ThrowIfLessThan(steps, 1, nameof(options));
        float guidance = options.GuidanceScale ?? _defaultGuidance;
        int defaultLatentFrames = (_defaultFrames - 1) / _temporalDownscale + 1;
        bool native = width == _defaultWidth && height == _defaultHeight && latentFrames == defaultLatentFrames;
        var run = new VideoRun
        {
            Width = width,
            Height = height,
            Frames = 1 + (latentFrames - 1) * _temporalDownscale,
            FramesPerSecond = options.FramesPerSecond ?? _framesPerSecond,
            LatentChannels = _latentChannels,
            LatentFrames = latentFrames,
            LatentHeight = height / _spatialDownscale,
            LatentWidth = width / _spatialDownscale,
            Steps = steps,
            Guidance = guidance,
            Guidance2 = options.GuidanceScale2 ?? options.GuidanceScale ?? _defaultGuidance2,
            Guided = guidance > 1f && !_embeddedGuidance,
            DynamicGuidance = options.DynamicGuidance ?? _defaultDynamicGuidance,
            TiledDecode = options.TiledDecode,
            Seed = options.Seed ?? Random.Shared.NextInt64(1L << 53),
            Sampler = options.Sampler ?? _schedule.Sampler,
            PreviewInterval = options.PreviewInterval,
            InitialNoise = options.InitialNoise,
            Dimensions = native
                ? null
                : new Dictionary<string, long>
                {
                    [VideoDiffusionGraphs.FramesDimension] = latentFrames,
                    [VideoDiffusionGraphs.Height] = height,
                    [VideoDiffusionGraphs.Width] = width,
                },
        };
        int noiseSize = DenoiseRun(run).LatentSize;
        if (!run.InitialNoise.IsEmpty && run.InitialNoise.Length < noiseSize)
        {
            throw new ArgumentException($"InitialNoise has {run.InitialNoise.Length} values; the latent video needs {noiseSize}.", nameof(options));
        }

        return run;
    }

    /// <summary>The run's latent video as the denoiser sees it: the latent frames rounded up to whole temporal patches.</summary>
    private VideoRun DenoiseRun(VideoRun run)
        => _temporalPatch == 1 ? run : run with { LatentFrames = (run.LatentFrames + _temporalPatch - 1) / _temporalPatch * _temporalPatch };

    private int TokenCount(VideoRun run) => run.LatentFrames * (run.LatentHeight / _patchSize) * (run.LatentWidth / _patchSize);

    /// <summary>
    /// The conditioning rows (the prompt's, then the negative prompt's when guided), reused when the prompts are those of the previous
    /// request. Models that barely fit release the transformer and VAE before encoding and the text encoder after it.
    /// </summary>
    private PromptRow[] Conditioning(string prompt, string? negative, bool guided, CancellationToken cancellationToken)
    {
        if (_lastConditioning is { } last && last.Prompt == prompt && last.Negative == negative && last.Guided == guided)
        {
            return last.Rows;
        }

        if (_holdOneStage)
        {
            foreach (string key in _compiled.Keys.Where(k => k != VideoDiffusionGraphs.TextEncode).ToList())
            {
                Release(key);
            }
        }

        PromptRow[] rows = guided ? [EncodePrompt(prompt, cancellationToken), EncodePrompt(negative ?? "", cancellationToken)] : [EncodePrompt(prompt, cancellationToken)];
        if (_holdOneStage)
        {
            Release(VideoDiffusionGraphs.TextEncode);
            Release(DiffusionGraphs.TextEncode2);
        }

        _lastConditioning = (prompt, negative, guided, rows);
        return rows;
    }

    /// <summary>
    /// One prompt's conditioning: with a masked encoder its hidden states with the padding rows zeroed (Wan), otherwise the hidden states
    /// of all rows, the padding masked in the denoiser's cross-attention (LTX-Video).
    /// </summary>
    private PromptRow EncodePrompt(string prompt, CancellationToken cancellationToken)
    {
        var tokens = PromptTokenizer.Tokenize(_tokenizer, _promptPrefix + _contextLength, CleanPrompt(prompt), out int count, _promptTemplate);
        var mask = new float[tokens.Length];
        mask.AsSpan(0, count).Fill(1f);
        var encoder = Compiled(ModelComponentRoles.TextEncoder, VideoDiffusionGraphs.TextEncode, null, cancellationToken);
        encoder.SetInput<int>(Input(encoder, VideoDiffusionGraphs.Tokens), tokens);
        bool masked = encoder.Graph.Inputs.Any(i => i.Name == VideoDiffusionGraphs.TokenMask);
        if (masked)
        {
            encoder.SetInput<float>(Input(encoder, VideoDiffusionGraphs.TokenMask), mask);
        }

        var parameters = new RunParameters();
        encoder.Run(parameters);
        var hidden = new float[encoder.OutputShape(VideoDiffusionGraphs.Hidden, parameters).Aggregate(1L, (a, b) => a * b)];
        encoder.GetOutput<float>(VideoDiffusionGraphs.Hidden, hidden);
        if (masked)
        {
            int width = hidden.Length / tokens.Length;
            hidden.AsSpan(count * width).Clear();
        }

        var pooled = _secondTokenizer is null ? null : EncodePooled(prompt, cancellationToken);
        if (_promptPrefix == 0)
        {
            return new PromptRow(hidden, mask, pooled);
        }

        // The template's instruction tokens condition the prompt's states but are dropped from the conditioning.
        int rowWidth = hidden.Length / tokens.Length;
        return new PromptRow(hidden.AsSpan(_promptPrefix * rowWidth).ToArray(), mask.AsSpan(_promptPrefix).ToArray(), pooled);
    }

    /// <summary>The second text encoder's pooled embedding of a prompt (HunyuanVideo's CLIP-L).</summary>
    private float[] EncodePooled(string prompt, CancellationToken cancellationToken)
    {
        var tokens = PromptTokenizer.Tokenize(_secondTokenizer!, _secondContextLength, CleanPrompt(prompt), out _);
        var encoder = Compiled(DiffusionGraphs.SecondTextEncoderRole, DiffusionGraphs.TextEncode2, null, cancellationToken);
        encoder.SetInput<int>(Input(encoder, DiffusionGraphs.Tokens), tokens);
        var parameters = new RunParameters();
        encoder.Run(parameters);
        var pooled = new float[encoder.OutputShape(DiffusionGraphs.Pooled, parameters).Aggregate(1L, (a, b) => a * b)];
        encoder.GetOutput<float>(DiffusionGraphs.Pooled, pooled);
        return pooled;
    }

    /// <summary>The Wan pipelines' prompt cleaning: HTML entities decoded (twice), whitespace runs collapsed, trimmed.</summary>
    private static string CleanPrompt(string prompt)
        => Whitespace().Replace(WebUtility.HtmlDecode(WebUtility.HtmlDecode(prompt)).Trim(), " ").Trim();

    [GeneratedRegex(@"\s+")]
    private static partial Regex Whitespace();

    /// <summary>
    /// One guided denoiser evaluation: conditional, then unconditional, combined on the host. Two-expert models run the second
    /// (low-noise) expert with its own guidance scale below the boundary timestep; the first expert is released at the switch when the
    /// model holds one stage at a time.
    /// </summary>
    private float[] Denoise(VideoRun run, PromptRow[] conditioning, DiffusionSampler sampler, int index, float[] latents, float[]? firstFrame,
        float[]? condition, float[]? imageContext, CancellationToken cancellationToken)
    {
        float timestep = sampler.Timesteps[index];
        bool second = _boundaryTimestep is { } boundary && timestep < boundary;
        if (second && _holdOneStage)
        {
            Release(CompiledKey(VideoDiffusionGraphs.Denoise, run.Dimensions));
        }

        var transformer = second
            ? Compiled(VideoDiffusionGraphs.SecondTransformerRole, VideoDiffusionGraphs.Denoise2, run.Dimensions, cancellationToken)
            : Compiled(ModelComponentRoles.Transformer, VideoDiffusionGraphs.Denoise, run.Dimensions, cancellationToken);
        float guidance = second ? run.Guidance2 : run.Guidance;
        if (run.DynamicGuidance)
        {
            guidance = DynamicGuidanceScale(guidance, index, sampler.Timesteps.Count);
        }

        var input = latents;
        if (firstFrame is not null)
        {
            input = (float[])latents.Clone();
            ReplaceFirstFrame(input, firstFrame, run);
        }

        if (condition is not null)
        {
            // [C, T, h, w] layout: concatenating channels appends the condition's planes.
            input = [.. latents, .. condition];
        }

        var timesteps = TimestepInput(run, timestep, firstFrame is not null);
        float? embedded = _embeddedGuidance ? guidance : null;
        var conditional = RunTransformer(transformer, run, input, timesteps, conditioning[0], imageContext, embedded);
        if (!run.Guided)
        {
            return conditional;
        }

        var unconditional = RunTransformer(transformer, run, input, timesteps, conditioning[1], imageContext, embedded);
        for (int i = 0; i < conditional.Length; i++)
        {
            conditional[i] = unconditional[i] + guidance * (conditional[i] - unconditional[i]);
        }

        return conditional;
    }

    /// <summary>
    /// CogVideoX's dynamic guidance scale at step <paramref name="index"/> of <paramref name="steps"/>: 1 + s · (1 − cos(π ((n − i) / n)^5)) / 2,
    /// the original (SAT) cosine ramp from 1 + s down to about 1 (see <see cref="VideoGenerationOptions.DynamicGuidance"/>).
    /// </summary>
    internal static float DynamicGuidanceScale(float scale, int index, int steps)
        => (float)(1 + scale * (1 - Math.Cos(Math.PI * Math.Pow((steps - index) / (double)steps, 5.0))) / 2);

    /// <summary>The timestep input: one value, or one per token with the tokens of a conditioning first frame at 0.</summary>
    private float[] TimestepInput(VideoRun run, float timestep, bool firstFrame)
    {
        if (!_tokenTimesteps)
        {
            return [timestep];
        }

        var values = new float[TokenCount(run)];
        values.AsSpan().Fill(timestep);
        if (firstFrame)
        {
            values.AsSpan(0, run.LatentHeight / _patchSize * (run.LatentWidth / _patchSize)).Clear();
        }

        return values;
    }

    private static float[] RunTransformer(CompiledModel transformer, VideoRun run, float[] latents, float[] timesteps, PromptRow context, float[]? imageContext,
        float? guidance)
    {
        transformer.SetInput<float>(Input(transformer, VideoDiffusionGraphs.Latent), latents);
        transformer.SetInput<float>(Input(transformer, VideoDiffusionGraphs.Timestep), timesteps);
        transformer.SetInput<float>(Input(transformer, VideoDiffusionGraphs.Context), context.Hidden);
        if (transformer.Graph.Inputs.Any(i => i.Name == VideoDiffusionGraphs.ContextMask))
        {
            transformer.SetInput<float>(Input(transformer, VideoDiffusionGraphs.ContextMask), context.Mask);
        }

        if (imageContext is not null)
        {
            transformer.SetInput<float>(Input(transformer, VideoDiffusionGraphs.ImageContext), imageContext);
        }

        if (context.Pooled is not null)
        {
            transformer.SetInput<float>(Input(transformer, DiffusionGraphs.Pooled), context.Pooled);
        }

        if (guidance is { } scale)
        {
            transformer.SetInput<float>(Input(transformer, DiffusionGraphs.Guidance), [scale]);
        }

        transformer.Run(new RunParameters());
        var prediction = new float[run.LatentSize];
        transformer.GetOutput<float>(VideoDiffusionGraphs.Prediction, prediction);
        return prediction;
    }

    /// <summary>Writes the encoded start image [C, h, w] into latent frame 0 of a latent video [C, T, h, w].</summary>
    private static void ReplaceFirstFrame(float[] latents, float[] firstFrame, VideoRun run)
    {
        int plane = run.PlaneSize;
        for (int c = 0; c < run.LatentChannels; c++)
        {
            firstFrame.AsSpan(c * plane, plane).CopyTo(latents.AsSpan(c * run.LatentFrames * plane, plane));
        }
    }

    /// <summary>Latent frame <paramref name="index"/> [C, 1, h, w] of a latent video [C, T, h, w].</summary>
    internal static float[] LatentFrame(float[] latents, int index, VideoRun run) => LatentFrames(latents, index, 1, run);

    /// <summary>Latent frames <paramref name="start"/> … start + count − 1 [C, count, h, w] of a latent video [C, T, h, w].</summary>
    internal static float[] LatentFrames(float[] latents, int start, int count, VideoRun run)
    {
        int plane = run.PlaneSize;
        var frames = new float[run.LatentChannels * count * plane];
        for (int c = 0; c < run.LatentChannels; c++)
        {
            latents.AsSpan((c * run.LatentFrames + start) * plane, count * plane).CopyTo(frames.AsSpan(c * count * plane));
        }

        return frames;
    }

    /// <summary>
    /// Decodes the whole latent video with a whole-video decoder (<see cref="VideoDiffusionGraphs.VaeDecode"/>); with decode tiles
    /// (<see cref="VideoConfigKeys.DecodeTileFrames"/>) a longer video in overlapping temporal tiles (see <see cref="DecodeTiled"/>).
    /// </summary>
    private List<RgbImage> DecodeWhole(VideoRun run, float[] latents, CancellationToken cancellationToken)
    {
        int frameValues = 3 * run.Width * run.Height;
        var pixels = _tileFrames > 0 && _tileStride > 0 && run.LatentFrames > _tileFrames
            ? DecodeTiled(run, latents, cancellationToken)
            : DecodeVolume(run, latents, run.LatentFrames, cancellationToken);
        int count = pixels.Length / frameValues;
        var frames = new List<RgbImage>(count);
        for (int f = 0; f < count; f++)
        {
            frames.Add(RgbImage.FromPlanar(pixels.AsSpan(f * frameValues, frameValues), run.Width, run.Height, 0f, 1f, _model.BufferPool));
        }

        return frames;
    }

    /// <summary>Runs the whole-video decoder on a latent video [C, T, h, w] of the run's size; returns frames [F, 3, H, W].</summary>
    private float[] DecodeVolume(VideoRun run, float[] latents, int latentFrames, CancellationToken cancellationToken)
        => run.TiledDecode != false && ExceedsTile(run)
            ? DecodeSpatialTiles(run, latents, latentFrames, cancellationToken)
            : DecodeLatents(latents, latentFrames, run.LatentHeight, run.LatentWidth, cancellationToken);

    /// <summary>Runs the whole-video decoder built for a latent size on latents [C, T, h, w]; returns frames [F, 3, H, W].</summary>
    private float[] DecodeLatents(float[] latents, int latentFrames, int latentHeight, int latentWidth, CancellationToken cancellationToken)
    {
        var dimensions = new Dictionary<string, long>
        {
            [VideoDiffusionGraphs.FramesDimension] = latentFrames,
            [VideoDiffusionGraphs.Height] = latentHeight * _spatialDownscale,
            [VideoDiffusionGraphs.Width] = latentWidth * _spatialDownscale,
        };
        var decoder = Compiled(ModelComponentRoles.Vae, VideoDiffusionGraphs.VaeDecode, dimensions, cancellationToken);
        decoder.SetInput<float>(Input(decoder, VideoDiffusionGraphs.Latent), latents);
        var parameters = new RunParameters();
        decoder.Run(parameters);
        var shape = decoder.OutputShape(VideoDiffusionGraphs.Frames, parameters);
        var pixels = new float[shape.Aggregate(1L, (a, b) => a * b)];
        decoder.GetOutput<float>(VideoDiffusionGraphs.Frames, pixels);
        return pixels;
    }

    /// <summary>Whether the run's latent frame is larger than one spatial decode tile (and tiles are configured).</summary>
    private bool ExceedsTile(VideoRun run)
        => _spatialTile > 0 && _spatialTileStride > 0 && _spatialTileWidth > 0 && _spatialTileStrideWidth > 0
            && (run.LatentHeight > _spatialTile || run.LatentWidth > _spatialTileWidth);

    /// <summary>
    /// Whether a streamed decoder decodes this run in spatial tiles: as <see cref="VideoRun.TiledDecode"/> says, else when the first
    /// chunk's activations (<see cref="VideoConfigKeys.DecodeBytesPerPixel"/> per output pixel and latent frame) exceed what the device
    /// has left.
    /// </summary>
    private bool TilesStreamedDecode(VideoRun run)
    {
        if (!ExceedsTile(run) || run.TiledDecode == false)
        {
            return false;
        }

        if (run.TiledDecode == true)
        {
            return true;
        }

        if (_decodeBytesPerPixel <= 0)
        {
            return false;
        }

        int firstChunk = run.LatentFrames - _decodeChunkFrames * (Math.Max(run.LatentFrames / _decodeChunkFrames, 1) - 1);
        double need = _decodeBytesPerPixel * run.Width * run.Height * firstChunk;
        long available = 0;
        foreach (var slot in _model.Options.Devices)
        {
            var memory = slot.Device.GetMemoryInfo();
            long free = slot.MemoryLimit is { } limit ? Math.Min(memory.Available, Math.Max(0, limit - memory.UsedByUs)) : memory.Available;
            available = Math.Max(available, free);
        }

        bool tiled = available > 0 && need > available;
        _model.Options.Log?.Invoke($"VAE decode: the first {run.Width}x{run.Height} chunk needs about {need / (1 << 30):F1} GiB, "
            + $"{available / (double)(1 << 30):F1} GiB available: {(tiled ? "spatial tiles" : "full frames")}");
        return tiled;
    }

    /// <summary>The spatial decode tiles (top, left, height, width in latent pixels), row by row (diffusers' tile order).</summary>
    private List<List<(int Top, int Left, int Height, int Width)>> TileLayout(VideoRun run)
    {
        var rows = new List<List<(int, int, int, int)>>();
        for (int top = 0; top < run.LatentHeight; top += _spatialTileStride)
        {
            var row = new List<(int, int, int, int)>();
            for (int left = 0; left < run.LatentWidth; left += _spatialTileStrideWidth)
            {
                row.Add((top, left, Math.Min(_spatialTile, run.LatentHeight - top), Math.Min(_spatialTileWidth, run.LatentWidth - left)));
            }

            rows.Add(row);
        }

        return rows;
    }

    /// <summary>The latents [C, T, h, w] of one tile of a latent video [C, T, H, W].</summary>
    private static float[] CutTile(float[] latents, VideoRun run, int latentFrames, (int Top, int Left, int Height, int Width) t)
    {
        var tile = new float[run.LatentChannels * latentFrames * t.Height * t.Width];
        for (int c = 0; c < run.LatentChannels; c++)
        {
            for (int f = 0; f < latentFrames; f++)
            {
                for (int y = 0; y < t.Height; y++)
                {
                    latents.AsSpan(((c * latentFrames + f) * run.LatentHeight + t.Top + y) * run.LatentWidth + t.Left, t.Width)
                        .CopyTo(tile.AsSpan(((c * latentFrames + f) * t.Height + y) * t.Width));
                }
            }
        }

        return tile;
    }

    /// <summary>
    /// diffusers' spatial tiling for a whole-video decoder: tiles of <see cref="_spatialTile"/> × <see cref="_spatialTileWidth"/> latent
    /// pixels, each decoded on its own and blended (<see cref="BlendTiles"/>).
    /// </summary>
    private float[] DecodeSpatialTiles(VideoRun run, float[] latents, int latentFrames, CancellationToken cancellationToken)
    {
        var layout = TileLayout(run);
        var decoded = layout.Select(row => row.Select(t => DecodeLatents(CutTile(latents, run, latentFrames, t), latentFrames, t.Height, t.Width, cancellationToken)).ToArray())
            .ToArray();
        return BlendTiles(run, layout, decoded);
    }

    /// <summary>
    /// diffusers' tiled decode of a streamed decoder (CogVideoX's <c>tiled_decode</c>): each tile streamed over all chunks on its own (its
    /// own caches), tiles of one size one after the other so that only that size's two decoder graphs are held, then blended
    /// (<see cref="BlendTiles"/>).
    /// </summary>
    private List<RgbImage> DecodeStreamedTiles(VideoRun run, float[] latents, CancellationToken cancellationToken)
    {
        var layout = TileLayout(run);
        var decoded = layout.Select(row => new float[row.Count][]).ToArray();
        var tiles = layout.SelectMany((row, i) => row.Select((tile, j) => (I: i, J: j, Tile: tile)));
        foreach (var size in tiles.GroupBy(t => (t.Tile.Height, t.Tile.Width)))
        {
            var dimensions = new Dictionary<string, long>
            {
                [VideoDiffusionGraphs.FramesDimension] = run.LatentFrames,
                [VideoDiffusionGraphs.Height] = size.Key.Height * _spatialDownscale,
                [VideoDiffusionGraphs.Width] = size.Key.Width * _spatialDownscale,
                [VideoDiffusionGraphs.DecodeTileDimension] = 1,
            };
            var tileRun = run with { LatentHeight = size.Key.Height, LatentWidth = size.Key.Width, Height = size.Key.Height * _spatialDownscale,
                Width = size.Key.Width * _spatialDownscale, Dimensions = dimensions };
            foreach (var (i, j, tile) in size)
            {
                cancellationToken.ThrowIfCancellationRequested();
                decoded[i][j] = DecodeStreamed(tileRun, CutTile(latents, run, run.LatentFrames, tile), cancellationToken);
            }

            Release(CompiledKey(VideoDiffusionGraphs.VaeDecodeFirst, dimensions));
            Release(CompiledKey(VideoDiffusionGraphs.VaeDecodeNext, dimensions));
        }

        var pixels = BlendTiles(run, layout, decoded);
        int frameValues = 3 * run.Width * run.Height;
        var frames = new List<RgbImage>(pixels.Length / frameValues);
        for (int f = 0; f < pixels.Length / frameValues; f++)
        {
            frames.Add(RgbImage.FromPlanar(pixels.AsSpan(f * frameValues, frameValues), run.Width, run.Height, 0f, 1f, _model.BufferPool));
        }

        return frames;
    }

    /// <summary>Streams the run's decoder over all latent frames of <paramref name="latents"/> [C, T, h, w]; returns frames [F, 3, H, W].</summary>
    private float[] DecodeStreamed(VideoRun run, float[] latents, CancellationToken cancellationToken)
    {
        var stream = new CausalDecoderStream();
        var output = new List<float[]>();
        int chunk = _decodeChunkFrames;
        int firstChunk = run.LatentFrames - chunk * (Math.Max(run.LatentFrames / chunk, 1) - 1);
        for (int latentFrame = 0; latentFrame < run.LatentFrames; latentFrame += latentFrame == 0 ? firstChunk : chunk)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int count = latentFrame == 0 ? firstChunk : chunk;
            output.Add(stream.Decode(Decoder(run, latentFrame, cancellationToken), LatentFrames(latents, latentFrame, count, run)).Pixels);
        }

        return [.. output.SelectMany(p => p)];
    }

    /// <summary>
    /// Blends decoded tiles [F, 3, h·s, w·s] (s the spatial downscale) into frames [F, 3, H, W] as diffusers' tiled decoders do: a tile
    /// fades in over the tile above and the tile to its left across the overlap ((tile − stride) · s pixels, vertically first) and
    /// contributes its first stride · s rows and columns.
    /// </summary>
    private float[] BlendTiles(VideoRun run, List<List<(int Top, int Left, int Height, int Width)>> layout, float[][][] tiles)
    {
        int down = _spatialDownscale;
        int blendHeight = (_spatialTile - _spatialTileStride) * down;
        int blendWidth = (_spatialTileWidth - _spatialTileStrideWidth) * down;
        int strideHeight = _spatialTileStride * down;
        int strideWidth = _spatialTileStrideWidth * down;
        var first = layout[0][0];
        int frames = tiles[0][0].Length / (3 * first.Height * down * first.Width * down);

        // [F, 3, H, W] layout per tile: images = F · 3 planes of H × W.
        int images = frames * 3;
        var output = new float[images * run.Height * run.Width];
        int outTop = 0;
        for (int i = 0; i < layout.Count; i++)
        {
            int outLeft = 0;
            int keptHeight = 0;
            for (int j = 0; j < layout[i].Count; j++)
            {
                var pixels = tiles[i][j];
                int height = layout[i][j].Height * down;
                int width = layout[i][j].Width * down;
                if (i > 0)
                {
                    var above = tiles[i - 1][j];
                    int aboveHeight = layout[i - 1][j].Height * down;
                    int extent = Math.Min(Math.Min(aboveHeight, height), blendHeight);
                    for (int image = 0; image < images; image++)
                    {
                        for (int y = 0; y < extent; y++)
                        {
                            float weight = (float)y / extent;
                            var into = pixels.AsSpan((image * height + y) * width, width);
                            var from = above.AsSpan((image * aboveHeight + aboveHeight - extent + y) * width, width);
                            for (int x = 0; x < width; x++)
                            {
                                into[x] = from[x] * (1f - weight) + into[x] * weight;
                            }
                        }
                    }
                }

                if (j > 0)
                {
                    var leftTile = tiles[i][j - 1];
                    int leftWidth = layout[i][j - 1].Width * down;
                    int extent = Math.Min(Math.Min(leftWidth, width), blendWidth);
                    for (int image = 0; image < images; image++)
                    {
                        for (int y = 0; y < height; y++)
                        {
                            var into = pixels.AsSpan((image * height + y) * width, width);
                            var from = leftTile.AsSpan((image * height + y) * leftWidth, leftWidth);
                            for (int x = 0; x < extent; x++)
                            {
                                float weight = (float)x / extent;
                                into[x] = from[leftWidth - extent + x] * (1f - weight) + into[x] * weight;
                            }
                        }
                    }
                }

                int keepHeight = Math.Min(Math.Min(height, strideHeight), run.Height - outTop);
                int keepWidth = Math.Min(Math.Min(width, strideWidth), run.Width - outLeft);
                for (int image = 0; image < images; image++)
                {
                    for (int y = 0; y < keepHeight; y++)
                    {
                        pixels.AsSpan((image * height + y) * width, keepWidth)
                            .CopyTo(output.AsSpan((image * run.Height + outTop + y) * run.Width + outLeft));
                    }
                }

                outLeft += keepWidth;
                keptHeight = keepHeight;
            }

            outTop += keptHeight;
        }

        return output;
    }

    /// <summary>
    /// diffusers' temporal tiling: tiles of <see cref="_tileFrames"/> + 1 latent frames starting every <see cref="_tileStride"/> latent
    /// frames (the last ones shorter), each decoded on its own; a tile after the first drops its first frame and fades in over the
    /// previous tile's last (tile − stride) · temporal frames; each tile contributes its first stride · temporal frames (the first one
    /// frame more).
    /// </summary>
    private float[] DecodeTiled(VideoRun run, float[] latents, CancellationToken cancellationToken)
    {
        int frameValues = 3 * run.Width * run.Height;
        int plane = run.PlaneSize;
        int strideFrames = _tileStride * _temporalDownscale;
        int blend = (_tileFrames - _tileStride) * _temporalDownscale;
        var tiles = new List<float[]>();
        for (int start = 0; start < run.LatentFrames; start += _tileStride)
        {
            int count = Math.Min(_tileFrames + 1, run.LatentFrames - start);
            var tile = new float[run.LatentChannels * count * plane];
            for (int c = 0; c < run.LatentChannels; c++)
            {
                latents.AsSpan((c * run.LatentFrames + start) * plane, count * plane).CopyTo(tile.AsSpan(c * count * plane));
            }

            var decoded = DecodeVolume(run, tile, count, cancellationToken);
            tiles.Add(start > 0 ? decoded.AsSpan(frameValues).ToArray() : decoded);
        }

        var output = new List<float>();
        for (int i = 0; i < tiles.Count; i++)
        {
            var tile = tiles[i];
            int tileFrames = tile.Length / frameValues;
            if (i > 0)
            {
                var previous = tiles[i - 1];
                int previousFrames = previous.Length / frameValues;
                int extent = Math.Min(Math.Min(previousFrames, tileFrames), blend);
                for (int x = 0; x < extent; x++)
                {
                    float weight = (float)x / extent;
                    var into = tile.AsSpan(x * frameValues, frameValues);
                    var from = previous.AsSpan((previousFrames - extent + x) * frameValues, frameValues);
                    for (int k = 0; k < frameValues; k++)
                    {
                        into[k] = from[k] * (1f - weight) + into[k] * weight;
                    }
                }
            }

            int keep = Math.Min(tileFrames, i == 0 ? strideFrames + 1 : strideFrames);
            output.AddRange(tile.AsSpan(0, keep * frameValues).ToArray());
        }

        int total = Math.Min(output.Count / frameValues, run.Frames);
        return output.GetRange(0, total * frameValues).ToArray();
    }

    private CompiledModel Decoder(VideoRun run, int latentFrame, CancellationToken cancellationToken)
        => Compiled(ModelComponentRoles.Vae, latentFrame == 0 ? VideoDiffusionGraphs.VaeDecodeFirst : VideoDiffusionGraphs.VaeDecodeNext, run.Dimensions, cancellationToken);

    /// <summary>
    /// The concatenated conditioning [mask channels + C, T, h, w] of image-to-video by channel concatenation: a mask that is 1 on the
    /// first latent frame (its temporal-compression frames) and 0 elsewhere, then the normalized latents of the start image followed by
    /// blank (mid-gray) frames, encoded chunk by chunk by the causal encoder. With a last image the video's last frame is that image and
    /// the mask is 1 on it (the last mask channel of the last latent frame).
    /// </summary>
    private float[] ConditionVideo(RgbImage image, RgbImage? lastImage, VideoRun run, CancellationToken cancellationToken)
    {
        var first = Planes(image, run);
        var last = lastImage is null ? null : Planes(lastImage, run);
        var stream = new CausalDecoderStream();
        var frames = new List<float[]>(run.LatentFrames)
        {
            stream.Encode(Compiled(ModelComponentRoles.Vae, VideoDiffusionGraphs.VaeEncode, run.Dimensions, cancellationToken), VideoDiffusionGraphs.Image, first),
        };
        // Blank frames are 0 in the model's [−1, 1] pixel range, i.e. 0.5 in [0, 1].
        var blank = new float[3 * _temporalDownscale * run.Width * run.Height];
        blank.AsSpan().Fill(0.5f);
        var next = run.LatentFrames > 1 ? Compiled(ModelComponentRoles.Vae, VideoDiffusionGraphs.VaeEncodeNext, run.Dimensions, cancellationToken) : null;
        for (int t = 1; t < run.LatentFrames; t++)
        {
            var chunk = blank;
            if (last is not null && t == run.LatentFrames - 1)
            {
                // The chunk is [3, frames, H, W]: the last image's planes become each channel's last frame.
                chunk = (float[])blank.Clone();
                int pixels = run.Width * run.Height;
                for (int c = 0; c < 3; c++)
                {
                    last.AsSpan(c * pixels, pixels).CopyTo(chunk.AsSpan(((c * _temporalDownscale) + _temporalDownscale - 1) * pixels));
                }
            }

            frames.Add(stream.Encode(next!, VideoDiffusionGraphs.Frames, chunk));
        }

        int plane = run.PlaneSize;
        int maskChannels = _conditionChannels - run.LatentChannels;
        var condition = new float[_conditionChannels * run.LatentFrames * plane];
        for (int m = 0; m < maskChannels; m++)
        {
            condition.AsSpan(m * run.LatentFrames * plane, plane).Fill(1f);
        }

        if (last is not null && run.LatentFrames > 1)
        {
            condition.AsSpan(((maskChannels - 1) * run.LatentFrames + run.LatentFrames - 1) * plane, plane).Fill(1f);
        }

        for (int c = 0; c < run.LatentChannels; c++)
        {
            for (int t = 0; t < run.LatentFrames; t++)
            {
                frames[t].AsSpan(c * plane, plane).CopyTo(condition.AsSpan(((maskChannels + c) * run.LatentFrames + t) * plane));
            }
        }

        if (_holdOneStage)
        {
            Release(CompiledKey(VideoDiffusionGraphs.VaeEncode, run.Dimensions));
            Release(CompiledKey(VideoDiffusionGraphs.VaeEncodeNext, run.Dimensions));
        }

        return condition;
    }

    /// <summary>
    /// The latent-concatenation conditioning [C, T, h, w] of CogVideoX I2V: the normalized latents of the start image as latent frame 0,
    /// zeros after it (diffusers' <c>prepare_latents</c>; the encoder's posterior mean, where diffusers samples the posterior).
    /// </summary>
    private float[] ImageLatentCondition(RgbImage image, VideoRun run, CancellationToken cancellationToken)
    {
        var first = EncodeImage(image, run, cancellationToken);
        var condition = new float[run.LatentSize];
        ReplaceFirstFrame(condition, first, run);
        return condition;
    }

    /// <summary>An image as planes [3, H, W] in [0, 1] at the output size.</summary>
    private static float[] Planes(RgbImage image, VideoRun run)
    {
        var planes = new float[3 * image.Width * image.Height];
        image.ToPlanar(planes, 0f, 1f);
        return image.Width == run.Width && image.Height == run.Height
            ? planes
            : PlanarResize.Resize(planes, 3, image.Height, image.Width, run.Height, run.Width);
    }

    /// <summary>
    /// The image encoder's states of the start image, followed by those of the last image when given ([N · images, E]); each image is
    /// prepared by the vision encoder component's image processor and cut into patches.
    /// </summary>
    private float[] EncodeImageStates(RgbImage image, RgbImage? lastImage, CancellationToken cancellationToken)
    {
        var component = _model.Description.Component(ModelComponentRoles.VisionEncoder);
        var processor = new ImageProcessor(ImageProcessorConfig.FromJson(component.Config[ImageProcessor.ComponentKey]));
        int patch = component.ConfigValue(DiffusionConfigKeys.PatchSize, 14);
        var encoder = Compiled(ModelComponentRoles.VisionEncoder, VideoDiffusionGraphs.ImageEncode, null, cancellationToken);
        var states = new List<float>();
        foreach (var input in lastImage is null ? [image] : new[] { image, lastImage })
        {
            using (var processed = processor.Process(input, _model.BufferPool))
            {
                using var patches = processed.Patchify(patch, _model.BufferPool);
                encoder.SetInput<float>(Input(encoder, VideoDiffusionGraphs.Image), patches.Span);
            }

            var parameters = new RunParameters();
            encoder.Run(parameters);
            var hidden = new float[encoder.OutputShape(VideoDiffusionGraphs.ImageHidden, parameters).Aggregate(1L, (a, b) => a * b)];
            encoder.GetOutput<float>(VideoDiffusionGraphs.ImageHidden, hidden);
            states.AddRange(hidden);
        }

        Release(VideoDiffusionGraphs.ImageEncode);
        return [.. states];
    }

    /// <summary>The normalized first latent frame [C, h, w] of the start image (resized to the output size).</summary>
    private float[] EncodeImage(RgbImage image, VideoRun run, CancellationToken cancellationToken)
    {
        var planes = new float[3 * image.Width * image.Height];
        image.ToPlanar(planes, 0f, 1f);
        var resized = image.Width == run.Width && image.Height == run.Height
            ? planes
            : PlanarResize.Resize(planes, 3, image.Height, image.Width, run.Height, run.Width);
        var encoder = Compiled(ModelComponentRoles.Vae, VideoDiffusionGraphs.VaeEncode, run.Dimensions, cancellationToken);
        encoder.SetInput<float>(Input(encoder, VideoDiffusionGraphs.Image), resized);
        encoder.Run(new RunParameters());
        var latent = new float[run.LatentChannels * run.PlaneSize];
        encoder.GetOutput<float>(VideoDiffusionGraphs.Latent, latent);
        Release(CompiledKey(VideoDiffusionGraphs.VaeEncode, run.Dimensions));
        return latent;
    }

    /// <summary>One preview frame per latent frame (the latent RGB map at latent resolution).</summary>
    private List<RgbImage> Preview(float[] latents, VideoRun run, float[]? firstFrame)
    {
        var previews = new List<RgbImage>(run.LatentFrames);
        for (int t = 0; t < run.LatentFrames; t++)
        {
            var frame = t == 0 && firstFrame is not null ? firstFrame : LatentFrame(latents, t, run);
            previews.Add(LatentPreview.Render(frame, run.LatentChannels, run.LatentHeight, run.LatentWidth, t == 0 ? _rgbFactors : _laterFrameRgbFactors));
        }

        return previews;
    }

    private static string CompiledKey(string graph, IReadOnlyDictionary<string, long>? dimensions)
        => dimensions is null
            ? graph
            : $"{graph}@{dimensions[VideoDiffusionGraphs.Width]}x{dimensions[VideoDiffusionGraphs.Height]}x{dimensions[VideoDiffusionGraphs.FramesDimension]}";

    private CompiledModel Compiled(string role, string graph, IReadOnlyDictionary<string, long>? dimensions, CancellationToken cancellationToken)
    {
        string key = CompiledKey(graph, dimensions);
        if (!_compiled.TryGetValue(key, out var compiled))
        {
            compiled = _model.CompileComponent(role, graph, null, dimensions, cancellationToken);
            _compiled[key] = compiled;
        }

        return compiled;
    }

    private void Release(string key) => CompiledModels.Release(_compiled, key);

    private static Graph.Value Input(CompiledModel model, string name) => model.Graph.Inputs.Single(i => i.Name == name);
}
