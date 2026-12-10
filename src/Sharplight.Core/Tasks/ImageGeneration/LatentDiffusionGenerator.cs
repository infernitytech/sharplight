using System.Runtime.CompilerServices;
using Sharplight.Architectures;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Tokenizers;
using Sharplight.Vision;

namespace Sharplight.ImageGeneration;

/// <summary>
/// The built-in latent-diffusion pipeline: runs any image-generation model whose description follows <see cref="DiffusionGraphs"/>
/// (text encoder(s), denoiser, VAE, tokenizer(s) and scheduler components; UNet or transformer denoisers, variance-preserving or
/// rectified-flow schedules). The prompt and the negative prompt are encoded once; per image, seeded noise (or
/// <see cref="ImageGenerationOptions.InitialNoise"/>) is denoised by the chosen sampler with classifier-free guidance on the host
/// (unconditional and conditional rows in one batched denoiser run, or one run per row for denoisers built for one row) or, for
/// guidance-distilled denoisers, with the guidance scale as a denoiser input, then decoded by the VAE. Image-to-image starts from
/// the encoded input noised to the strength's step; inpainting additionally re-imposes the noised input outside the mask after every
/// step. Graphs are compiled on first use, per image size (other sizes than the native one rebuild the model through
/// <see cref="TaskModel.DefinitionFor"/>).
/// </summary>
internal sealed class LatentDiffusionGenerator : IImageGenerator
{
    private readonly TaskModel _model;
    private readonly ITokenizer _tokenizer;
    private readonly ITokenizer? _secondTokenizer;
    private readonly NoiseSchedule _schedule;
    private readonly int _contextLength;
    private readonly int _secondContextLength;
    private readonly string? _secondEncoderRole;
    private readonly ITokenizer? _thirdTokenizer;
    private readonly int _thirdContextLength;
    private readonly bool _thirdJoinsSequence;
    private readonly int _contextMaskPadding = -1;
    private readonly int _promptSkip;
    private readonly bool _guidanceRenormalization;
    private readonly string? _promptTemplate;
    private readonly string? _emptyPrompt;
    private readonly bool _embeddedGuidance;
    private readonly int _maxReferences;
    private readonly string? _conditionMode;
    private readonly VisionParameters? _vision;
    private readonly long _conditionPixels;
    private readonly long _referenceArea;
    private readonly string _imagePrompt = "";
    private readonly float _defaultImageGuidance;
    private readonly float _scalingFactor;
    private readonly bool _classifierFree;
    private readonly int _sizeConditions;
    private bool _releaseTextEncoders;
    private (string Prompt, string? Negative, int Rows, IReadOnlyList<RgbImage>? Images, PromptConditioning Conditioning)? _lastConditioning;
    private readonly int _patchSize;
    private readonly int _latentChannels;
    private readonly int _downscale;
    private readonly int _nativeWidth;
    private readonly int _sizeMultiple;
    private readonly int _nativeHeight;
    private readonly int _defaultSteps;
    private readonly float _defaultGuidance;
    private readonly float[] _rgbFactors;
    private readonly int _secondPadId;
    private readonly bool _zeroEmptyNegative;
    private readonly bool _tinyDecoder;
    private readonly bool _tinyEncoder;
    private readonly bool _controlNet;
    private readonly bool _controlLatent;
    /// <summary>FLUX ControlNets loaded (0: none or a UNet ControlNet, which takes one condition per batch row).</summary>
    private readonly int _controlNets;
    private readonly bool _controlPerRow;

    /// <summary>Channels per condition of <see cref="DiffusionGraphs.ControlLatent"/>: the latent channels, plus the mask of an inpainting ControlNet.</summary>
    private readonly int _controlChannels;
    private readonly int[] _controlModes;
    /// <summary>Image size of the VAE activation-range measurement (<see cref="TaskModel.CalibrateActivationPrecision"/>).</summary>
    private const long ProbeSize = 256;
    private const int ProbeSeed = 5;
    private readonly Dictionary<string, CompiledModel> _compiled = new(StringComparer.Ordinal);
    private readonly SemaphoreSlim _gate = new(1, 1);
    private bool _disposed;

    /// <summary>Creates the pipeline for a model (the model stays owned by the caller).</summary>
    /// <param name="model">An image-generation model following <see cref="DiffusionGraphs"/>.</param>
    public LatentDiffusionGenerator(TaskModel model)
    {
        _model = model;
        var description = model.Description;
        _tokenizer = model.CreateTokenizer(ModelComponentRoles.Tokenizer);
        _schedule = NoiseSchedule.FromComponent(description.Component(ModelComponentRoles.Scheduler));
        _promptTemplate = description.Component(ModelComponentRoles.Tokenizer).ConfigValue<string?>(DiffusionConfigKeys.PromptTemplate, null);
        _emptyPrompt = description.Component(ModelComponentRoles.Tokenizer).ConfigValue<string?>(DiffusionConfigKeys.EmptyPrompt, null);
        var textEncoder = description.Component(ModelComponentRoles.TextEncoder);
        _contextLength = textEncoder.ConfigValue(DiffusionConfigKeys.ContextLength, 77);
        _promptSkip = textEncoder.ConfigValue(DiffusionConfigKeys.PromptSkip, 0);
        _conditionPixels = textEncoder.ConfigValue(DiffusionConfigKeys.ConditionPixels, 0L);
        if (_conditionPixels > 0 && textEncoder.Graphs.Contains(WellKnown.VisionEncodeGraph))
        {
            // Qwen-Image-Edit: the language model reads the reference images through its vision tower.
            _vision = VisionParameters.Of(model.Definition);
            _imagePrompt = description.Component(ModelComponentRoles.Tokenizer).ConfigValue(DiffusionConfigKeys.ImagePrompt, "");
        }

        _referenceArea = description.ConfigValue(DiffusionConfigKeys.ReferenceArea, 0L);
        _secondEncoderRole = textEncoder.Graphs.Contains(DiffusionGraphs.TextEncode2) ? ModelComponentRoles.TextEncoder
            : description.TryGetComponent(DiffusionGraphs.SecondTextEncoderRole, out var second) && second.Graphs.Contains(DiffusionGraphs.TextEncode2)
                ? DiffusionGraphs.SecondTextEncoderRole
                : null;
        if (description.TryGetComponent(DiffusionGraphs.SecondTokenizerRole, out var secondTokenizer))
        {
            _secondTokenizer = model.CreateTokenizer(DiffusionGraphs.SecondTokenizerRole);
            _secondContextLength = secondTokenizer.ConfigValue(DiffusionConfigKeys.ContextLength, 512);
        }

        if (description.TryGetComponent(DiffusionGraphs.ThirdTextEncoderRole, out var third) && third.Graphs.Contains(DiffusionGraphs.TextEncode3))
        {
            _thirdTokenizer = model.CreateTokenizer(description.TryGetComponent(DiffusionGraphs.ThirdTokenizerRole, out _)
                ? DiffusionGraphs.ThirdTokenizerRole
                : ModelComponentRoles.Tokenizer);
            _thirdContextLength = description.TryGetComponent(DiffusionGraphs.ThirdTokenizerRole, out var thirdTokenizer)
                ? thirdTokenizer.ConfigValue(DiffusionConfigKeys.ContextLength, 256)
                : third.ConfigValue(DiffusionConfigKeys.ContextLength, 256);
            _thirdJoinsSequence = third.ConfigValue(DiffusionConfigKeys.JoinSequence, false);
        }

        var denoiser = description.Component(ModelComponentRoles.Denoiser);
        _patchSize = denoiser.ConfigValue(DiffusionConfigKeys.PatchSize, 1);
        _guidanceRenormalization = denoiser.ConfigValue(DiffusionConfigKeys.GuidanceRenormalization, false);
        if (model.ComponentGraph(ModelComponentRoles.Denoiser, DiffusionGraphs.Denoise).Inputs.Any(i => i.Name == DiffusionGraphs.ContextMask))
        {
            _contextMaskPadding = denoiser.ConfigValue(DiffusionConfigKeys.ContextMaskPadding, 0);
        }

        _maxReferences = denoiser.ConfigValue(DiffusionConfigKeys.ReferenceImages, 0);
        _conditionMode = model.ComponentGraph(ModelComponentRoles.Denoiser, DiffusionGraphs.Denoise).Inputs.Any(i => i.Name == DiffusionGraphs.ConditionLatent)
            ? denoiser.ConfigValue<string?>(DiffusionConfigKeys.ConditionMode, null)
            : null;
        _embeddedGuidance = model.ComponentGraph(ModelComponentRoles.Denoiser, DiffusionGraphs.Denoise).Inputs.Any(i => i.Name == DiffusionGraphs.Guidance);
        _sizeConditions = model.ComponentGraph(ModelComponentRoles.Denoiser, DiffusionGraphs.Denoise).Inputs.FirstOrDefault(i => i.Name == DiffusionGraphs.SizeConditions)
            is { } sizes ? (int)sizes.Shape[1].Fixed : 0;
        if (_secondEncoderRole is null && model.Definition.Graphs.TryGetValue(DiffusionGraphs.Denoise, out var denoise)
            && denoise.Inputs.Any(input => input.Name == DiffusionGraphs.Pooled)
            && !model.ComponentGraph(ModelComponentRoles.TextEncoder, DiffusionGraphs.TextEncode).Outputs.ContainsKey(DiffusionGraphs.Pooled))
        {
            // An SDXL-style denoiser without the encoder that produces its pooled embedding (e.g. a package converted from a file
            // whose second text encoder was not recognized): fail on load, naming what is missing, instead of on the first image.
            throw new NotSupportedException($"{model.Definition.Name}: the denoiser is conditioned on a pooled text embedding (SDXL), but the model "
                + "has no second text encoder (OpenCLIP bigG with its text projection) to produce it. Import the original checkpoint again with this "
                + "version (it recognizes the second encoder in stable-diffusion.cpp GGUF files), or use a checkpoint that contains both text encoders.");
        }
        _secondPadId = textEncoder.ConfigValue(DiffusionConfigKeys.SecondPadId, -1);
        _zeroEmptyNegative = textEncoder.ConfigValue(DiffusionConfigKeys.ZeroEmptyNegative, false);
        var vae = description.Component(ModelComponentRoles.Vae);
        _latentChannels = vae.ConfigValue(DiffusionConfigKeys.LatentChannels, 4);
        _scalingFactor = vae.ConfigValue(DiffusionConfigKeys.ScalingFactor, 1f);
        _downscale = vae.ConfigValue(DiffusionConfigKeys.Downscale, 8);
        _rgbFactors = vae.Config.TryGetValue(DiffusionConfigKeys.LatentRgbFactors, out var factors)
            ? [.. factors.EnumerateArray().Select(f => f.GetSingle())]
            : [];
        _tinyDecoder = description.TryGetComponent(DiffusionGraphs.TinyVaeRole, out var tiny) && tiny.Graphs.Contains(DiffusionGraphs.TinyVaeDecode);
        _tinyEncoder = tiny is not null && tiny.Graphs.Contains(DiffusionGraphs.TinyVaeEncode);
        _controlNet = description.TryGetComponent(DiffusionGraphs.ControlNetRole, out var controlNet) && controlNet.Graphs.Contains(DiffusionGraphs.DenoiseControl);
        _controlLatent = _controlNet && controlNet!.ConfigValue(DiffusionGraphs.ControlLatentConfigKey, false);
        _controlNets = _controlNet ? controlNet!.ConfigValue(DiffusionGraphs.ControlNetsConfigKey, 0) : 0;
        _controlPerRow = _controlNets > 0 && controlNet!.ConfigValue(DiffusionGraphs.ControlPerRowConfigKey, false);
        _controlChannels = _controlLatent
            && model.ComponentGraph(DiffusionGraphs.ControlNetRole, DiffusionGraphs.DenoiseControl).Inputs.FirstOrDefault(i => i.Name == DiffusionGraphs.ControlLatent) is { } controlInput
            ? (int)controlInput.Shape[1].Fixed
            : 0;
        _controlModes = _controlNets > 0 && controlNet!.Config.TryGetValue(DiffusionGraphs.ControlModesConfigKey, out var modes)
            ? [.. modes.EnumerateArray().Select(m => m.GetInt32())]
            : [];
        _nativeWidth = description.ConfigValue(DiffusionConfigKeys.Width, 512);
        _nativeHeight = description.ConfigValue(DiffusionConfigKeys.Height, 512);
        _sizeMultiple = description.ConfigValue(DiffusionConfigKeys.SizeMultiple, _downscale);
        _defaultSteps = description.ConfigValue(DiffusionConfigKeys.Steps, 25);
        _defaultGuidance = description.ConfigValue(DiffusionConfigKeys.GuidanceScale, 7.5f);
        _defaultImageGuidance = _conditionMode == DiffusionConfigKeys.ConditionImage ? description.ConfigValue(DiffusionConfigKeys.ImageGuidanceScale, 1.5f) : 0f;
        _classifierFree = description.ConfigValue(DiffusionConfigKeys.ClassifierFreeGuidance, true);
        // Models that barely fit (FLUX with bf16 weights on a 32 GB GPU: a 24 GB transformer and a 9.5 GB T5) do not keep the text
        // encoders resident during denoising: they are compiled again (from the cached kernels) for the next request.
        long weightBytes = model.Definition.Weights.Values.Sum(w => w.ByteSize);
        // What the devices can hold for this process (others' use taken off), not their total memory.
        long deviceBytes = model.Options.Devices.Sum(slot => slot.MemoryLimit ?? slot.Device.GetMemoryInfo().Capacity);
        _releaseTextEncoders = deviceBytes > 0 && weightBytes > deviceBytes * 0.8;
        Metadata = TaskClientMetadata.For(model.Definition);
    }

    /// <inheritdoc/>
    public TaskClientMetadata Metadata { get; }

    /// <summary>Whether the ControlNet takes a mask beside the latents (SD3 inpainting ControlNets): the request's image and mask are its input.</summary>
    private bool InpaintingControlNet => _controlChannels > _latentChannels;

    /// <summary>diffusers' default aesthetic score of the prompt's row (SDXL refiner, <c>aesthetic_score</c>).</summary>
    private const float DefaultAestheticScore = 6f;

    /// <summary>diffusers' default aesthetic score of the negative prompt's row (<c>negative_aesthetic_score</c>).</summary>
    private const float DefaultNegativeAestheticScore = 2.5f;

    /// <summary>
    /// Whether the denoiser's added conditioning ends with an aesthetic score instead of the target size (the SDXL refiner: five size
    /// conditions, original size, crop corner and the score, instead of SDXL's six).
    /// </summary>
    private bool Aesthetic => _sizeConditions == 5;

    /// <inheritdoc/>
    public ImageGenerationDefaults Defaults => new(_nativeWidth, _nativeHeight, _defaultSteps, _defaultGuidance, _schedule.Sampler,
        _defaultImageGuidance, Aesthetic ? DefaultAestheticScore : 0f);

    /// <inheritdoc/>
    public ImageGenerationCapabilities Capabilities => new()
    {
        SizeMultiple = _sizeMultiple,
        SupportsClassifierFreeGuidance = _classifierFree && !_embeddedGuidance,
        MaxReferenceImages = _maxReferences,
        SupportsImageGuidance = _conditionMode == DiffusionConfigKeys.ConditionImage,
        SupportsAestheticScore = Aesthetic,
        SupportsTinyAutoencoder = _tinyDecoder,
        SupportsControl = _controlNet,
        ControlNets = _controlNet ? Math.Max(1, _controlNets) : 0,
        ControlModes = _controlModes,
        SupportsInpaintingControl = _controlNet && InpaintingControlNet,
        SupportsControlImageEncoding = _controlNet && _controlLatent && !InpaintingControlNet,
    };

    /// <inheritdoc/>
    public object? GetService(Type serviceType, object? serviceKey = null)
        => TaskServices.Resolve(serviceType, serviceKey, _model, this);

    /// <inheritdoc/>
    /// <remarks>
    /// Compile-only (#1474): compiles the graphs of a plain text-to-image request at the model's native size (the text encoders, the
    /// denoiser and the VAE decoder, whose activation range is measured on the way) and runs nothing through them: a denoising run is far
    /// too long for a load. A request at another size, with an input image, control images, reference images or the tiny autoencoder still
    /// compiles the graphs it needs for that (once per size). Models that do not keep the text encoders resident during denoising (they
    /// barely fit the device) compile only the text encoders, the first stage of a request.
    /// </remarks>
    public Task PrepareAsync(CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return BackgroundCompute.RunAsync(_gate, () =>
        {
            Prepare(cancellationToken);
            return true;
        }, cancellationToken);
    }

    /// <summary>
    /// The component graphs <see cref="Prepare"/> compiles for a model of <paramref name="description"/> (role, graph), in its order: the text
    /// encoders, then the denoiser and the VAE decoder (which a model too large for its devices compiles at its first request instead). Keep in
    /// step with <see cref="Prepare"/>; <see cref="LatentDiffusionGeneratorFactory.EstimateFootprint"/> sizes the model from them.
    /// </summary>
    internal static IEnumerable<(string Role, string Graph)> PreparedGraphs(ModelDescription description)
    {
        yield return (ModelComponentRoles.TextEncoder, DiffusionGraphs.TextEncode);
        if (description.TryGetComponent(ModelComponentRoles.TextEncoder, out var textEncoder) && textEncoder.Graphs.Contains(DiffusionGraphs.TextEncode2))
        {
            yield return (ModelComponentRoles.TextEncoder, DiffusionGraphs.TextEncode2);
        }
        else if (description.TryGetComponent(DiffusionGraphs.SecondTextEncoderRole, out var second) && second.Graphs.Contains(DiffusionGraphs.TextEncode2))
        {
            yield return (DiffusionGraphs.SecondTextEncoderRole, DiffusionGraphs.TextEncode2);
        }

        if (description.TryGetComponent(DiffusionGraphs.ThirdTextEncoderRole, out var third) && third.Graphs.Contains(DiffusionGraphs.TextEncode3))
        {
            yield return (DiffusionGraphs.ThirdTextEncoderRole, DiffusionGraphs.TextEncode3);
        }

        yield return (ModelComponentRoles.Denoiser, DiffusionGraphs.Denoise);
        yield return (ModelComponentRoles.Vae, DiffusionGraphs.VaeDecode);
    }

    /// <summary>Compiles the graphs of a text-to-image request at the native size (<see cref="PrepareAsync"/>, <see cref="PreparedGraphs"/>).</summary>
    private void Prepare(CancellationToken cancellationToken)
    {
        Compiled(ModelComponentRoles.TextEncoder, DiffusionGraphs.TextEncode, null, cancellationToken);
        if (_secondEncoderRole is not null)
        {
            Compiled(_secondEncoderRole, DiffusionGraphs.TextEncode2, null, cancellationToken);
        }

        if (_thirdTokenizer is not null)
        {
            Compiled(DiffusionGraphs.ThirdTextEncoderRole, DiffusionGraphs.TextEncode3, null, cancellationToken);
        }

        if (_releaseTextEncoders)
        {
            return;
        }

        Compiled(ModelComponentRoles.Denoiser, DiffusionGraphs.Denoise, null, cancellationToken);
        Compiled(ModelComponentRoles.Vae, DiffusionGraphs.VaeDecode, null, cancellationToken);
    }

    /// <inheritdoc/>
    public async Task<ImageGenerationResult> GenerateAsync(ImageGenerationRequest request, ImageGenerationOptions? options = null,
        CancellationToken cancellationToken = default)
    {
        ImageGenerationResult? result = null;
        await foreach (var update in GenerateStreamingAsync(request, options, cancellationToken).ConfigureAwait(false))
        {
            result = update.Result ?? result;
        }

        return result ?? throw new InvalidOperationException("Image generation produced no result.");
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Returns at once: the pipeline runs on a background task (<see cref="BackgroundCompute"/>), one generation at a time per client, and
    /// queues its updates for the caller without waiting for them to be consumed.
    /// </remarks>
    public IAsyncEnumerable<ImageGenerationUpdate> GenerateStreamingAsync(ImageGenerationRequest request, ImageGenerationOptions? options = null,
        CancellationToken cancellationToken = default)
        => GenerateStreamingAsync(request, options, null, cancellationToken);

    /// <summary>
    /// <see cref="GenerateStreamingAsync(ImageGenerationRequest, ImageGenerationOptions?, CancellationToken)"/> with a second generator that
    /// finishes the denoising (<see cref="RefinedImageGenerator"/>), or <see langword="null"/> for none.
    /// </summary>
    internal IAsyncEnumerable<ImageGenerationUpdate> GenerateStreamingAsync(ImageGenerationRequest request, ImageGenerationOptions? options,
        LatentDiffusionGenerator? refiner, CancellationToken cancellationToken)
        => BackgroundCompute.StreamAsync(token => GenerateGatedAsync(request, options, refiner, token), cancellationToken);

    private async IAsyncEnumerable<ImageGenerationUpdate> GenerateGatedAsync(ImageGenerationRequest request, ImageGenerationOptions? options,
        LatentDiffusionGenerator? refiner, [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        ObjectDisposedException.ThrowIf(_disposed, this);
        await _gate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            await foreach (var update in GenerateCoreAsync(request, options, refiner, cancellationToken).ConfigureAwait(false))
            {
                yield return update;
            }
        }
        finally
        {
            _gate.Release();
        }
    }

    private async IAsyncEnumerable<ImageGenerationUpdate> GenerateCoreAsync(ImageGenerationRequest request, ImageGenerationOptions? options,
        LatentDiffusionGenerator? refiner, [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        options ??= ImageGenerationOptions.Default;
        var run = Plan(request, options);
        float strength = request.Strength ?? ImageGenerationRequest.DefaultStrength;
        var context = await Task.Run(() => Conditioning(request, run.Rows, cancellationToken), cancellationToken).ConfigureAwait(false);
        bool imageConditioned = _conditionMode == DiffusionConfigKeys.ConditionImage;
        bool inpaintConditioned = _conditionMode == DiffusionConfigKeys.ConditionInpaint;
        // InstructPix2Pix starts from pure noise (its image enters as extra channels); an inpainting UNet at full strength does as well.
        // So does an inpainting ControlNet (the image and mask are its input; diffusers' StableDiffusion3ControlNetInpaintingPipeline).
        bool startsFromImage = request.Image is not null && !imageConditioned && !(inpaintConditioned && strength >= 1f) && run.ControlMask is null;
        var reference = request.Image is null || !(startsFromImage || inpaintConditioned && request.Mask is not null)
            ? null
            : await Task.Run(() => EncodeImage(request.Image, run, cancellationToken: cancellationToken), cancellationToken).ConfigureAwait(false);
        var mask = request.Mask is null || run.ControlMask is not null ? null : LatentMask(request.Mask, run);
        var condition = _conditionMode is null ? null : await Task.Run(() => ConditionLatents(request, run, mask, cancellationToken), cancellationToken).ConfigureAwait(false);
        var references = run.References == 0 ? null : await Task.Run(() => EncodeReferences(request.ReferenceImages!, run, cancellationToken), cancellationToken).ConfigureAwait(false);
        // FLUX ControlNets (except XLabs') take the control images' latents (diffusers encodes them once per call), UNet ControlNets their pixels.
        var control = run.Controls.Count == 0 ? null : await Task.Run(() => ControlInputs(run, cancellationToken), cancellationToken).ConfigureAwait(false);
        var images = new List<RgbImage>(run.Count);
        var timesteps = CreateSampler(run).Timesteps;
        int evaluations = timesteps.Count;
        int start = !startsFromImage ? 0 : CreateSampler(run).StartIndex(run.Steps, strength);
        CheckRefiner(refiner);
        float cutoff = 0f;
        ImageGenerationOptions? refinerOptions = null;
        int refinerSteps = 0;
        int refinerDenoisingSteps = 0;
        if (refiner is not null)
        {
            // diffusers' denoising_end / denoising_start: both stages cut the schedule at the same training timestep; this one runs the
            // timesteps at or above it, the refiner the rest of its own schedule (the same one when both use the same sampler settings).
            float fraction = options.RefinerStart ?? ImageGenerationOptions.DefaultRefinerStart;
            if (fraction is <= 0f or >= 1f)
            {
                throw new ArgumentOutOfRangeException(nameof(options), fraction, "RefinerStart must be in (0, 1).");
            }

            cutoff = MathF.Round(_schedule.TrainSteps - fraction * _schedule.TrainSteps);
            evaluations = Math.Max(start, timesteps.Count(t => t >= cutoff));
            refinerOptions = options with
            {
                Width = run.Width,
                Height = run.Height,
                Steps = run.Steps,
                GuidanceScale = run.Guidance,
                Count = 1,
                InitialNoise = default,
                Seed = run.Seed,
            };
            (refinerSteps, refinerDenoisingSteps) = refiner.RefinementSteps(request, refinerOptions, cutoff);
        }

        int perImage = evaluations - start + refinerSteps;
        // The result reports denoising steps, which differ from the evaluations the updates count for PNDM (#2801).
        int denoisingSteps = CreateSampler(run).StepsIn(start, evaluations) + refinerDenoisingSteps;
        int total = perImage * run.Count;
        for (int image = 0; image < run.Count; image++)
        {
            long seed = run.Seed + image;
            var sampler = CreateSampler(run);
            var noise = InitialNoise(run, image, seed);
            var latents = new float[run.LatentSize];
            if (!startsFromImage)
            {
                for (int i = 0; i < latents.Length; i++)
                {
                    latents[i] = noise[i] * sampler.InitialNoiseScale;
                }
            }
            else if (start >= evaluations)
            {
                reference!.CopyTo(latents, 0);
            }
            else
            {
                sampler.AddNoise(reference, noise, start, latents);
            }

            long stream = 1;
            for (int index = start; index < evaluations; index++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                int step = index;
                var controlStep = control is null ? null : new ControlStep(control,
                    [.. run.Controls.Select(c => ControlActive(c, index - start, evaluations - start) ? c.Scale : 0f)],
                    [.. run.Controls.Select(c => c.Mode)], _controlLatent, PerCondition: _controlNets > 0 && !_controlPerRow);
                var prediction = await Task.Run(() => Denoise(run, context, sampler, step, latents, references, condition, controlStep, cancellationToken), cancellationToken).ConfigureAwait(false);
                long imageSeed = seed;
                long noiseStream = stream++;
                sampler.Step(index, prediction, latents, () => LatentNoise.Draw(imageSeed, noiseStream, latents.Length));
                if (mask is not null && reference is not null && !inpaintConditioned)
                {
                    BlendOutsideMask(sampler, reference, noise, mask, index, evaluations, latents);
                }

                int done = image * perImage + index - start + 1;
                bool preview = run.PreviewInterval > 0 && (_rgbFactors.Length > 0 || _tinyDecoder) && (index - start + 1) % run.PreviewInterval == 0;
                yield return new ImageGenerationUpdate(done, total, Preview: preview ? Preview(sampler.PredictedOriginal ?? latents, run, cancellationToken) : null);
            }

            if (refiner is null)
            {
                images.Add(await Task.Run(() => Decode(run, latents, cancellationToken: cancellationToken), cancellationToken).ConfigureAwait(false));
                continue;
            }

            int before = image * perImage + evaluations - start;
            RgbImage? refined = null;
            await foreach (var update in refiner.RefineAsync(request, refinerOptions! with { Seed = seed }, latents, cutoff, before, total, cancellationToken)
                .ConfigureAwait(false))
            {
                if (update.Result is { } finished)
                {
                    refined = finished.Images[0];
                    continue;
                }

                yield return update;
            }

            images.Add(refined ?? throw new InvalidOperationException("The refiner produced no image."));
        }

        yield return new ImageGenerationUpdate(total, total, new ImageGenerationResult(images, run.Seed) { Steps = denoisingSteps, GuidanceScale = run.Guidance });
    }

    /// <summary>Checks that a refiner (<see cref="RefinedImageGenerator"/>) can continue this generator's latents.</summary>
    internal void CheckRefiner(LatentDiffusionGenerator? refiner)
    {
        if (refiner is null)
        {
            return;
        }

        if (ReferenceEquals(refiner, this))
        {
            throw new NotSupportedException("The refiner must be another latent-diffusion generator (the SDXL refiner for the SDXL base), not the generator itself.");
        }

        if (refiner._latentChannels != _latentChannels || refiner._downscale != _downscale || refiner._patchSize != _patchSize
            || refiner._conditionMode is not null || refiner._maxReferences > 0 || refiner._schedule.IsFlow != _schedule.IsFlow)
        {
            throw new NotSupportedException($"{refiner._model.Definition.Name} cannot refine {_model.Definition.Name}'s latents (another latent space or schedule).");
        }
    }

    /// <summary>
    /// The evaluations a refiner runs (<see cref="RefineAsync"/>) for a request — its schedule's timesteps below <paramref name="cutoff"/> —
    /// and the denoising steps they make up.
    /// </summary>
    private (int Evaluations, int Steps) RefinementSteps(ImageGenerationRequest request, ImageGenerationOptions options, float cutoff)
    {
        var run = Plan(RefinerRequest(request), options);
        var sampler = CreateSampler(run);
        int evaluations = sampler.Timesteps.Count;
        int first = evaluations - sampler.Timesteps.Count(t => t < cutoff);
        return (evaluations - first, sampler.StepsIn(first, evaluations));
    }

    /// <summary>The prompts of a request without its images (a refiner continues latents; it neither encodes nor edits an image).</summary>
    private static ImageGenerationRequest RefinerRequest(ImageGenerationRequest request)
        => request with { Image = null, Mask = null, ReferenceImages = null, Controls = null };

    /// <summary>
    /// Continues another generator's latents as its refiner (diffusers' <c>denoising_start</c>): the timesteps of this model's schedule below
    /// <paramref name="cutoff"/> on its own conditioning, then this model's VAE decode. Reports steps from <paramref name="before"/> of
    /// <paramref name="total"/>; the last update carries the image.
    /// </summary>
    private async IAsyncEnumerable<ImageGenerationUpdate> RefineAsync(ImageGenerationRequest request, ImageGenerationOptions options, float[] latents,
        float cutoff, int before, int total, [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        await _gate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            var prompts = RefinerRequest(request);
            var run = Plan(prompts, options);
            if (run.LatentSize != latents.Length)
            {
                throw new ArgumentException($"The latents have {latents.Length} values; the refiner's {run.Width}x{run.Height} run needs {run.LatentSize}.", nameof(latents));
            }

            var context = await Task.Run(() => Conditioning(prompts, run.Rows, cancellationToken), cancellationToken).ConfigureAwait(false);
            var sampler = CreateSampler(run);
            int evaluations = sampler.Timesteps.Count;
            int first = evaluations - sampler.Timesteps.Count(t => t < cutoff);
            var state = (float[])latents.Clone();
            long stream = 1L << 32;
            for (int index = first; index < evaluations; index++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                int step = index;
                var prediction = await Task.Run(() => Denoise(run, context, sampler, step, state, null, null, null, cancellationToken), cancellationToken).ConfigureAwait(false);
                long seed = run.Seed;
                long noiseStream = stream++;
                sampler.Step(index, prediction, state, () => LatentNoise.Draw(seed, noiseStream, state.Length));
                bool preview = run.PreviewInterval > 0 && (_rgbFactors.Length > 0 || _tinyDecoder) && (index - first + 1) % run.PreviewInterval == 0;
                yield return new ImageGenerationUpdate(before + index - first + 1, total, Preview: preview ? Preview(sampler.PredictedOriginal ?? state, run, cancellationToken) : null);
            }

            var image = await Task.Run(() => Decode(run, state, cancellationToken: cancellationToken), cancellationToken).ConfigureAwait(false);
            yield return new ImageGenerationUpdate(before + evaluations - first, total, new ImageGenerationResult([image], run.Seed) { Steps = sampler.StepsIn(first, evaluations), GuidanceScale = run.Guidance });
        }
        finally
        {
            _gate.Release();
        }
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
        _gate.Dispose();
    }

    private DiffusionRun Plan(ImageGenerationRequest request, ImageGenerationOptions options)
    {
        int references = request.ReferenceImages?.Count ?? 0;
        if (references > _maxReferences)
        {
            throw new NotSupportedException(_maxReferences == 0
                ? $"{_model.Definition.Name} does not edit images (no reference images); use Image for image-to-image."
                : $"{_model.Definition.Name} takes at most {_maxReferences} reference image(s); {references} were given.");
        }

        IReadOnlyList<ControlCondition> conditions = request.Controls ?? [];

        var sizeSource = request.Image ?? (references > 0 ? request.ReferenceImages![_referenceArea > 0 ? references - 1 : 0] : null) ?? conditions.FirstOrDefault()?.Image;
        int width = options.Width ?? sizeSource?.Width ?? _nativeWidth;
        int height = options.Height ?? sizeSource?.Height ?? _nativeHeight;
        if (options.Width is null && options.Height is null && request.Image is null && references > 0 && _referenceArea > 0)
        {
            // Qwen-Image-Edit: about 1024 · 1024 pixels at the last reference image's aspect ratio, sides rounded to 32.
            (width, height) = FitArea(_referenceArea, sizeSource!.Width, sizeSource.Height);
        }
        else if (options.Width is null && options.Height is null && sizeSource is not null)
        {
            // An input image of any size is generated at the nearest size the network accepts; editing models (transformers) take
            // multiples of their token size, as their pipelines round reference images; so do transformers taking a control image (FLUX).
            int multiple = request.Image is null && (conditions.Count == 0 || (_controlNets > 0 && !_controlPerRow)) ? _downscale * _patchSize : _downscale * 8;
            width = Math.Max(multiple, width / multiple * multiple);
            height = Math.Max(multiple, height / multiple * multiple);
        }

        int steps = options.Steps ?? _defaultSteps;
        ArgumentOutOfRangeException.ThrowIfLessThan(steps, 1, nameof(options));
        ArgumentOutOfRangeException.ThrowIfLessThan(options.Count, 1, nameof(options));
        if (request.Mask is not null && request.Image is null)
        {
            throw new ArgumentException("Inpainting needs ImageGenerationRequest.Image as well as the mask.", nameof(request));
        }

        RgbImage? controlMask = null;
        if (InpaintingControlNet && request.Mask is not null)
        {
            // An inpainting ControlNet takes the request's image and mask as its condition; one condition on that same image sets its scale and
            // step range.
            if (conditions.Count > 1 || conditions.Count == 1 && !ReferenceEquals(conditions[0]?.Image, request.Image))
            {
                throw new ArgumentException($"{_model.Definition.Name}'s ControlNet is an inpainting ControlNet: give the image to inpaint as "
                    + "ImageGenerationRequest.Image with the Mask, not a control image as well (a condition may only repeat that image to set its "
                    + "scale and step range).", nameof(request));
            }

            conditions = [conditions.Count == 1 ? conditions[0] : new ControlCondition(request.Image!)];
            controlMask = request.Mask;
        }
        else if (InpaintingControlNet && conditions.Count > 0)
        {
            throw new ArgumentException($"{_model.Definition.Name}'s ControlNet is an inpainting ControlNet: give the image to inpaint as ImageGenerationRequest.Image "
                + "and the region to regenerate as Mask (white), not a control image.", nameof(request));
        }

        if (conditions.Count > 0 && !_controlNet)
        {
            throw new NotSupportedException($"{_model.Definition.Name} has no ControlNet: load one as its '{DiffusionGraphs.ControlNetRole}' auxiliary source to use a control image.");
        }

        var resolved = ResolveControls(conditions);
        // One ControlNet run for several conditions needs the graph built for that many passes.
        long controlPasses = _controlNets == 1 && resolved.Count > 1 ? resolved.Count : 0;

        if (options.TinyAutoencoder && !_tinyDecoder)
        {
            throw new NotSupportedException($"{_model.Definition.Name} has no tiny autoencoder: load one (TAESD) as its '{DiffusionGraphs.TinyVaeRole}' auxiliary source.");
        }

        float guidance = options.GuidanceScale ?? _defaultGuidance;
        float imageGuidance = _conditionMode == DiffusionConfigKeys.ConditionImage ? options.ImageGuidanceScale ?? _defaultImageGuidance : 0f;
        if (_conditionMode == DiffusionConfigKeys.ConditionImage && (request.Image is null || request.Mask is not null))
        {
            throw new ArgumentException($"{_model.Definition.Name} edits an image by an instruction: give ImageGenerationRequest.Image (and no mask).", nameof(request));
        }

        if (_conditionMode == DiffusionConfigKeys.ConditionInpaint && request.Image is null)
        {
            throw new ArgumentException($"{_model.Definition.Name} is an inpainting model: give ImageGenerationRequest.Image (and Mask).", nameof(request));
        }

        var run = new DiffusionRun
        {
            Width = width,
            Height = height,
            LatentWidth = width / _downscale,
            LatentHeight = height / _downscale,
            LatentChannels = _latentChannels,
            Steps = steps,
            Guidance = guidance,
            Guided = guidance > 1f && _classifierFree && !_embeddedGuidance && imageGuidance is 0f or >= 1f,
            ImageGuidance = imageGuidance,
            AestheticScore = options.AestheticScore ?? DefaultAestheticScore,
            NegativeAestheticScore = options.NegativeAestheticScore ?? DefaultNegativeAestheticScore,
            Seed = options.Seed ?? Random.Shared.NextInt64(1L << 53),
            Count = options.Count,
            Sampler = options.Sampler ?? _schedule.Sampler,
            PreviewInterval = options.PreviewInterval,
            TinyAutoencoder = options.TinyAutoencoder,
            Controls = resolved,
            ControlMask = controlMask,
            InitialNoise = options.InitialNoise,
            References = references,
            Dimensions = RunDimensions(width, height, references, controlPasses),
        };
        if (!run.InitialNoise.IsEmpty && run.InitialNoise.Length < run.LatentSize * run.Count)
        {
            throw new ArgumentException($"InitialNoise has {run.InitialNoise.Length} values; {run.Count} image(s) of {run.LatentSize} need {run.LatentSize * run.Count}.", nameof(options));
        }

        return run;
    }

    /// <summary>
    /// The conditioning of a request, reused when the prompts are those of the previous request. Models that barely fit the device
    /// hold either the text encoders or the denoiser: the other components are released before encoding and the encoders after it.
    /// </summary>
    private PromptConditioning Conditioning(ImageGenerationRequest request, int rows, CancellationToken cancellationToken)
    {
        if (_lastConditioning is { } last && last.Prompt == request.Prompt && last.Negative == request.NegativePrompt && last.Rows == rows
            && (_vision is null || ReferenceEquals(last.Images, request.ReferenceImages)))
        {
            return last.Conditioning;
        }

        if (_releaseTextEncoders)
        {
            foreach (string key in _compiled.Keys.Where(k => !IsTextGraph(k)).ToList())
            {
                Release(key);
            }
        }

        var conditioning = EncodePrompts(request, rows, cancellationToken);
        if (_releaseTextEncoders)
        {
            Release(DiffusionGraphs.TextEncode);
            Release(DiffusionGraphs.TextEncode2);
            Release(DiffusionGraphs.TextEncode3);
            Release(WellKnown.VisionEncodeGraph);
        }

        _lastConditioning = (request.Prompt, request.NegativePrompt, rows, request.ReferenceImages, conditioning);
        return conditioning;
    }

    /// <summary>The text conditioning: the negative prompt's row first when guided, then the prompt's.</summary>
    private PromptConditioning EncodePrompts(ImageGenerationRequest request, int rows, CancellationToken cancellationToken)
    {
        var pictures = request.ReferenceImages is { Count: > 0 } references && _vision is not null ? EncodePictures(references, cancellationToken) : null;
        var conditional = EncodePrompt(request.Prompt, cancellationToken, pictures);
        if (rows == 1)
        {
            return conditional;
        }

        var unconditional = request.NegativePrompt is null && _zeroEmptyNegative ? conditional.Zeros() : EncodePrompt(request.NegativePrompt ?? "", cancellationToken, pictures);
        // Image guidance (InstructPix2Pix): the instruction's row, then the negative prompt's twice (with and without the image).
        return rows == 3 ? conditional.Append(unconditional).Append(unconditional) : unconditional.Append(conditional);
    }

    /// <summary>
    /// One prompt's conditioning: the hidden states of the text encoders joined per token (SDXL: both CLIP encoders; FLUX: only the
    /// T5 encoder has them), a third encoder's appended along the sequence when it says so (SD3's T5), and the pooled embeddings of all
    /// encoders concatenated in order (SDXL: the OpenCLIP one; FLUX: the CLIP one; SD3: CLIP-L then CLIP-G).
    /// </summary>
    private PromptConditioning EncodePrompt(string prompt, CancellationToken cancellationToken, ImagePrompt? pictures = null)
    {
        if (prompt.Length == 0 && _emptyPrompt is not null)
        {
            prompt = _emptyPrompt;
        }

        ImageRows? imageRows = null;
        var (tokens, length) = pictures is null ? PromptTokens(_tokenizer, _contextLength, prompt, _promptTemplate) : PictureTokens(prompt, pictures, out imageRows);
        var (hidden, pooled) = RunTextEncoder(ModelComponentRoles.TextEncoder, DiffusionGraphs.TextEncode, tokens, length, cancellationToken, imageRows);
        int rows = tokens.Length;
        if (_promptSkip > 0 && hidden is not null)
        {
            // The template's leading tokens (Qwen-Image's system prompt) condition the prompt's hidden states but are not part of the context.
            int width = hidden.Length / rows;
            hidden = hidden.AsSpan(_promptSkip * width).ToArray();
            rows -= _promptSkip;
            length = Math.Max(0, length - _promptSkip);
        }

        if (_secondEncoderRole is not null)
        {
            int[] secondTokens;
            if (_secondTokenizer is not null)
            {
                (secondTokens, _) = PromptTokens(_secondTokenizer, _secondContextLength, prompt);
            }
            else
            {
                secondTokens = (int[])tokens.Clone();
                int end = Array.IndexOf(secondTokens, _tokenizer.EosId ?? secondTokens[^1]);
                if (_secondPadId >= 0 && end >= 0)
                {
                    secondTokens.AsSpan(end + 1).Fill(_secondPadId);
                }
            }

            var (secondHidden, secondPooled) = RunTextEncoder(_secondEncoderRole, DiffusionGraphs.TextEncode2, secondTokens, secondTokens.Length, cancellationToken);
            (hidden, rows) = Join(hidden, rows, secondHidden, secondTokens.Length, sequence: false);
            pooled = Concat(pooled, secondPooled);
        }

        if (_thirdTokenizer is not null)
        {
            var (thirdTokens, thirdLength) = PromptTokens(_thirdTokenizer, _thirdContextLength, prompt);
            var (thirdHidden, thirdPooled) = RunTextEncoder(DiffusionGraphs.ThirdTextEncoderRole, DiffusionGraphs.TextEncode3, thirdTokens, thirdLength, cancellationToken);
            (hidden, rows) = Join(hidden, rows, thirdHidden, thirdTokens.Length, _thirdJoinsSequence);
            pooled = Concat(pooled, thirdPooled);
        }

        float[]? mask = null;
        if (_contextMaskPadding >= 0)
        {
            // A masked denoiser (one per-token encoder): the prompt's tokens and the configured number of padding tokens stay visible.
            mask = new float[rows];
            mask.AsSpan(0, Math.Min(rows, length + _contextMaskPadding)).Fill(1f);
        }

        return new PromptConditioning(hidden ?? throw new InvalidOperationException("No text encoder produces hidden states."), pooled, mask);
    }

    /// <summary>
    /// The language model's view of the reference images (Qwen-Image-Edit): each image resized to <see cref="_conditionPixels"/> pixels (its
    /// aspect ratio kept, sides multiples of 32), preprocessed and run through the vision tower.
    /// </summary>
    private ImagePrompt EncodePictures(IReadOnlyList<RgbImage> images, CancellationToken cancellationToken)
    {
        var encoder = VisionEncoder.FromCompiled(_model.Definition, Compiled(ModelComponentRoles.TextEncoder, WellKnown.VisionEncodeGraph, null, cancellationToken),
            _contextLength - _promptSkip, new Qwen35Multimodal());
        var preprocessed = new List<PreprocessedImage>(images.Count);
        var embeddings = new List<float[]>(images.Count);
        foreach (var image in images)
        {
            var (width, height) = FitArea(_conditionPixels, image.Width, image.Height);
            var planes = new float[3 * image.Width * image.Height];
            image.ToPlanar(planes, 0f, 1f);
            var condition = RgbImage.FromPlanar(PlanarResize.Resize(planes, 3, image.Height, image.Width, height, width, lanczos: true), width, height, 0f, 1f);
            var pre = encoder.Preprocess(condition);
            preprocessed.Add(pre);
            embeddings.Add(encoder.EncodeToArray(pre));
        }

        return new ImagePrompt(preprocessed, embeddings);
    }

    /// <summary>
    /// The templated prompt with the image labels and placeholders before the prompt, the placeholders expanded to the images' rows (their
    /// M-RoPE positions and embeddings in <paramref name="rows"/>), padded to the encoder's rows.
    /// </summary>
    private (int[] Ids, int Length) PictureTokens(string prompt, ImagePrompt pictures, out ImageRows rows)
    {
        string template = _promptTemplate ?? "{prompt}";
        int at = template.IndexOf("{prompt}", StringComparison.Ordinal);
        var labels = new System.Text.StringBuilder();
        for (int n = 1; n <= pictures.Images.Count; n++)
        {
            labels.Append(_imagePrompt.Replace("{n}", n.ToString(System.Globalization.CultureInfo.InvariantCulture), StringComparison.Ordinal));
        }

        int[] ids = [.. _tokenizer.Encode(template[..at] + labels, addSpecial: false, parseSpecial: true),
            .. _tokenizer.Encode(prompt, addSpecial: false, parseSpecial: false),
            .. _tokenizer.Encode(template[(at + "{prompt}".Length)..], addSpecial: false, parseSpecial: true)];
        int? Lookup(string text)
        {
            var token = _tokenizer.Encode(text, addSpecial: false, parseSpecial: true);
            return token.Length == 1 ? token[0] : null;
        }

        var assembled = new Qwen35Multimodal().Assemble(new MultimodalContext(_model.Definition, Lookup), ids, pictures.Images, 0);
        int total = _contextLength;
        if (assembled.Length > total)
        {
            throw new NotSupportedException($"The prompt with its {pictures.Images.Count} image(s) takes {assembled.Length} rows, more than the text encoder's {total} "
                + $"(the template's {_promptSkip} and {total - _promptSkip} for the prompt and the images): use fewer or smaller images or a shorter prompt.");
        }

        int axes = assembled.PositionAxes;
        int width = _vision!.EmbeddingWidth;
        var tokens = new int[total];
        var positions = new int[total * axes];
        var embeddings = new float[(long)total * width];
        var mask = new float[total];
        int pad = _tokenizer.PadId ?? _tokenizer.EosId ?? 0;
        for (int row = 0; row < total; row++)
        {
            if (row >= assembled.Length)
            {
                tokens[row] = pad;
                positions.AsSpan(row * axes, Math.Min(axes, 3)).Fill(assembled.NextPosition + row - assembled.Length);
                continue;
            }

            tokens[row] = assembled.Tokens[row];
            assembled.Positions.AsSpan(row * axes, axes).CopyTo(positions.AsSpan(row * axes));
            if (assembled.ImageIndex[row] >= 0)
            {
                pictures.Embeddings[assembled.ImageIndex[row]].AsSpan(assembled.ImageRow[row] * width, width).CopyTo(embeddings.AsSpan(row * width));
                mask[row] = 1f;
            }
        }

        rows = new ImageRows(positions, embeddings, mask);
        return (tokens, assembled.Length);
    }

    /// <summary>The size of the image with the given aspect ratio of about <paramref name="area"/> pixels, sides rounded to multiples of 32 (diffusers' calculate_dimensions).</summary>
    private static (int Width, int Height) FitArea(long area, int width, int height)
    {
        double ratio = (double)width / height;
        double w = Math.Sqrt(area * ratio);
        double h = w / ratio;
        return ((int)Math.Round(w / 32) * 32, (int)Math.Round(h / 32) * 32);
    }

    private static float[]? Concat(float[]? first, float[]? second)
        => first is null ? second : second is null ? first : [.. first, .. second];

    /// <summary>
    /// Joins two encoders' hidden states (either may be absent): per token ([L, D1 + D2]), or along the sequence with the narrower rows
    /// zero-padded to the wider width ([L1 + L2, max(D1, D2)]). Returns the joined states and their row count.
    /// </summary>
    private static (float[]? Hidden, int Rows) Join(float[]? first, int firstRows, float[]? second, int secondRows, bool sequence)
    {
        if (first is null || second is null)
        {
            return first is null ? (second, secondRows) : (first, firstRows);
        }

        int a = first.Length / firstRows;
        int b = second.Length / secondRows;
        if (sequence)
        {
            int width = Math.Max(a, b);
            var joined = new float[(firstRows + secondRows) * width];
            for (int row = 0; row < firstRows; row++)
            {
                first.AsSpan(row * a, a).CopyTo(joined.AsSpan(row * width));
            }

            for (int row = 0; row < secondRows; row++)
            {
                second.AsSpan(row * b, b).CopyTo(joined.AsSpan((firstRows + row) * width));
            }

            return (joined, firstRows + secondRows);
        }

        if (firstRows != secondRows)
        {
            throw new NotSupportedException($"The text encoders' hidden states have different lengths ({firstRows}, {secondRows}).");
        }

        int rows = firstRows;
        var context = new float[rows * (a + b)];
        for (int row = 0; row < rows; row++)
        {
            first.AsSpan(row * a, a).CopyTo(context.AsSpan(row * (a + b)));
            second.AsSpan(row * b, b).CopyTo(context.AsSpan(row * (a + b) + a));
        }

        return (context, rows);
    }

    /// <summary>Runs a text graph on one padded prompt of <paramref name="length"/> tokens (the mask input, if any, marks them).</summary>
    private (float[]? Hidden, float[]? Pooled) RunTextEncoder(string role, string graph, int[] tokens, int length, CancellationToken cancellationToken, ImageRows? imageRows = null)
    {
        var encoder = Compiled(role, graph, null, cancellationToken);
        encoder.SetInput<int>(encoder.Graph.Inputs.Single(i => i.Name == DiffusionGraphs.Tokens), tokens);
        if (encoder.Graph.Inputs.FirstOrDefault(i => i.Name == "positions") is { } positionsInput)
        {
            // A vision-language text encoder: M-RoPE positions, and the image rows' embeddings (none: the rows' own indices, no image rows).
            int axes = (int)positionsInput.Shape[1].Fixed;
            var rowPositions = imageRows?.Positions;
            if (rowPositions is null)
            {
                rowPositions = new int[tokens.Length * axes];
                for (int row = 0; row < tokens.Length; row++)
                {
                    rowPositions.AsSpan(row * axes, Math.Min(axes, 3)).Fill(row);
                }
            }

            encoder.SetInput<int>(positionsInput, rowPositions);
            encoder.SetInput<float>(encoder.Graph.Inputs.Single(i => i.Name == "embeddings"), imageRows?.Embeddings ?? new float[tokens.Length * (int)encoder.Graph.Inputs.Single(i => i.Name == "embeddings").Shape[1].Fixed]);
            encoder.SetInput<float>(encoder.Graph.Inputs.Single(i => i.Name == "embedding_mask"), imageRows?.Mask ?? new float[tokens.Length]);
        }

        if (encoder.Graph.Inputs.FirstOrDefault(i => i.Name == DiffusionGraphs.TokenMask) is { } maskInput)
        {
            var mask = new float[tokens.Length];
            mask.AsSpan(0, Math.Min(length, tokens.Length)).Fill(1f);
            encoder.SetInput<float>(maskInput, mask);
        }

        var parameters = new RunParameters();
        encoder.Run(parameters);
        return (Output(encoder, DiffusionGraphs.Hidden, parameters), Output(encoder, DiffusionGraphs.Pooled, parameters));
    }

    private static float[]? Output(CompiledModel model, string name, RunParameters parameters)
    {
        if (!model.Graph.Outputs.ContainsKey(name))
        {
            return null;
        }

        var values = new float[model.OutputShape(name, parameters).Aggregate(1L, (a, b) => a * b)];
        model.GetOutput<float>(name, values);
        return values;
    }

    /// <summary>Graph dimensions of a run: null at the native size without reference images or extra control passes.</summary>
    private Dictionary<string, long>? RunDimensions(int width, int height, int references, long controlPasses)
    {
        if (width == _nativeWidth && height == _nativeHeight && references == 0 && controlPasses == 0)
        {
            return null;
        }

        var dimensions = new Dictionary<string, long> { [DiffusionGraphs.Height] = height, [DiffusionGraphs.Width] = width };
        if (references > 0)
        {
            dimensions[DiffusionGraphs.References] = references;
        }

        if (controlPasses > 0)
        {
            dimensions[DiffusionGraphs.Controls] = controlPasses;
        }

        return dimensions;
    }

    /// <summary>
    /// The run's control conditions with scales and modes resolved against the options and checked against the loaded ControlNets: one per
    /// condition, or for a multi-ControlNet set one per ControlNet (those without a condition idle at scale 0).
    /// </summary>
    private List<ResolvedControl> ResolveControls(IReadOnlyList<ControlCondition> conditions)
    {
        if (conditions.Count == 0)
        {
            return [];
        }

        if (_controlNets == 0 && conditions.Count > 1)
        {
            throw new NotSupportedException($"{_model.Definition.Name}'s ControlNet takes one control image; for several conditions (multi-ControlNet) load "
                + $"one ControlNet per condition (auxiliary roles '{DiffusionGraphs.ControlNetRole}', '{DiffusionGraphs.ControlNetRole}:2', ...).");
        }

        if (_controlNets > 1 && conditions.Count > _controlNets)
        {
            throw new ArgumentException($"{conditions.Count} control conditions for {_controlNets} ControlNets: condition k runs ControlNet k.", nameof(conditions));
        }

        var resolved = new List<ResolvedControl>();
        for (int k = 0; k < conditions.Count; k++)
        {
            var condition = conditions[k] ?? throw new ArgumentException("A control condition is null.", nameof(conditions));
            ArgumentNullException.ThrowIfNull(condition.Image, nameof(conditions));
            int modes = _controlModes.Length == 0 ? 0 : _controlModes[_controlNets == 1 ? 0 : k];
            int? mode = condition.Mode;
            if (modes > 0 && mode is null)
            {
                throw new ArgumentException($"ControlNet {k + 1} of {_model.Definition.Name} is a union ControlNet with {modes} control modes: set "
                    + "the condition's Mode to the image's mode, as the ControlNet's model card numbers them.", nameof(conditions));
            }

            if (modes > 0 && (mode < 0 || mode >= modes))
            {
                throw new ArgumentOutOfRangeException(nameof(conditions), $"Control mode {mode} is outside the union ControlNet's {modes} modes (0 to {modes - 1}).");
            }

            float start = condition.Start ?? 0f;
            float end = condition.End ?? 1f;
            CheckControlRange(start, end, $"Control condition {k + 1}'s Start", "End");
            var encoding = condition.Encoding ?? ControlImageEncoding.Signed;
            if (!Enum.IsDefined(encoding))
            {
                throw new ArgumentOutOfRangeException(nameof(conditions), $"Control condition {k + 1} has an unknown Encoding ({(int)encoding}).");
            }

            if (encoding != ControlImageEncoding.Signed && (!_controlLatent || InpaintingControlNet))
            {
                throw new NotSupportedException($"Control condition {k + 1} asks for the {encoding} control image encoding, but {_model.Definition.Name}'s "
                    + (InpaintingControlNet ? "ControlNet is an inpainting ControlNet" : "ControlNet takes the control image's pixels, not its VAE latents")
                    + $"; only {ControlImageEncoding.Signed} applies.");
            }

            resolved.Add(new ResolvedControl(condition.Image, condition.Scale ?? 1f, modes > 0 ? mode!.Value : 0, start, end, encoding));
        }

        for (int k = resolved.Count; k < _controlNets; k++)
        {
            resolved.Add(new ResolvedControl(null, 0f, 0));
        }

        return resolved;
    }

    /// <summary>
    /// The control inputs of every condition, concatenated: the VAE latents of each control image (FLUX ControlNets) or its pixels (UNet and
    /// XLabs ControlNets); zeros for idle ControlNets.
    /// </summary>
    private float[] ControlInputs(DiffusionRun run, CancellationToken cancellationToken)
    {
        int size = _controlLatent ? _controlChannels * run.LatentWidth * run.LatentHeight : 3 * run.Width * run.Height;
        var inputs = new float[size * run.Controls.Count];
        for (int k = 0; k < run.Controls.Count; k++)
        {
            if (run.Controls[k].Image is not { } image)
            {
                continue;
            }

            var values = run.ControlMask is { } mask ? InpaintControlLatents(image, mask, run, cancellationToken)
                : _controlLatent ? EncodeImage(image, run, lanczos: true, tiny: false, cancellationToken, run.Controls[k].Encoding) : ControlPixels(image, run);
            values.CopyTo(inputs, k * size);
        }

        return inputs;
    }

    /// <summary>A prompt's padded ids (<see cref="PromptTokenizer"/>) and the number of prompt tokens before the padding.</summary>
    private static (int[] Ids, int Length) PromptTokens(ITokenizer tokenizer, int contextLength, string prompt, string? template = null)
    {
        int[] ids = PromptTokenizer.Tokenize(tokenizer, contextLength, prompt, out int count, template);
        return (ids, count);
    }

    private float[] Denoise(DiffusionRun run, PromptConditioning conditioning, DiffusionSampler sampler, int index, float[] latents, float[]? references, float[]? condition,
        ControlStep? control, CancellationToken cancellationToken)
    {
        var denoiser = control is null
            ? Compiled(ModelComponentRoles.Denoiser, DiffusionGraphs.Denoise, run.Dimensions, cancellationToken)
            : Compiled(DiffusionGraphs.ControlNetRole, DiffusionGraphs.DenoiseControl, run.Dimensions, cancellationToken);
        int rows = run.Rows;
        var batchDim = Input(denoiser, DiffusionGraphs.Latent).Shape[0];
        // A symbolic batch runs every row of a step at once, up to the component's bound (three rows for image guidance).
        long bound = _model.Description.Component(ModelComponentRoles.Denoiser).SymbolBounds.GetValueOrDefault(DiffusionGraphs.BatchSymbol, rows);
        int perRun = batchDim.IsSymbolic ? (int)Math.Min(rows, Math.Max(1, bound)) : (int)batchDim.Fixed;
        var output = new float[run.LatentSize * rows];
        if (perRun >= rows)
        {
            RunDenoiser(denoiser, run, conditioning, sampler, index, latents, references, condition, control, 0, rows, output);
        }
        else
        {
            // A denoiser built for fewer rows (a fixed batch of one) runs once per row of a guided step.
            for (int row = 0; row < rows; row += perRun)
            {
                int count = Math.Min(perRun, rows - row);
                RunDenoiser(denoiser, run, conditioning, sampler, index, latents, references, condition, control, row, count, output.AsSpan(row * run.LatentSize, count * run.LatentSize));
            }
        }

        if (!run.Guided)
        {
            return output;
        }

        var guided = new float[run.LatentSize];
        if (rows == 3)
        {
            // InstructPix2Pix: rows are the instruction with the image, the empty prompt with the image, the empty prompt without it.
            for (int i = 0; i < guided.Length; i++)
            {
                float text = output[i];
                float image = output[run.LatentSize + i];
                float neither = output[2 * run.LatentSize + i];
                guided[i] = neither + run.Guidance * (text - image) + run.ImageGuidance * (image - neither);
            }

            return guided;
        }

        for (int i = 0; i < guided.Length; i++)
        {
            float unconditional = output[i];
            float conditional = output[run.LatentSize + i];
            guided[i] = unconditional + run.Guidance * (conditional - unconditional);
        }

        if (_guidanceRenormalization)
        {
            RenormalizePerToken(guided, output.AsSpan(run.LatentSize, run.LatentSize), run);
        }

        return guided;
    }

    /// <summary>
    /// Scales the guided prediction of every token (a patch of <see cref="_patchSize"/>² latent pixels over all channels) to the norm
    /// of the conditional prediction of that token, as diffusers' Qwen-Image pipelines do on their packed latents.
    /// </summary>
    private void RenormalizePerToken(float[] guided, ReadOnlySpan<float> conditional, DiffusionRun run)
    {
        int p = _patchSize;
        int rows = run.LatentHeight / p;
        int columns = run.LatentWidth / p;
        int plane = run.LatentHeight * run.LatentWidth;
        for (int row = 0; row < rows; row++)
        {
            for (int column = 0; column < columns; column++)
            {
                double conditionalSquares = 0;
                double guidedSquares = 0;
                for (int c = 0; c < run.LatentChannels; c++)
                {
                    for (int dy = 0; dy < p; dy++)
                    {
                        int offset = c * plane + (row * p + dy) * run.LatentWidth + column * p;
                        for (int dx = 0; dx < p; dx++)
                        {
                            conditionalSquares += conditional[offset + dx] * (double)conditional[offset + dx];
                            guidedSquares += guided[offset + dx] * (double)guided[offset + dx];
                        }
                    }
                }

                float scale = guidedSquares > 0 ? (float)(Math.Sqrt(conditionalSquares) / Math.Sqrt(guidedSquares)) : 1f;
                for (int c = 0; c < run.LatentChannels; c++)
                {
                    for (int dy = 0; dy < p; dy++)
                    {
                        int offset = c * plane + (row * p + dy) * run.LatentWidth + column * p;
                        for (int dx = 0; dx < p; dx++)
                        {
                            guided[offset + dx] *= scale;
                        }
                    }
                }
            }
        }
    }

    /// <summary>One denoiser run over <paramref name="rows"/> conditioning rows starting at <paramref name="firstRow"/>.</summary>
    private static void RunDenoiser(CompiledModel denoiser, DiffusionRun run, PromptConditioning conditioning, DiffusionSampler sampler, int index,
        float[] latents, float[]? references, float[]? condition, ControlStep? control, int firstRow, int rows, Span<float> output)
    {
        float scale = sampler.ModelInputScale(index);
        var input = new float[run.LatentSize * rows];
        for (int row = 0; row < rows; row++)
        {
            for (int i = 0; i < latents.Length; i++)
            {
                input[row * run.LatentSize + i] = latents[i] * scale;
            }
        }

        int totalRows = run.Rows;
        int contextRow = conditioning.Context.Length / totalRows;
        denoiser.SetInput<float>(Input(denoiser, DiffusionGraphs.Latent), input);
        denoiser.SetInput<float>(Input(denoiser, DiffusionGraphs.Timestep), Enumerable.Repeat(sampler.Timesteps[index], rows).ToArray());
        denoiser.SetInput<float>(Input(denoiser, DiffusionGraphs.Context), conditioning.Context.AsSpan(firstRow * contextRow, rows * contextRow).ToArray());
        if (denoiser.Graph.Inputs.Any(i => i.Name == DiffusionGraphs.Pooled))
        {
            var pooled = conditioning.Pooled ?? throw new InvalidOperationException("The denoiser needs a pooled text embedding, which no text encoder produced.");
            int pooledRow = pooled.Length / totalRows;
            denoiser.SetInput<float>(Input(denoiser, DiffusionGraphs.Pooled), pooled.AsSpan(firstRow * pooledRow, rows * pooledRow).ToArray());
        }

        if (denoiser.Graph.Inputs.Any(i => i.Name == DiffusionGraphs.ContextMask))
        {
            var mask = conditioning.Mask ?? throw new InvalidOperationException("The denoiser needs a context mask, which the conditioning lacks.");
            int maskRow = mask.Length / totalRows;
            denoiser.SetInput<float>(Input(denoiser, DiffusionGraphs.ContextMask), mask.AsSpan(firstRow * maskRow, rows * maskRow).ToArray());
        }

        if (denoiser.Graph.Inputs.FirstOrDefault(i => i.Name == DiffusionGraphs.SizeConditions) is { } sizeInput)
        {
            // Original size = target size = the output size, no crop (diffusers' defaults). The SDXL refiner's five conditions end with
            // the aesthetic score instead of the target size: the negative prompt's (the first row of a guided step) and the prompt's.
            int conditions = (int)sizeInput.Shape[1].Fixed;
            var sizes = new float[conditions * rows];
            for (int row = 0; row < rows; row++)
            {
                float[] size = conditions == 5
                    ? [run.Height, run.Width, 0f, 0f, run.Guided && firstRow + row == 0 ? run.NegativeAestheticScore : run.AestheticScore]
                    : [run.Height, run.Width, 0f, 0f, run.Height, run.Width];
                size.CopyTo(sizes, row * conditions);
            }

            denoiser.SetInput<float>(sizeInput, sizes);
        }

        if (denoiser.Graph.Inputs.Any(i => i.Name == DiffusionGraphs.Guidance))
        {
            denoiser.SetInput<float>(Input(denoiser, DiffusionGraphs.Guidance), Enumerable.Repeat(run.Guidance, rows).ToArray());
        }

        if (denoiser.Graph.Inputs.Any(i => i.Name == DiffusionGraphs.ConditionLatent))
        {
            var extra = condition ?? throw new InvalidOperationException("The denoiser takes extra input channels, but the request gave no image.");
            var rowsOfCondition = new float[extra.Length * rows];
            for (int row = 0; row < rows; row++)
            {
                // The image-guidance row without the image has zeros as its extra channels.
                if (!(run.ImageGuidance > 0 && firstRow + row == 2))
                {
                    extra.CopyTo(rowsOfCondition, row * extra.Length);
                }
            }

            denoiser.SetInput<float>(Input(denoiser, DiffusionGraphs.ConditionLatent), rowsOfCondition);
        }

        if (denoiser.Graph.Inputs.Any(i => i.Name == DiffusionGraphs.ReferenceLatent))
        {
            denoiser.SetInput<float>(Input(denoiser, DiffusionGraphs.ReferenceLatent),
                references ?? throw new InvalidOperationException("The editing denoiser was built for reference images, but the request has none."));
        }

        if (control is { PerCondition: true })
        {
            // FLUX ControlNets: one pass per condition, the same for every row (one row per run).
            denoiser.SetInput<float>(Input(denoiser, control.Latent ? DiffusionGraphs.ControlLatent : DiffusionGraphs.ControlImage), control.Pixels);
            denoiser.SetInput<float>(Input(denoiser, DiffusionGraphs.ControlScale), control.Scales);
            if (denoiser.Graph.Inputs.Any(i => i.Name == DiffusionGraphs.ControlMode))
            {
                denoiser.SetInput<int>(Input(denoiser, DiffusionGraphs.ControlMode), control.Modes);
            }
        }
        else if (control is not null)
        {
            // Every row of a guided step sees the control images (diffusers without guess mode); a multi-ControlNet set takes each row's K
            // images (channels concatenated) and K scales.
            var pixels = new float[control.Pixels.Length * rows];
            var scales = new float[control.Scales.Length * rows];
            for (int row = 0; row < rows; row++)
            {
                control.Pixels.CopyTo(pixels, row * control.Pixels.Length);
                control.Scales.CopyTo(scales, row * control.Scales.Length);
            }

            denoiser.SetInput<float>(Input(denoiser, control.Latent ? DiffusionGraphs.ControlLatent : DiffusionGraphs.ControlImage), pixels);
            denoiser.SetInput<float>(Input(denoiser, DiffusionGraphs.ControlScale), scales);
        }

        var parameters = new RunParameters();
        parameters.Symbols[DiffusionGraphs.BatchSymbol] = rows;
        denoiser.Run(parameters);
        var result = new float[run.LatentSize * rows];
        denoiser.GetOutput<float>(DiffusionGraphs.Prediction, result);
        result.CopyTo(output);
    }

    private RgbImage Decode(DiffusionRun run, float[] latents, bool tiny = false, CancellationToken cancellationToken = default)
    {
        bool useTiny = (tiny || run.TinyAutoencoder) && _tinyDecoder;
        var decoder = useTiny
            ? Compiled(DiffusionGraphs.TinyVaeRole, DiffusionGraphs.TinyVaeDecode, run.Dimensions, cancellationToken)
            : Compiled(ModelComponentRoles.Vae, DiffusionGraphs.VaeDecode, run.Dimensions, cancellationToken);
        decoder.SetInput<float>(Input(decoder, DiffusionGraphs.Latent), latents);
        var parameters = new RunParameters();
        parameters.Symbols[DiffusionGraphs.BatchSymbol] = 1;
        decoder.Run(parameters);
        using var pixels = _model.BufferPool.Rent<float>(3 * run.Width * run.Height);
        decoder.GetOutput<float>(DiffusionGraphs.Image, pixels.Span);
        return RgbImage.FromPlanar(pixels.Span, run.Width, run.Height, 0f, 1f, _model.BufferPool);
    }

    /// <summary>The control image as the ControlNet takes it: resized to the output size (Lanczos, as diffusers' image processor), [3, H, W] in [0, 1].</summary>
    private static float[] ControlPixels(RgbImage image, DiffusionRun run)
    {
        var planes = new float[3 * image.Width * image.Height];
        image.ToPlanar(planes, 0f, 1f);
        return image.Width == run.Width && image.Height == run.Height
            ? planes
            : PlanarResize.Resize(planes, 3, image.Height, image.Width, run.Height, run.Width, lanczos: true);
    }

    /// <summary>
    /// An inpainting ControlNet's input (diffusers' <c>prepare_image_with_mask</c>): the image resized to the output size (Lanczos) with the pixels
    /// under the mask black, its model latents ((mean − shift) · scale), then the mask at latent resolution (nearest) inverted: 1 = keep. The
    /// mask is binarized at 0.5 after a Lanczos resize of its luma (PIL's "L"), as diffusers' mask processor does.
    /// </summary>
    private float[] InpaintControlLatents(RgbImage image, RgbImage mask, DiffusionRun run, CancellationToken cancellationToken)
    {
        var pixels = ControlPixels(image, run);
        var maskPixels = ControlPixels(mask, run);
        int plane = run.Width * run.Height;
        var masked = new bool[plane];
        for (int i = 0; i < plane; i++)
        {
            masked[i] = maskPixels[i] * 0.299f + maskPixels[plane + i] * 0.587f + maskPixels[2 * plane + i] * 0.114f >= 0.5f;
            if (masked[i])
            {
                pixels[i] = pixels[plane + i] = pixels[2 * plane + i] = 0f;
            }
        }

        var encoder = Compiled(ModelComponentRoles.Vae, DiffusionGraphs.VaeEncode, run.Dimensions, cancellationToken);
        encoder.SetInput<float>(Input(encoder, DiffusionGraphs.Image), pixels);
        var parameters = new RunParameters();
        parameters.Symbols[DiffusionGraphs.BatchSymbol] = 1;
        encoder.Run(parameters);
        int latentPlane = run.LatentWidth * run.LatentHeight;
        var values = new float[_controlChannels * latentPlane];
        encoder.GetOutput<float>(DiffusionGraphs.Latent, values.AsSpan(0, run.LatentSize));
        for (int y = 0; y < run.LatentHeight; y++)
        {
            for (int x = 0; x < run.LatentWidth; x++)
            {
                // torch's nearest interpolation: source index floor(i · in / out).
                int source = y * run.Height / run.LatentHeight * run.Width + x * run.Width / run.LatentWidth;
                float keep = masked[source] ? 0f : 1f;
                for (int c = run.LatentSize / latentPlane; c < _controlChannels; c++)
                {
                    values[c * latentPlane + y * run.LatentWidth + x] = keep;
                }
            }
        }

        return values;
    }

    /// <summary>
    /// Whether a control condition applies at a step (diffusers' <c>controlnet_keep</c> for <c>control_guidance_start</c> / <c>_end</c>, per
    /// ControlNet of a set).
    /// </summary>
    private static bool ControlActive(ResolvedControl control, int step, int steps)
        => !((float)step / steps < control.Start || (float)(step + 1) / steps > control.End);

    private static void CheckControlRange(float start, float end, string startName, string endName)
    {
        if (start is < 0f or >= 1f || end <= start || end > 1f)
        {
            throw new ArgumentOutOfRangeException("options", $"{startName} ({start}) and {endName} ({end}) must satisfy 0 <= start < end <= 1.");
        }
    }

    /// <summary>
    /// The model latents of the input image (resized to the output size): the VAE encoder's scaled mean; with <paramref name="tiny"/> the
    /// tiny autoencoder's when the run asks for it; a control image with <paramref name="encoding"/>.
    /// </summary>
    private float[] EncodeImage(RgbImage image, DiffusionRun run, bool lanczos = false, bool tiny = true, CancellationToken cancellationToken = default,
        ControlImageEncoding encoding = ControlImageEncoding.Signed)
    {
        var planes = new float[3 * image.Width * image.Height];
        image.ToPlanar(planes, 0f, 1f);
        var resized = PlanarResize.Resize(planes, 3, image.Height, image.Width, run.Height, run.Width, lanczos);
        if (encoding == ControlImageEncoding.HalfByteRange)
        {
            // The encoder graph maps its [0, 1] input y to 2y − 1; x · 255 · 0.5 + 0.5 into the encoder is y = 63.75 · x + 0.75.
            for (int i = 0; i < resized.Length; i++)
            {
                resized[i] = (resized[i] * 127.5f + 1.5f) * 0.5f;
            }
        }

        var encoder = tiny && run.TinyAutoencoder && _tinyEncoder
            ? Compiled(DiffusionGraphs.TinyVaeRole, DiffusionGraphs.TinyVaeEncode, run.Dimensions, cancellationToken)
            : Compiled(ModelComponentRoles.Vae, DiffusionGraphs.VaeEncode, run.Dimensions, cancellationToken);
        encoder.SetInput<float>(Input(encoder, DiffusionGraphs.Image), resized);
        var parameters = new RunParameters();
        parameters.Symbols[DiffusionGraphs.BatchSymbol] = 1;
        encoder.Run(parameters);
        var latents = new float[run.LatentSize];
        encoder.GetOutput<float>(DiffusionGraphs.Latent, latents);
        return latents;
    }

    /// <summary>
    /// The extra input channels of a UNet with <see cref="DiffusionGraphs.ConditionLatent"/>: the image's unscaled latents
    /// (InstructPix2Pix), or the latent mask (1 = regenerate) followed by the latents of the image with the masked pixels grey (inpainting).
    /// </summary>
    private float[] ConditionLatents(ImageGenerationRequest request, DiffusionRun run, float[]? mask, CancellationToken cancellationToken)
    {
        var image = request.Image!;
        if (_conditionMode == DiffusionConfigKeys.ConditionImage)
        {
            var latents = EncodeImage(image, run, cancellationToken: cancellationToken);
            for (int i = 0; i < latents.Length; i++)
            {
                latents[i] /= _scalingFactor;
            }

            return latents;
        }

        var planes = new float[3 * image.Width * image.Height];
        image.ToPlanar(planes, 0f, 1f);
        var resized = PlanarResize.Resize(planes, 3, image.Height, image.Width, run.Height, run.Width);
        if (request.Mask is { } pixelMask)
        {
            // diffusers: masked_image = image * (mask < 0.5) in [-1, 1], that is mid grey inside the mask.
            var maskPlanes = new float[3 * pixelMask.Width * pixelMask.Height];
            pixelMask.ToPlanar(maskPlanes, 0f, 1f);
            var maskResized = PlanarResize.Resize(maskPlanes, 3, pixelMask.Height, pixelMask.Width, run.Height, run.Width);
            int pixels = run.Width * run.Height;
            for (int i = 0; i < pixels; i++)
            {
                if ((maskResized[i] + maskResized[pixels + i] + maskResized[2 * pixels + i]) / 3f >= 0.5f)
                {
                    resized[i] = resized[pixels + i] = resized[2 * pixels + i] = 0.5f;
                }
            }
        }
        else
        {
            Array.Fill(resized, 0.5f);
        }

        var encoder = Compiled(ModelComponentRoles.Vae, DiffusionGraphs.VaeEncode, run.Dimensions, cancellationToken);
        encoder.SetInput<float>(Input(encoder, DiffusionGraphs.Image), resized);
        var parameters = new RunParameters();
        parameters.Symbols[DiffusionGraphs.BatchSymbol] = 1;
        encoder.Run(parameters);
        int plane = run.LatentWidth * run.LatentHeight;
        var condition = new float[plane + run.LatentSize];
        if (mask is null)
        {
            Array.Fill(condition, 1f, 0, plane);
        }
        else
        {
            mask.CopyTo(condition, 0);
        }

        encoder.GetOutput<float>(DiffusionGraphs.Latent, condition.AsSpan(plane));
        return condition;
    }

    /// <summary>The model latents of the reference images (each resized to the output size) for an editing denoiser, [R, C, h, w].</summary>
    private float[] EncodeReferences(IReadOnlyList<RgbImage> images, DiffusionRun run, CancellationToken cancellationToken)
    {
        var latents = new float[run.LatentSize * images.Count];
        for (int i = 0; i < images.Count; i++)
        {
            // Qwen-Image-Edit's pipeline resizes with Lanczos (diffusers' VaeImageProcessor), as for the language model's view.
            EncodeImage(images[i], run, lanczos: _vision is not null, cancellationToken: cancellationToken).CopyTo(latents, i * run.LatentSize);
        }

        return latents;
    }

    /// <summary>The mask at latent resolution (nearest sampling, 1 = regenerate).</summary>
    private static float[] LatentMask(RgbImage mask, DiffusionRun run)
    {
        var planes = new float[3 * mask.Width * mask.Height];
        mask.ToPlanar(planes, 0f, 1f);
        var resized = PlanarResize.Resize(planes, 3, mask.Height, mask.Width, run.Height, run.Width);
        int pixels = run.Width * run.Height;
        var latentMask = new float[run.LatentWidth * run.LatentHeight];
        for (int y = 0; y < run.LatentHeight; y++)
        {
            for (int x = 0; x < run.LatentWidth; x++)
            {
                int source = y * run.Height / run.LatentHeight * run.Width + x * run.Width / run.LatentWidth;
                float intensity = (resized[source] + resized[pixels + source] + resized[2 * pixels + source]) / 3f;
                latentMask[y * run.LatentWidth + x] = intensity >= 0.5f ? 1f : 0f;
            }
        }

        return latentMask;
    }

    /// <summary>Inpainting: outside the mask the sample becomes the input image noised to the next step's level (clean after the last).</summary>
    private static void BlendOutsideMask(DiffusionSampler sampler, float[] reference, float[] noise, float[] mask, int index, int evaluations,
        float[] latents)
    {
        var known = reference;
        if (index < evaluations - 1)
        {
            known = new float[latents.Length];
            sampler.AddNoise(reference, noise, index + 1, known);
        }

        int plane = mask.Length;
        for (int i = 0; i < latents.Length; i++)
        {
            float m = mask[i % plane];
            latents[i] = (1 - m) * known[i] + m * latents[i];
        }
    }

    /// <summary>A sampler for one image of the run (flow samplers get the denoiser's image token count for the dynamic shift).</summary>
    private DiffusionSampler CreateSampler(DiffusionRun run)
        => Samplers.Create(run.Sampler, _schedule, run.Steps, run.LatentWidth / _patchSize * (run.LatentHeight / _patchSize));

    private float[] InitialNoise(DiffusionRun run, int image, long seed)
        => !run.InitialNoise.IsEmpty
            ? run.InitialNoise.Span.Slice(image * run.LatentSize, run.LatentSize).ToArray()
            : LatentNoise.Draw(seed, 0, run.LatentSize);

    /// <summary>A preview of the current estimate: decoded by the tiny autoencoder when the model has one, else the latent colours.</summary>
    private RgbImage Preview(float[] latents, DiffusionRun run, CancellationToken cancellationToken)
        => _tinyDecoder ? Decode(run, latents, tiny: true, cancellationToken) : LatentPreview.Render(latents, run.LatentChannels, run.LatentHeight, run.LatentWidth, _rgbFactors);

    private CompiledModel Compiled(string role, string graph, IReadOnlyDictionary<string, long>? dimensions, CancellationToken cancellationToken)
    {
        string key = dimensions is null ? graph
            : $"{graph}@{dimensions[DiffusionGraphs.Width]}x{dimensions[DiffusionGraphs.Height]}+{dimensions.GetValueOrDefault(DiffusionGraphs.References)}";
        if (!_compiled.TryGetValue(key, out var compiled))
        {
            if (role is ModelComponentRoles.Vae or DiffusionGraphs.TinyVaeRole)
            {
                // Some VAEs (SDXL's) have activations beyond f16's range: measured once per graph, such a VAE runs with bf16 activations.
                _model.CalibrateActivationPrecision(role, graph, ProbeDimensions(dimensions), PrepareProbe);
            }

            try
            {
                compiled = _model.CompileComponent(role, graph, null, dimensions, cancellationToken);
            }
            catch (InsufficientMemoryException) when (_compiled.Count > 0)
            {
                // The graphs held so far take more device memory than the weights' file sizes suggested (weights the backend widens,
                // other processes on the device): release the other stage (the text encoders, or the denoiser and VAE) and from now
                // on alternate, as for models that barely fit.
                bool text = IsTextGraph(graph);
                foreach (string other in _compiled.Keys.Where(k => IsTextGraph(k) != text).ToList())
                {
                    Release(other);
                }

                _releaseTextEncoders = true;
                compiled = _model.CompileComponent(role, graph, null, dimensions, cancellationToken);
            }

            _compiled[key] = compiled;
        }

        return compiled;
    }

    /// <summary>The sizes the activation range of a VAE graph is measured at: <see cref="ProbeSize"/> pixels square (a whole number of latent patches).</summary>
    private Dictionary<string, long> ProbeDimensions(IReadOnlyDictionary<string, long>? dimensions)
    {
        long unit = (long)_downscale * _patchSize;
        long size = Math.Max(unit, ProbeSize / unit * unit);
        return new Dictionary<string, long>(dimensions ?? new Dictionary<string, long>(), StringComparer.Ordinal)
        {
            [DiffusionGraphs.Width] = size,
            [DiffusionGraphs.Height] = size,
        };
    }

    /// <summary>
    /// The input of the activation-range measurement of a VAE graph, one image: unit Gaussian latents (what the denoiser produces), or
    /// pixels uniform in [0, 1].
    /// </summary>
    private static void PrepareProbe(CompiledModel probe, RunParameters parameters)
    {
        parameters.Symbols[DiffusionGraphs.BatchSymbol] = 1;
        var random = new Random(ProbeSeed);
        foreach (var input in probe.Graph.Inputs.Where(i => i.Type == Tensors.DataType.F32))
        {
            int count = (int)input.Shape.Resolve(parameters.Symbols).Aggregate(1L, (a, b) => a * b);
            var values = input.Name == DiffusionGraphs.Latent ? LatentNoise.Draw(ProbeSeed, 0, count)
                : Enumerable.Range(0, count).Select(_ => random.NextSingle()).ToArray();
            probe.SetInput<float>(input, values);
        }
    }

    private static bool IsTextGraph(string key)
        => key is DiffusionGraphs.TextEncode or DiffusionGraphs.TextEncode2 or DiffusionGraphs.TextEncode3 or WellKnown.VisionEncodeGraph;

    private void Release(string graph) => CompiledModels.Release(_compiled, graph);

    private static Graph.Value Input(CompiledModel model, string name) => model.Graph.Inputs.Single(i => i.Name == name);

    /// <summary>The reference images as the vision-language text encoder sees them: preprocessed, and the vision tower's embeddings per image.</summary>
    private sealed record ImagePrompt(IReadOnlyList<PreprocessedImage> Images, IReadOnlyList<float[]> Embeddings);

    /// <summary>
    /// The ControlNets' inputs of one step: per condition the control image [3, H, W] (UNet and XLabs ControlNets) or its latents [C, h, w]
    /// (other FLUX ControlNets), its residuals' scale (0 outside the control range) and its control mode; <c>Latent</c> when <c>Pixels</c> holds
    /// latents, <c>PerCondition</c> for FLUX and SD3 ControlNets (inputs per condition, not per batch row; UNet ControlNets repeat all
    /// conditions on every row).
    /// </summary>
    private sealed record ControlStep(float[] Pixels, float[] Scales, int[] Modes, bool Latent, bool PerCondition);

    /// <summary>The image inputs of the text graph: M-RoPE positions [rows, axes], the rows' embeddings [rows, width] and their mask [rows].</summary>
    private sealed record ImageRows(int[] Positions, float[] Embeddings, float[] Mask);
}
