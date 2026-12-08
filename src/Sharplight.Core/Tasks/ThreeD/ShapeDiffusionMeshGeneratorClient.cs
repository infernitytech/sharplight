using Sharplight.ImageGeneration;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.ThreeD;

/// <summary>
/// Image-to-mesh with a latent shape diffusion model (Hunyuan3D 2.x): frames the object, encodes it with <see cref="ShapeDiffusionGraphs.Condition"/>,
/// denoises the shape latents with <see cref="ShapeDiffusionGraphs.Denoise"/> (classifier-free guidance against a zero context, or the guidance embedding of
/// distilled models), decodes them with <see cref="ShapeDiffusionGraphs.Decode"/>, samples the field coarse to fine on a grid with
/// <see cref="ShapeDiffusionGraphs.Query"/> and extracts its zero surface (positive inside). The mesh is in the model's frame: +Y up, the front facing +Z,
/// inside a cube of half side 1.01. Multi-view models (Hunyuan3D-2mv) encode every view on its own, add its side's sin-cos view embedding to its tokens and
/// denoise under the views' tokens in side order, with the denoiser built for that view count (the last one kept compiled).
/// </summary>
internal sealed class ShapeDiffusionMeshGeneratorClient : IMeshGenerator
{
    private const int MinResolution = 8;
    private const int MaxResolution = 768;
    private const int MaxSteps = 1000;
    private const float ModelTimeScale = 1000f;

    private readonly TaskModel _model;
    private readonly CompiledModel _condition;
    private readonly CompiledModel _denoise;
    private (int Views, CompiledModel Compiled)? _viewsDenoise;
    private readonly CompiledModel _decode;
    private readonly CompiledModel _query;
    private readonly ShapeSchedule _schedule;
    private readonly int _imageSize;
    private readonly int _patchSize;
    private readonly int _preparedSize;
    private readonly float _foregroundRatio;
    private readonly int _defaultSteps;
    private readonly float _defaultGuidance;
    private readonly int _defaultResolution;
    private readonly float _bounds;
    private readonly bool _guidanceEmbedded;
    private readonly int _viewCount;
    private readonly int _tokensPerView;
    private readonly int _contextWidth;
    private readonly SemaphoreSlim _gate = new(1, 1);

    public ShapeDiffusionMeshGeneratorClient(TaskModel model)
    {
        _model = model;
        var extractor = model.Description.Component(ModelComponentRoles.FeatureExtractor).Config;
        _imageSize = extractor[ShapeDiffusionGraphs.ImageSizeKey].GetInt32();
        _patchSize = extractor[ShapeDiffusionGraphs.PatchSizeKey].GetInt32();
        _preparedSize = extractor[ShapeDiffusionGraphs.PreparedSizeKey].GetInt32();
        _foregroundRatio = extractor[ShapeDiffusionGraphs.ForegroundRatioKey].GetSingle();
        _viewCount = extractor.TryGetValue(ShapeDiffusionGraphs.ViewCountKey, out var viewCount) ? viewCount.GetInt32() : 1;
        var scheduler = model.Description.Component(ModelComponentRoles.Scheduler);
        _schedule = ShapeSchedule.From(scheduler);
        _defaultSteps = scheduler.Config[ShapeDiffusionGraphs.StepsKey].GetInt32();
        _defaultGuidance = scheduler.Config[ShapeDiffusionGraphs.GuidanceScaleKey].GetSingle();
        var vae = model.Description.Component(ModelComponentRoles.Vae).Config;
        _bounds = vae[ShapeDiffusionGraphs.BoundsKey].GetSingle();
        _defaultResolution = vae[ShapeDiffusionGraphs.ResolutionKey].GetInt32();
        var compiled = new List<CompiledModel>();
        try
        {
            compiled.Add(_condition = model.CompileComponent(ModelComponentRoles.VisionEncoder, ShapeDiffusionGraphs.Condition));
            compiled.Add(_denoise = model.CompileComponent(ModelComponentRoles.Denoiser, ShapeDiffusionGraphs.Denoise));
            compiled.Add(_decode = model.CompileComponent(ModelComponentRoles.Vae, ShapeDiffusionGraphs.Decode));
            _query = model.CompileComponent(ModelComponentRoles.Vae, ShapeDiffusionGraphs.Query);
        }
        catch
        {
            foreach (var c in compiled)
            {
                c.Dispose();
            }

            throw;
        }

        _guidanceEmbedded = _denoise.Graph.Inputs.Any(v => v.Input!.Name == ShapeDiffusionGraphs.Guidance);
        var tokens = _condition.Graph.Outputs[ShapeDiffusionGraphs.Context].Shape;
        _tokensPerView = (int)tokens[0].Fixed;
        _contextWidth = (int)tokens[1].Fixed;
        Metadata = TaskClientMetadata.For(model.Definition);
        Capabilities = new MeshGenerationCapabilities(SupportsImage: true, SupportsPrompt: false, MeshOutputKind.TriangleMesh, SupportsColors: false, SupportsDenoising: true,
            MaxImages: _viewCount);
        Defaults = new MeshGenerationDefaults(Steps: _defaultSteps, GuidanceScale: _defaultGuidance, Resolution: _defaultResolution);
    }

    public TaskClientMetadata Metadata { get; }

    public MeshGenerationCapabilities Capabilities { get; }

    public MeshGenerationDefaults Defaults { get; }

    public object? GetService(Type serviceType, object? serviceKey = null)
        => serviceKey is null && serviceType.IsInstanceOfType(_model) ? _model : null;

    public Task<MeshGenerationResult> GenerateAsync(MeshGenerationRequest request, MeshGenerationOptions? options = null, IProgress<double>? progress = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        var views = Views(request);
        int resolution = options?.Resolution ?? _defaultResolution;
        if (resolution is < MinResolution or > MaxResolution)
        {
            throw new ArgumentOutOfRangeException(nameof(options), $"The grid resolution must be between {MinResolution} and {MaxResolution}, got {resolution}.");
        }

        int steps = options?.Diffusion?.Steps ?? _defaultSteps;
        if (steps is < 1 or > MaxSteps)
        {
            throw new ArgumentOutOfRangeException(nameof(options), $"The step count must be between 1 and {MaxSteps}, got {steps}.");
        }

        float guidance = options?.Diffusion?.GuidanceScale ?? _defaultGuidance;
        if (!float.IsFinite(guidance) || guidance < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(options), $"The guidance scale must be finite and not negative, got {guidance}.");
        }

        float ratio = options?.ForegroundRatio ?? _foregroundRatio;
        if (!(ratio > 0f && ratio <= 1f))
        {
            throw new ArgumentOutOfRangeException(nameof(options), $"The foreground ratio must be in (0, 1], got {ratio}.");
        }

        bool removeBackground = options?.RemoveBackground ?? true;
        long seed = options?.Diffusion?.Seed ?? Random.Shared.NextInt64();
        cancellationToken.ThrowIfCancellationRequested();
        return BackgroundCompute.RunAsync(_gate, () =>
        {
            var context = _viewCount == 1
                ? Encode(ShapeImagePreparation.Prepare(views[0].Image, views[0].Alpha, removeBackground, ratio, _preparedSize))
                : EncodeViews([.. views.Select(v => (v.Side, ShapeImagePreparation.Prepare(v.Image, v.Alpha, removeBackground, ratio, _preparedSize)))]);
            progress?.Report(0.05);
            var latents = Denoise(context, LatentNoise.Draw(seed, 0, LatentLength), steps, guidance, Span(progress, 0.05, 0.75), cancellationToken);
            return new MeshGenerationResult(Extract(latents, resolution, dense: false, Span(progress, 0.75, 0.97), cancellationToken, progress), seed);
        }, cancellationToken);
    }

    // The views a request carries with their sides and cut-outs, checked; single-view models take the first.
    private List<(ObjectSide Side, Vision.RgbImage Image, byte[]? Alpha)> Views(MeshGenerationRequest request)
    {
        var images = request.Views;
        if (images.Count == 0)
        {
            throw new ArgumentException("Hunyuan3D builds an object from an image; the request has none.", nameof(request));
        }

        int count = _viewCount == 1 ? 1 : images.Count;
        if (count > _viewCount)
        {
            throw new ArgumentException($"The model takes at most {_viewCount} views (front, left, back, right), got {images.Count}.", nameof(request));
        }

        bool sided = _viewCount > 1 && images.Any(v => v.Side is not null);
        if (sided && images.Any(v => v.Side is null))
        {
            throw new ArgumentException("Either every view names its side or none does.", nameof(request));
        }

        var views = new List<(ObjectSide, Vision.RgbImage, byte[]?)>();
        for (int i = 0; i < count; i++)
        {
            var side = sided ? images[i].Side!.Value : (ObjectSide)i;
            if (!Enum.IsDefined(side) || (int)side >= _viewCount || views.Any(v => v.Item1 == side))
            {
                throw new ArgumentException($"View {i}: the side {side} is unknown or taken by another view.", nameof(request));
            }

            var image = images[i].Image;
            image.Validate();
            byte[]? alpha = images[i].ForegroundAlpha.IsEmpty ? null : images[i].ForegroundAlpha.AsArray();
            if (alpha is not null && alpha.Length != image.Width * image.Height)
            {
                throw new ArgumentException($"The foreground alpha of view {i} has {alpha.Length} entries; the {image.Width}x{image.Height} image needs {image.Width * image.Height}.",
                    nameof(request));
            }

            views.Add((side, image, alpha));
        }

        return views;
    }

    /// <summary>Values in a latent (tokens · channels).</summary>
    internal int LatentLength => Length(Input(_denoise, ShapeDiffusionGraphs.Latent));

    /// <summary>The image tokens of a prepared image.</summary>
    internal float[] Encode(Vision.RgbImage prepared)
    {
        _condition.SetInput<float>(Input(_condition, ShapeDiffusionGraphs.PatchesInput), TriplaneImagePreparation.Patches(prepared, _imageSize, _patchSize));
        _condition.Run(new RunParameters());
        var context = new float[_tokensPerView * _contextWidth];
        _condition.GetOutput<float>(ShapeDiffusionGraphs.Context, context);
        return context;
    }

    /// <summary>
    /// The tokens of a multi-view model for prepared views: each view's tokens plus its side's view embedding, the views in side order (as the authors'
    /// processor sorts them).
    /// </summary>
    internal float[] EncodeViews(IReadOnlyList<(ObjectSide Side, Vision.RgbImage Prepared)> views)
    {
        int length = _tokensPerView * _contextWidth;
        var context = new float[views.Count * length];
        int slot = 0;
        foreach (var (side, prepared) in views.OrderBy(v => v.Side))
        {
            var tokens = Encode(prepared);
            var embedding = ViewEmbedding((int)side, _contextWidth);
            var target = context.AsSpan(slot++ * length, length);
            for (int i = 0; i < length; i++)
            {
                target[i] = tokens[i] + embedding[i % _contextWidth];
            }
        }

        return context;
    }

    /// <summary>
    /// The 1-D sin-cos embedding of view <paramref name="index"/> (MAE's <c>get_1d_sincos_pos_embed_from_grid</c>): sin(index · ω) then cos(index · ω) with
    /// ω = 10000^(−i / (width / 2)), computed in double and rounded to f32 as the authors' table.
    /// </summary>
    internal static float[] ViewEmbedding(int index, int width)
    {
        int half = width / 2;
        var embedding = new float[width];
        for (int i = 0; i < half; i++)
        {
            double angle = index / Math.Pow(10000, i / (double)half);
            embedding[i] = (float)Math.Sin(angle);
            embedding[half + i] = (float)Math.Cos(angle);
        }

        return embedding;
    }

    /// <summary>Denoises <paramref name="noise"/> under <paramref name="context"/> (tests pass the reference's noise).</summary>
    internal float[] Denoise(float[] context, ReadOnlySpan<float> noise, int steps, float guidance, IProgress<double>? progress = null,
        CancellationToken cancellationToken = default)
    {
        var sigmas = _schedule.Sigmas(steps);
        var latents = noise.ToArray();
        for (int step = 0; step < steps; step++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            float delta = sigmas[step + 1] - sigmas[step];
            if (delta != 0f)
            {
                var velocity = Velocity(context, latents, sigmas[step], guidance, cancellationToken);
                for (int i = 0; i < latents.Length; i++)
                {
                    latents[i] += delta * velocity[i];
                }
            }

            progress?.Report((step + 1.0) / steps);
        }

        return latents;
    }

    /// <summary>
    /// The guided velocity at <paramref name="sigma"/>: classifier-free guidance against a zero context, or the guidance input of distilled models; guidance 1
    /// is the conditional prediction itself.
    /// </summary>
    internal float[] Velocity(float[] context, float[] latents, float sigma, float guidance, CancellationToken cancellationToken = default)
    {
        var velocity = new float[latents.Length];
        Predict(latents, sigma, context, velocity, _guidanceEmbedded ? guidance : null, cancellationToken);
        if (!_guidanceEmbedded && guidance != 1f)
        {
            var unconditional = new float[latents.Length];
            Predict(latents, sigma, new float[context.Length], unconditional, null, cancellationToken);
            for (int i = 0; i < velocity.Length; i++)
            {
                velocity[i] = unconditional[i] + (guidance * (velocity[i] - unconditional[i]));
            }
        }

        return velocity;
    }

    /// <summary>The field on the (resolution + 1)³ points of the model's cube, x-major (tests compare it with the reference).</summary>
    internal float[] Field(float[] latents, int resolution, bool dense, IProgress<double>? progress = null, CancellationToken cancellationToken = default)
    {
        _decode.SetInput<float>(Input(_decode, ShapeDiffusionGraphs.Latent), latents);
        _decode.Run(new RunParameters());
        foreach (string name in (ReadOnlySpan<string>)[ShapeDiffusionGraphs.Keys, ShapeDiffusionGraphs.Values])
        {
            var input = Input(_query, name);
            var values = new float[Length(input)];
            _decode.GetOutput<float>(name, values);
            _query.SetInput<float>(input, values);
        }

        var points = Input(_query, ShapeDiffusionGraphs.Points);
        return ShapeVolume.Sample(resolution, _bounds, (int)points.Shape[0].Fixed, (coordinates, results, count) =>
        {
            Array.Clear(coordinates, 3 * count, coordinates.Length - (3 * count));
            _query.SetInput<float>(points, coordinates);
            _query.Run(new RunParameters());
            _query.GetOutput<float>(ShapeDiffusionGraphs.Field, results);
        }, dense, progress, cancellationToken);
    }

    /// <summary>The mesh of the latents' zero surface.</summary>
    internal Mesh3D Extract(float[] latents, int resolution, bool dense, IProgress<double>? fieldProgress = null, CancellationToken cancellationToken = default,
        IProgress<double>? progress = null)
    {
        var field = Field(latents, resolution, dense, fieldProgress, cancellationToken);
        cancellationToken.ThrowIfCancellationRequested();
        int side = resolution + 1;
        var (positions, indices) = MarchingCubes.Extract(field, side, side, side, 0f);
        float scale = 2f * _bounds / resolution;
        for (int i = 0; i < positions.Length; i++)
        {
            positions[i] = (positions[i] * scale) - _bounds;
        }

        progress?.Report(1.0);
        return new Mesh3D(positions, indices).WithNormals(_model.BufferPool);
    }

    private void Predict(float[] latents, float sigma, float[] context, float[] velocity, float? guidance, CancellationToken cancellationToken)
    {
        var denoise = DenoiserFor(context.Length, cancellationToken);
        if (guidance is { } g)
        {
            denoise.SetInput<float>(Input(denoise, ShapeDiffusionGraphs.Guidance), [g * ModelTimeScale]);
        }

        denoise.SetInput<float>(Input(denoise, ShapeDiffusionGraphs.Latent), latents);
        denoise.SetInput<float>(Input(denoise, ShapeDiffusionGraphs.Timestep), [sigma * ModelTimeScale]);
        denoise.SetInput<float>(Input(denoise, ShapeDiffusionGraphs.Context), context);
        denoise.Run(new RunParameters());
        denoise.GetOutput<float>(ShapeDiffusionGraphs.Velocity, velocity);
    }

    // The stored one-view denoiser, or the one built for the views a context holds.
    private CompiledModel DenoiserFor(int contextLength, CancellationToken cancellationToken)
    {
        int views = contextLength / (_tokensPerView * _contextWidth);
        if (views * _tokensPerView * _contextWidth != contextLength || views < 1 || views > _viewCount)
        {
            throw new ArgumentException($"A context of {contextLength} values is not 1 to {_viewCount} views of {_tokensPerView} tokens of {_contextWidth}.");
        }

        if (views == 1)
        {
            return _denoise;
        }

        if (_viewsDenoise is { } cached && cached.Views == views)
        {
            return cached.Compiled;
        }

        _viewsDenoise?.Compiled.Dispose();
        _viewsDenoise = null;
        var compiled = _model.CompileComponent(ModelComponentRoles.Denoiser, ShapeDiffusionGraphs.Denoise, symbolBounds: null,
            new Dictionary<string, long> { [ShapeDiffusionGraphs.ViewsDimension] = views }, cancellationToken);
        _viewsDenoise = (views, compiled);
        return compiled;
    }

    private static IProgress<double>? Span(IProgress<double>? progress, double from, double to)
        => progress is null ? null : new ScaledProgress(progress, from, to);

    private static Graph.Value Input(CompiledModel compiled, string name) => compiled.Graph.Inputs.First(v => v.Input!.Name == name);

    private static int Length(Graph.Value value) => (int)value.Shape.Elements();

    public void Dispose()
    {
        _condition.Dispose();
        _denoise.Dispose();
        _viewsDenoise?.Compiled.Dispose();
        _decode.Dispose();
        _query.Dispose();
        _gate.Dispose();
    }

    private sealed class ScaledProgress(IProgress<double> target, double from, double to) : IProgress<double>
    {
        public void Report(double value) => target.Report(from + ((to - from) * value));
    }
}
