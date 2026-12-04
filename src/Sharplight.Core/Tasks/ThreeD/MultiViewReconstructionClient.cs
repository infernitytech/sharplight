using System.Numerics;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.ThreeD;

/// <summary>
/// Multi-view reconstruction (VGGT): prepares the views (<see cref="MultiViewPreparation"/>), runs <see cref="ReconstructionGraphs.Reconstruct"/> built for the
/// request's view count and size (rebuilt through the adapter dimensions when they differ from the stored graph, the last one kept compiled), applies the heads'
/// activations and the camera decoding on the host, and builds the coloured point cloud from the depth maps and cameras (or the point map), leaving out the
/// least confident share of the pixels. Requests with <see cref="MeshGenerationRequest.TrackQueries"/> also take the track head's feature maps from the graph
/// (adapter dimension <see cref="ReconstructionGraphs.TrackingDimension"/>) and run the tracker (<see cref="MultiViewTracking"/> with
/// <see cref="ReconstructionGraphs.TrackUpdate"/>, built per view and query count, the last one kept compiled).
/// </summary>
internal sealed class MultiViewReconstructionClient : ISceneReconstructor
{
    private const float DefaultPercentile = 50f;

    private readonly TaskModel _model;
    private readonly int _patch;
    private readonly int _side;
    private readonly int _builtViews;
    private readonly int _builtHeight;
    private readonly int _builtWidth;
    private readonly int _maxViews;
    private readonly SemaphoreSlim _gate = new(1, 1);
    private readonly MultiViewTracking? _tracking;
    private readonly int _maxTrackQueries;
    private ((int Views, int Height, int Width, bool Tracking) Key, CompiledModel Compiled)? _compiled;
    private ((int Views, int Queries) Key, CompiledModel Compiled)? _trackCompiled;

    public MultiViewReconstructionClient(TaskModel model)
    {
        _model = model;
        var extractor = model.Description.Component(ModelComponentRoles.FeatureExtractor);
        _patch = extractor.Config[ReconstructionGraphs.PatchSizeKey].GetInt32();
        _side = extractor.Config[ReconstructionGraphs.ImageSizeKey].GetInt32();
        var encoder = model.Description.Component(ModelComponentRoles.VisionEncoder);
        _builtViews = encoder.Config[ReconstructionGraphs.ViewsKey].GetInt32();
        _builtHeight = encoder.Config[ReconstructionGraphs.HeightKey].GetInt32();
        _builtWidth = encoder.Config[ReconstructionGraphs.WidthKey].GetInt32();
        _maxViews = encoder.Config[ReconstructionGraphs.MaxViewsKey].GetInt32();
        if (encoder.Config.TryGetValue(ReconstructionGraphs.TrackIterationsKey, out var iterations) && iterations.GetInt32() > 0
            && encoder.Graphs.Contains(ReconstructionGraphs.TrackUpdate))
        {
            _tracking = new MultiViewTracking(iterations.GetInt32(), encoder.Config[ReconstructionGraphs.TrackStrideKey].GetInt32(),
                encoder.Config[ReconstructionGraphs.TrackChannelsKey].GetInt32(), encoder.Config[ReconstructionGraphs.TrackLevelsKey].GetInt32(),
                encoder.Config[ReconstructionGraphs.TrackRadiusKey].GetInt32());
            _maxTrackQueries = encoder.Config[ReconstructionGraphs.MaxTrackQueriesKey].GetInt32();
        }

        Capabilities = new(SupportsImage: true, SupportsPrompt: false, MeshOutputKind.PointCloud, SupportsColors: true, SupportsDenoising: false, MaxImages: _maxViews)
        {
            MaxTrackQueries = _maxTrackQueries,
        };
        Metadata = TaskClientMetadata.For(model.Definition);
    }

    public TaskClientMetadata Metadata { get; }

    public MeshGenerationCapabilities Capabilities { get; }

    public MeshGenerationDefaults Defaults { get; } = new();

    public object? GetService(Type serviceType, object? serviceKey = null)
        => serviceKey is null && serviceType.IsInstanceOfType(_model) ? _model : null;

    public async Task<MeshGenerationResult> GenerateAsync(MeshGenerationRequest request, MeshGenerationOptions? options = null, IProgress<double>? progress = null,
        CancellationToken cancellationToken = default)
        => new((await ReconstructAsync(request, options?.Reconstruction, progress, cancellationToken).ConfigureAwait(false)).PointCloud);

    public Task<SceneReconstructionResult> ReconstructAsync(MeshGenerationRequest request, SceneReconstructionOptions? options = null, IProgress<double>? progress = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        var views = request.Views.Select(v => v.Image).ToArray();
        if (views.Length == 0)
        {
            throw new ArgumentException("VGGT reconstructs a scene from images; the request has none.", nameof(request));
        }

        if (views.Length > _maxViews)
        {
            throw new ArgumentException($"VGGT takes at most {_maxViews} views per request, got {views.Length}.", nameof(request));
        }

        foreach (var view in views)
        {
            view.Validate();
        }

        float percentile = options?.ConfidencePercentile ?? DefaultPercentile;
        if (!(percentile >= 0f && percentile < 100f))
        {
            throw new ArgumentOutOfRangeException(nameof(options), $"The confidence percentile must be in [0, 100), got {percentile}.");
        }

        var queries = request.TrackQueries is { Count: > 0 } q ? q : null;
        if (queries is not null)
        {
            if (_tracking is null)
            {
                throw new ArgumentException("This model has no tracking head; the request's track queries cannot be followed.", nameof(request));
            }

            if (queries.Count > _maxTrackQueries)
            {
                throw new ArgumentException($"VGGT tracks at most {_maxTrackQueries} query points per request, got {queries.Count}.", nameof(request));
            }

            if (queries.Any(p => !float.IsFinite(p.X) || !float.IsFinite(p.Y)))
            {
                throw new ArgumentException("A track query is not a finite position.", nameof(request));
            }
        }

        var source = options?.PointSource ?? ReconstructionPointSource.DepthAndCameras;
        var fit = options?.ViewFit ?? ViewFit.Crop;
        cancellationToken.ThrowIfCancellationRequested();
        return BackgroundCompute.RunAsync(_gate, () =>
        {
            var (rgb, width, height, frames) = MultiViewPreparation.PrepareWithFrames(views, fit, _side, _patch);
            progress?.Report(0.05);
            cancellationToken.ThrowIfCancellationRequested();
            var prepared = queries?.Select(p => frames[0].ToPrepared(p)).ToArray();
            var result = Reconstruct(rgb, width, height, source, percentile, prepared, frames, cancellationToken);
            progress?.Report(1.0);
            return result;
        }, cancellationToken);
    }

    /// <summary>The raw graph outputs for prepared views: pose encodings [S, 9] and the depth [S, 2, H, W] and point [S, 4, H, W] heads before activation.</summary>
    internal (float[] Pose, float[] Depth, float[] Points) Run(byte[][] views, int width, int height, CancellationToken cancellationToken = default)
    {
        var (pose, depth, points, _) = Run(views, width, height, tracking: false, cancellationToken);
        return (pose, depth, points);
    }

    /// <summary>Like <see cref="Run(byte[][], int, int, CancellationToken)"/>, with the track feature maps [S, (H/2)·(W/2), C] when <paramref name="tracking"/> is set.</summary>
    internal (float[] Pose, float[] Depth, float[] Points, float[]? TrackFeatures) Run(byte[][] views, int width, int height, bool tracking,
        CancellationToken cancellationToken = default)
    {
        var compiled = Graph(views.Length, height, width, tracking, cancellationToken);
        var input = compiled.Graph.Inputs.First(v => v.Input!.Name == ReconstructionGraphs.PatchesInput);
        compiled.SetInput<float>(input, MultiViewPreparation.Patches(views, width, height, _patch));
        compiled.Run(new RunParameters());
        long pixels = (long)views.Length * height * width;
        var pose = new float[views.Length * 9];
        var depth = new float[2 * pixels];
        var points = new float[4 * pixels];
        compiled.GetOutput<float>(ReconstructionGraphs.PoseOutput, pose);
        compiled.GetOutput<float>(ReconstructionGraphs.DepthOutput, depth);
        compiled.GetOutput<float>(ReconstructionGraphs.PointsOutput, points);
        float[]? trackFeatures = null;
        if (tracking)
        {
            trackFeatures = new float[(long)views.Length * (height / 2) * (width / 2) * _tracking!.Channels];
            compiled.GetOutput<float>(ReconstructionGraphs.TrackFeaturesOutput, trackFeatures);
        }

        return (pose, depth, points, trackFeatures);
    }

    /// <summary>Runs the network on prepared views and decodes the result.</summary>
    internal SceneReconstructionResult Reconstruct(byte[][] views, int width, int height, ReconstructionPointSource source, float percentile,
        CancellationToken cancellationToken = default)
        => Reconstruct(views, width, height, source, percentile, null, null, cancellationToken);

    /// <summary>Runs the network on prepared views and decodes the result, tracking <paramref name="queries"/> (pixels of the first prepared view) when given.</summary>
    internal SceneReconstructionResult Reconstruct(byte[][] views, int width, int height, ReconstructionPointSource source, float percentile,
        IReadOnlyList<Vector2>? queries, ViewFrame[]? frames, CancellationToken cancellationToken = default)
    {
        bool tracking = queries is { Count: > 0 };
        if (tracking && _tracking is null)
        {
            throw new InvalidOperationException("This model has no tracking head.");
        }

        var (pose, depthRaw, pointsRaw, trackFeatures) = Run(views, width, height, tracking, cancellationToken);
        int pixels = width * height;
        var result = new ReconstructedView[views.Length];
        Parallel.For(0, views.Length, v =>
        {
            var pool = _model.BufferPool;
            var depthBuffer = pool.Rent<float>(pixels);
            var depthConfidenceBuffer = pool.Rent<float>(pixels);
            var worldBuffer = pool.Rent<float>(3 * pixels);
            var pointConfidenceBuffer = pool.Rent<float>(pixels);
            var depth = depthBuffer.Span;
            var depthConfidence = depthConfidenceBuffer.Span;
            var world = worldBuffer.Span;
            var pointConfidence = pointConfidenceBuffer.Span;
            long d0 = 2L * v * pixels;
            long p0 = 4L * v * pixels;
            for (int i = 0; i < pixels; i++)
            {
                depth[i] = MathF.Exp(depthRaw[d0 + i]);
                depthConfidence[i] = 1f + MathF.Exp(depthRaw[d0 + pixels + i]);
                for (int c = 0; c < 3; c++)
                {
                    float x = pointsRaw[p0 + ((long)c * pixels) + i];
                    world[(3 * i) + c] = MathF.Sign(x) * (MathF.Exp(MathF.Abs(x)) - 1f);
                }

                pointConfidence[i] = 1f + MathF.Exp(pointsRaw[p0 + (3L * pixels) + i]);
            }

            result[v] = new ReconstructedView(width, height, views[v], depthBuffer.Memory, depthConfidenceBuffer.Memory, worldBuffer.Memory, pointConfidenceBuffer.Memory,
                DecodeCamera(pose.AsSpan(9 * v, 9), width, height)).Adopt(depthBuffer, depthConfidenceBuffer, worldBuffer, pointConfidenceBuffer);
        });
        IReadOnlyList<TrackedPoints>? tracks = null;
        if (tracking)
        {
            tracks = Track(trackFeatures!, views.Length, height / 2, width / 2, queries!, frames, cancellationToken);
        }

        return new SceneReconstructionResult(result, PointCloud(result, source, percentile, _model.BufferPool)) { Tracks = tracks };
    }

    // The tracker over the track feature maps; positions in prepared pixels, mapped back into each view's input image through its frame.
    private TrackedPoints[] Track(float[] features, int views, int height, int width, IReadOnlyList<Vector2> queries, ViewFrame[]? frames,
        CancellationToken cancellationToken)
    {
        var compiled = TrackGraph(views, queries.Count, cancellationToken);
        var inputs = compiled.Graph.Inputs.ToDictionary(v => v.Input!.Name, v => v);
        int rows = views * queries.Count;
        var (positions, visibility, confidence) = _tracking!.Track(features, views, height, width, queries, (correlations, flows, state, embeddings) =>
        {
            compiled.SetInput<float>(inputs[ReconstructionGraphs.TrackCorrelationsInput], correlations);
            compiled.SetInput<float>(inputs[ReconstructionGraphs.TrackFlowsInput], flows);
            compiled.SetInput<float>(inputs[ReconstructionGraphs.TrackStateInput], state);
            compiled.SetInput<float>(inputs[ReconstructionGraphs.TrackPositionsInput], embeddings);
            compiled.Run(new RunParameters());
            var delta = new float[2 * rows];
            var next = new float[(long)rows * _tracking.Channels];
            var vis = new float[rows];
            var conf = new float[rows];
            compiled.GetOutput<float>(ReconstructionGraphs.TrackDeltaOutput, delta);
            compiled.GetOutput<float>(ReconstructionGraphs.TrackStateOutput, next);
            compiled.GetOutput<float>(ReconstructionGraphs.TrackVisibilityOutput, vis);
            compiled.GetOutput<float>(ReconstructionGraphs.TrackConfidenceOutput, conf);
            return (delta, next, vis, conf);
        }, cancellationToken);
        var tracks = new TrackedPoints[views];
        for (int v = 0; v < views; v++)
        {
            var frame = frames?[v] ?? ViewFrame.Identity;
            tracks[v] = new TrackedPoints(positions[v], positions[v].Select(frame.ToImage).ToArray(), visibility[v], confidence[v]);
        }

        return tracks;
    }

    private CompiledModel TrackGraph(int views, int queries, CancellationToken cancellationToken)
    {
        var key = (views, queries);
        if (_trackCompiled is { } cached && cached.Key == key)
        {
            return cached.Compiled;
        }

        _trackCompiled?.Compiled.Dispose();
        _trackCompiled = null;
        var compiled = _model.CompileComponent(ModelComponentRoles.VisionEncoder, ReconstructionGraphs.TrackUpdate, symbolBounds: null,
            new Dictionary<string, long>
            {
                [ReconstructionGraphs.ViewsDimension] = views,
                [ReconstructionGraphs.QueriesDimension] = queries,
            }, cancellationToken);
        _trackCompiled = (key, compiled);
        return compiled;
    }

    /// <summary>VGGT's absT_quaR_FoV encoding as a camera: R from the quaternion (x, y, z, w), t, focal lengths from the fields of view (ReLU), centred principal point.</summary>
    internal static CameraParameters DecodeCamera(ReadOnlySpan<float> encoding, int width, int height)
    {
        var e = encoding.ToArray();
        e[7] = Math.Max(e[7], 0f);
        e[8] = Math.Max(e[8], 0f);
        float i = e[3];
        float j = e[4];
        float k = e[5];
        float r = e[6];
        float twoS = 2f / ((i * i) + (j * j) + (k * k) + (r * r));
        float[] extrinsic =
        [
            1 - (twoS * ((j * j) + (k * k))), twoS * ((i * j) - (k * r)), twoS * ((i * k) + (j * r)), e[0],
            twoS * ((i * j) + (k * r)), 1 - (twoS * ((i * i) + (k * k))), twoS * ((j * k) - (i * r)), e[1],
            twoS * ((i * k) - (j * r)), twoS * ((j * k) + (i * r)), 1 - (twoS * ((i * i) + (j * j))), e[2],
        ];
        float fy = height / 2f / MathF.Tan(e[7] / 2f);
        float fx = width / 2f / MathF.Tan(e[8] / 2f);
        return new CameraParameters(extrinsic, fx, fy, width / 2f, height / 2f, e.ToArray());
    }

    // The coloured cloud of every view's pixels whose confidence reaches the percentile over all views (and exceeds 1e-5, as VGGT's demo filters), turned from
    // OpenCV axes to +Y up.
    private static Mesh3D PointCloud(ReconstructedView[] views, ReconstructionPointSource source, float percentile, BufferPool pool)
    {
        float Confidence(ReconstructedView view, int i) => source == ReconstructionPointSource.PointMap ? view.PointConfidence.Span[i] : view.DepthConfidence.Span[i];
        int pixels = views[0].Width * views[0].Height;
        float threshold = float.NegativeInfinity;
        if (percentile > 0)
        {
            var all = new float[(long)views.Length * pixels];
            for (int v = 0; v < views.Length; v++)
            {
                for (int i = 0; i < pixels; i++)
                {
                    all[((long)v * pixels) + i] = Confidence(views[v], i);
                }
            }

            threshold = Percentile(all, percentile);
        }

        var positions = new List<float>();
        var colors = new List<byte>();
        foreach (var view in views)
        {
            for (int i = 0; i < pixels; i++)
            {
                float confidence = Confidence(view, i);
                if (!(confidence >= threshold && confidence > 1e-5f))
                {
                    continue;
                }

                System.Numerics.Vector3 p = source == ReconstructionPointSource.PointMap
                    ? new(view.WorldPoints.Span[3 * i], view.WorldPoints.Span[(3 * i) + 1], view.WorldPoints.Span[(3 * i) + 2])
                    : view.Camera.Unproject(i % view.Width, i / view.Width, view.Depth.Span[i]);
                if (!float.IsFinite(p.X) || !float.IsFinite(p.Y) || !float.IsFinite(p.Z))
                {
                    continue;
                }

                positions.Add(p.X);
                positions.Add(-p.Y);
                positions.Add(-p.Z);
                colors.Add(view.Rgb.Span[3 * i]);
                colors.Add(view.Rgb.Span[(3 * i) + 1]);
                colors.Add(view.Rgb.Span[(3 * i) + 2]);
            }
        }

        var positionBuffer = pool.RentCopy<float>(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(positions));
        var colorBuffer = pool.RentCopy<byte>(System.Runtime.InteropServices.CollectionsMarshal.AsSpan(colors));
        return new Mesh3D(positionBuffer, pool.Rent<int>(0), colorBuffer);
    }

    // numpy.percentile with linear interpolation; sorts the array in place.
    internal static float Percentile(float[] values, float percentile)
    {
        Array.Sort(values);
        double position = percentile / 100.0 * (values.Length - 1);
        int lower = (int)Math.Floor(position);
        int upper = Math.Min(lower + 1, values.Length - 1);
        double fraction = position - lower;
        return (float)(values[lower] + ((values[upper] - (double)values[lower]) * fraction));
    }

    private CompiledModel Graph(int views, int height, int width, bool tracking, CancellationToken cancellationToken)
    {
        var key = (views, height, width, tracking);
        if (_compiled is { } cached && cached.Key == key)
        {
            return cached.Compiled;
        }

        _compiled?.Compiled.Dispose();
        _compiled = null;
        var dimensions = new Dictionary<string, long>
        {
            [ReconstructionGraphs.ViewsDimension] = views,
            [ReconstructionGraphs.HeightDimension] = height,
            [ReconstructionGraphs.WidthDimension] = width,
        };
        if (tracking)
        {
            dimensions[ReconstructionGraphs.TrackingDimension] = 1;
        }

        var compiled = key == (_builtViews, _builtHeight, _builtWidth, false)
            ? _model.CompileComponent(ModelComponentRoles.VisionEncoder, ReconstructionGraphs.Reconstruct, null, cancellationToken: cancellationToken)
            : _model.CompileComponent(ModelComponentRoles.VisionEncoder, ReconstructionGraphs.Reconstruct, symbolBounds: null, dimensions, cancellationToken);
        _compiled = (key, compiled);
        return compiled;
    }

    public void Dispose()
    {
        _compiled?.Compiled.Dispose();
        _trackCompiled?.Compiled.Dispose();
        _gate.Dispose();
    }
}
