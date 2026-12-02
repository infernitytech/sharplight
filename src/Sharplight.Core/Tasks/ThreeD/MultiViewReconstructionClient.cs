using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.ThreeD;

/// <summary>
/// Multi-view reconstruction (VGGT): prepares the views (<see cref="MultiViewPreparation"/>), runs <see cref="ReconstructionGraphs.Reconstruct"/> built for the
/// request's view count and size (rebuilt through the adapter dimensions when they differ from the stored graph, the last one kept compiled), applies the heads'
/// activations and the camera decoding on the host, and builds the coloured point cloud from the depth maps and cameras (or the point map), leaving out the
/// least confident share of the pixels.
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
    private ((int Views, int Height, int Width) Key, CompiledModel Compiled)? _compiled;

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
        Capabilities = new(AcceptsImage: true, AcceptsPrompt: false, MeshOutputKind.PointCloud, HasColors: true, Denoises: false, MaxImages: _maxViews);
        Metadata = TaskClientMetadata.For(model.Definition);
    }

    public TaskClientMetadata Metadata { get; }

    public MeshGeneratorCapabilities Capabilities { get; }

    public object? GetService(Type serviceType, object? serviceKey = null)
        => serviceKey is null && serviceType.IsInstanceOfType(_model) ? _model : null;

    public async Task<Mesh3D> GenerateAsync(MeshGenerationRequest request, MeshGenerationOptions? options = null, IProgress<double>? progress = null,
        CancellationToken cancellationToken = default)
        => (await ReconstructAsync(request, options, progress, cancellationToken).ConfigureAwait(false)).PointCloud;

    public Task<SceneReconstruction> ReconstructAsync(MeshGenerationRequest request, MeshGenerationOptions? options = null, IProgress<double>? progress = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        var views = request.Views;
        if (views.Count == 0)
        {
            throw new ArgumentException("VGGT reconstructs a scene from images; the request has none.", nameof(request));
        }

        if (views.Count > _maxViews)
        {
            throw new ArgumentException($"VGGT takes at most {_maxViews} views per request, got {views.Count}.", nameof(request));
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

        var source = options?.PointSource ?? ReconstructionPointSource.DepthAndCameras;
        var fit = options?.ViewFit ?? ViewFit.Crop;
        cancellationToken.ThrowIfCancellationRequested();
        return BackgroundCompute.RunAsync(_gate, () =>
        {
            var (rgb, width, height) = MultiViewPreparation.Prepare(views, fit, _side, _patch);
            progress?.Report(0.05);
            cancellationToken.ThrowIfCancellationRequested();
            var result = Reconstruct(rgb, width, height, source, percentile, cancellationToken);
            progress?.Report(1.0);
            return result;
        }, cancellationToken);
    }

    /// <summary>The raw graph outputs for prepared views: pose encodings [S, 9] and the depth [S, 2, H, W] and point [S, 4, H, W] heads before activation.</summary>
    internal (float[] Pose, float[] Depth, float[] Points) Run(byte[][] views, int width, int height, CancellationToken cancellationToken = default)
    {
        var compiled = Graph(views.Length, height, width, cancellationToken);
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
        return (pose, depth, points);
    }

    /// <summary>Runs the network on prepared views and decodes the result.</summary>
    internal SceneReconstruction Reconstruct(byte[][] views, int width, int height, ReconstructionPointSource source, float percentile,
        CancellationToken cancellationToken = default)
    {
        var (pose, depthRaw, pointsRaw) = Run(views, width, height, cancellationToken);
        int pixels = width * height;
        var result = new ReconstructedView[views.Length];
        Parallel.For(0, views.Length, v =>
        {
            var depth = new float[pixels];
            var depthConfidence = new float[pixels];
            var world = new float[3 * pixels];
            var pointConfidence = new float[pixels];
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

            result[v] = new ReconstructedView(width, height, views[v], depth, depthConfidence, world, pointConfidence,
                DecodeCamera(pose.AsSpan(9 * v, 9), width, height));
        });
        return new SceneReconstruction(result, PointCloud(result, source, percentile));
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
        return new CameraParameters(extrinsic, fx, fy, width / 2f, height / 2f, e);
    }

    // The coloured cloud of every view's pixels whose confidence reaches the percentile over all views (and exceeds 1e-5, as VGGT's demo filters), turned from
    // OpenCV axes to +Y up.
    private static Mesh3D PointCloud(ReconstructedView[] views, ReconstructionPointSource source, float percentile)
    {
        float Confidence(ReconstructedView view, int i) => source == ReconstructionPointSource.PointMap ? view.PointConfidence[i] : view.DepthConfidence[i];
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
                    ? new(view.WorldPoints[3 * i], view.WorldPoints[(3 * i) + 1], view.WorldPoints[(3 * i) + 2])
                    : view.Camera.Unproject(i % view.Width, i / view.Width, view.Depth[i]);
                if (!float.IsFinite(p.X) || !float.IsFinite(p.Y) || !float.IsFinite(p.Z))
                {
                    continue;
                }

                positions.Add(p.X);
                positions.Add(-p.Y);
                positions.Add(-p.Z);
                colors.Add(view.Rgb[3 * i]);
                colors.Add(view.Rgb[(3 * i) + 1]);
                colors.Add(view.Rgb[(3 * i) + 2]);
            }
        }

        return new Mesh3D(positions.ToArray(), ReadOnlyMemory<int>.Empty, colors.ToArray());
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

    private CompiledModel Graph(int views, int height, int width, CancellationToken cancellationToken)
    {
        var key = (views, height, width);
        if (_compiled is { } cached && cached.Key == key)
        {
            return cached.Compiled;
        }

        _compiled?.Compiled.Dispose();
        _compiled = null;
        var compiled = key == (_builtViews, _builtHeight, _builtWidth)
            ? _model.CompileComponent(ModelComponentRoles.VisionEncoder, ReconstructionGraphs.Reconstruct, null, cancellationToken)
            : _model.CompileComponent(ModelComponentRoles.VisionEncoder, ReconstructionGraphs.Reconstruct, symbolBounds: null,
                new Dictionary<string, long>
                {
                    [ReconstructionGraphs.ViewsDimension] = views,
                    [ReconstructionGraphs.HeightDimension] = height,
                    [ReconstructionGraphs.WidthDimension] = width,
                }, cancellationToken);
        _compiled = (key, compiled);
        return compiled;
    }

    public void Dispose()
    {
        _compiled?.Compiled.Dispose();
        _gate.Dispose();
    }
}
