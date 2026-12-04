using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;

namespace Sharplight.ThreeD;

/// <summary>
/// Image-to-mesh with a triplane model (TripoSR): prepares the image, runs <see cref="TriplaneGraphs.Triplane"/> once, evaluates the density on the whole
/// marching-cubes grid with <see cref="TriplaneGraphs.Density"/> (the planes sampled on the grid lattice on the host), extracts the surface at the model's
/// threshold, and colours its vertices with <see cref="TriplaneGraphs.Points"/>. The mesh comes out turned the way TripoSR's demo shows it (its z axis up
/// becomes +Y up): (x, y, z) → (−y, z, −x).
/// </summary>
internal sealed class TriplaneMeshGeneratorClient : IMeshGenerator
{
    private const int MinResolution = 8;
    private const int MaxResolution = 1024;

    private readonly TaskModel _model;
    private readonly CompiledModel _triplane;
    private readonly CompiledModel _points;
    private readonly Graph.Value _patchesInput;
    private readonly Graph.Value _featuresInput;
    private readonly int _imageSize;
    private readonly int _patchSize;
    private readonly float _foregroundRatio;
    private readonly float _radius;
    private readonly float _densityBias;
    private readonly float _threshold;
    private readonly int _builtResolution;
    private readonly int _channels;
    private readonly int _planeHeight;
    private readonly int _planeWidth;
    private readonly int _pointRows;
    private readonly SemaphoreSlim _gate = new(1, 1);
    private (int Resolution, CompiledModel Compiled)? _density;

    public TriplaneMeshGeneratorClient(TaskModel model)
    {
        _model = model;
        var extractor = model.Description.Component(ModelComponentRoles.FeatureExtractor);
        _imageSize = extractor.Config[TriplaneGraphs.ImageSizeKey].GetInt32();
        _patchSize = extractor.Config[TriplaneGraphs.PatchSizeKey].GetInt32();
        _foregroundRatio = extractor.Config.TryGetValue(TriplaneGraphs.ForegroundRatioKey, out var ratio) ? ratio.GetSingle() : 0.85f;
        var decoder = model.Description.Component(ModelComponentRoles.Decoder);
        _radius = decoder.Config[TriplaneGraphs.RadiusKey].GetSingle();
        _densityBias = decoder.Config[TriplaneGraphs.DensityBiasKey].GetSingle();
        _threshold = decoder.Config[TriplaneGraphs.ThresholdKey].GetSingle();
        _builtResolution = decoder.Config[TriplaneGraphs.ResolutionKey].GetInt32();
        _triplane = model.CompileComponent(ModelComponentRoles.VisionEncoder, TriplaneGraphs.Triplane);
        try
        {
            _points = model.CompileComponent(ModelComponentRoles.Decoder, TriplaneGraphs.Points);
        }
        catch
        {
            _triplane.Dispose();
            throw;
        }

        _patchesInput = _triplane.Graph.Inputs.First(v => v.Input!.Name == TriplaneGraphs.PatchesInput);
        _featuresInput = _points.Graph.Inputs.First(v => v.Input!.Name == TriplaneGraphs.FeaturesInput);
        _pointRows = (int)_featuresInput.Shape[0].Fixed;
        var planes = _triplane.Graph.Outputs[TriplaneGraphs.TriplanesOutput].Shape;
        _channels = (int)planes[1].Fixed;
        _planeHeight = (int)planes[2].Fixed;
        _planeWidth = (int)planes[3].Fixed;
        Metadata = TaskClientMetadata.For(model.Definition);
    }

    public TaskClientMetadata Metadata { get; }

    public MeshGenerationCapabilities Capabilities { get; } = new(SupportsImage: true, SupportsPrompt: false, MeshOutputKind.TriangleMesh, SupportsColors: true, SupportsDenoising: false);

    public MeshGenerationDefaults Defaults => new(Resolution: _builtResolution);

    public object? GetService(Type serviceType, object? serviceKey = null)
        => serviceKey is null && serviceType.IsInstanceOfType(_model) ? _model : null;

    public Task<MeshGenerationResult> GenerateAsync(MeshGenerationRequest request, MeshGenerationOptions? options = null, IProgress<double>? progress = null,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        var view = request.Views.Count > 0 ? request.Views[0] : throw new ArgumentException("TripoSR reconstructs an object from an image; the request has none.", nameof(request));
        var image = view.Image;
        image.Validate();
        int resolution = options?.Resolution ?? _builtResolution;
        if (resolution < MinResolution || resolution > MaxResolution)
        {
            throw new ArgumentOutOfRangeException(nameof(options), $"The grid resolution must be between {MinResolution} and {MaxResolution}, got {resolution}.");
        }

        float ratio = options?.ForegroundRatio ?? _foregroundRatio;
        if (!(ratio > 0f && ratio <= 1f))
        {
            throw new ArgumentOutOfRangeException(nameof(options), $"The foreground ratio must be in (0, 1], got {ratio}.");
        }

        bool removeBackground = options?.RemoveBackground ?? true;
        byte[]? alpha = view.ForegroundAlpha.IsEmpty ? null : view.ForegroundAlpha.AsArray();
        if (alpha is not null && alpha.Length != image.Width * image.Height)
        {
            throw new ArgumentException($"The foreground alpha has {alpha.Length} entries; the {image.Width}x{image.Height} image needs {image.Width * image.Height}.",
                nameof(request));
        }

        cancellationToken.ThrowIfCancellationRequested();
        return BackgroundCompute.RunAsync(_gate, () => new MeshGenerationResult(Generate(image, alpha, removeBackground, ratio, resolution, progress, cancellationToken)), cancellationToken);
    }

    /// <summary>The triplanes [3, C, H, W] of a prepared image (tests compare them with the reference).</summary>
    internal float[] Triplanes(Vision.RgbImage prepared)
    {
        _triplane.SetInput<float>(_patchesInput, TriplaneImagePreparation.Patches(prepared, _imageSize, _patchSize));
        _triplane.Run(new RunParameters());
        var planes = new float[3 * _channels * _planeHeight * _planeWidth];
        _triplane.GetOutput<float>(TriplaneGraphs.TriplanesOutput, planes);
        return planes;
    }

    /// <summary>
    /// The density (after the bias and exponential) on the <paramref name="resolution"/>³ grid over the model's cube, x-major (tests compare it with the
    /// reference).
    /// </summary>
    internal float[] DensityGrid(float[] planes, int resolution, IProgress<double>? progress = null, CancellationToken cancellationToken = default)
    {
        var compiled = DensityGraph(resolution, cancellationToken);
        var inputs = compiled.Graph.Inputs.ToDictionary(v => v.Input!.Name, StringComparer.Ordinal);
        int slices = (int)inputs[TriplaneGraphs.XyInput].Shape[0].Fixed;
        var coordinates = TriplaneSampler.GridCoordinates(resolution, _radius);
        var xyLattice = TriplaneSampler.Lattice(planes, 0, _channels, _planeHeight, _planeWidth, coordinates);
        var xzLattice = TriplaneSampler.Lattice(planes, 1, _channels, _planeHeight, _planeWidth, coordinates);
        var yzLattice = TriplaneSampler.Lattice(planes, 2, _channels, _planeHeight, _planeWidth, coordinates);
        int row = resolution * _channels;
        var xy = new float[slices * row];
        var xz = new float[slices * row];
        long area = (long)resolution * resolution;
        var raw = new float[slices * area];
        var field = new float[area * resolution];
        for (int first = 0; first < resolution; first += slices)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int count = Math.Min(slices, resolution - first);
            Array.Clear(xy);
            Array.Clear(xz);
            Array.Copy(xyLattice, (long)first * row, xy, 0, (long)count * row);
            Array.Copy(xzLattice, (long)first * row, xz, 0, (long)count * row);
            compiled.SetInput<float>(inputs[TriplaneGraphs.XyInput], xy);
            compiled.SetInput<float>(inputs[TriplaneGraphs.XzInput], xz);
            compiled.SetInput<float>(inputs[TriplaneGraphs.YzInput], yzLattice);
            compiled.Run(new RunParameters());
            compiled.GetOutput<float>(TriplaneGraphs.DensityOutput, raw);
            long offset = first * area;
            Parallel.For(0, (int)(count * area / resolution), r =>
            {
                long start = (long)r * resolution;
                for (long p = start; p < start + resolution; p++)
                {
                    field[offset + p] = Math.Min(MathF.Exp(raw[p] + _densityBias), float.MaxValue / 4);
                }
            });
            progress?.Report(0.1 + (0.75 * (first + count) / resolution));
        }

        return field;
    }

    private Mesh3D Generate(Vision.RgbImage image, byte[]? alpha, bool removeBackground, float ratio, int resolution, IProgress<double>? progress, CancellationToken cancellationToken)
    {
        var prepared = TriplaneImagePreparation.Prepare(image, alpha, removeBackground, ratio);
        var planes = Triplanes(prepared);
        progress?.Report(0.1);
        var field = DensityGrid(planes, resolution, progress, cancellationToken);
        var (grid, indices) = MarchingCubes.Extract(field, resolution, resolution, resolution, _threshold);
        int vertices = grid.Length / 3;
        float scale = 2f * _radius / (resolution - 1);
        var world = new float[grid.Length];
        for (int i = 0; i < grid.Length; i++)
        {
            world[i] = (grid[i] * scale) - _radius;
        }

        var colors = Colors(planes, world, vertices, cancellationToken);
        var pool = _model.BufferPool;
        var owner = pool.Rent<float>(world.Length);
        var positions = owner.Span;
        for (int v = 0; v < vertices; v++)
        {
            positions[3 * v] = -world[(3 * v) + 1];
            positions[(3 * v) + 1] = world[(3 * v) + 2];
            positions[(3 * v) + 2] = -world[3 * v];
        }

        progress?.Report(1.0);
        return new Mesh3D(owner.Memory, indices, colors).Adopt(owner).WithNormals(pool);
    }

    // The decoder's colour at each vertex: sigmoid of its colour channels, in 8 bits.
    private byte[] Colors(float[] planes, float[] world, int vertices, CancellationToken cancellationToken)
    {
        var colors = new byte[3 * vertices];
        int width = 3 * _channels;
        var features = new float[_pointRows * width];
        var output = new float[_pointRows * 4];
        for (int first = 0; first < vertices; first += _pointRows)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int count = Math.Min(_pointRows, vertices - first);
            Array.Clear(features);
            Parallel.For(0, count, i =>
            {
                int v = first + i;
                TriplaneSampler.Sample(planes, _channels, _planeHeight, _planeWidth, world[3 * v] / _radius, world[(3 * v) + 1] / _radius, world[(3 * v) + 2] / _radius,
                    features.AsSpan(i * width, width));
            });
            _points.SetInput<float>(_featuresInput, features);
            _points.Run(new RunParameters());
            _points.GetOutput<float>(TriplaneGraphs.DecoderOutput, output);
            for (int i = 0; i < count; i++)
            {
                for (int c = 0; c < 3; c++)
                {
                    float value = 1f / (1f + MathF.Exp(-output[(4 * i) + 1 + c]));
                    colors[(3 * (first + i)) + c] = (byte)Math.Clamp((int)MathF.Round(value * 255f), 0, 255);
                }
            }
        }

        return colors;
    }

    private CompiledModel DensityGraph(int resolution, CancellationToken cancellationToken)
    {
        if (_density is { } cached && cached.Resolution == resolution)
        {
            return cached.Compiled;
        }

        _density?.Compiled.Dispose();
        _density = null;
        var compiled = resolution == _builtResolution
            ? _model.CompileComponent(ModelComponentRoles.Decoder, TriplaneGraphs.Density, null, cancellationToken: cancellationToken)
            : _model.CompileComponent(ModelComponentRoles.Decoder, TriplaneGraphs.Density, symbolBounds: null,
                new Dictionary<string, long> { [TriplaneGraphs.ResolutionDimension] = resolution }, cancellationToken);
        _density = (resolution, compiled);
        return compiled;
    }

    public void Dispose()
    {
        _density?.Compiled.Dispose();
        _triplane.Dispose();
        _points.Dispose();
        _gate.Dispose();
    }
}
