using System.Numerics;
using Sharplight.Tasks;
using Sharplight.ThreeD;

namespace Sharplight.Studio.Tests.Fakes;

/// <summary>
/// A multi-view reconstruction model with a tracking head (VGGT-like): returns a torus point cloud and, for track queries, per view the queries shifted 10 px
/// right per view, query 0 hidden in the last view and query 1 unsure everywhere. Records what it was asked.
/// </summary>
internal sealed class FakeSceneReconstructor : ISceneReconstructor
{
    /// <summary>The prepared views' size (8 × 6) and the depth of every pixel.</summary>
    public const int Side = 8;
    public const float Depth = 2;

    public TaskClientMetadata Metadata { get; } = new(Sharplight.Models.ModelKinds.ThreeDGeneration, "fake-vggt", "vggt");

    public MeshGenerationCapabilities Capabilities { get; init; } =
        new(SupportsImage: true, SupportsPrompt: false, MeshOutputKind.PointCloud, MaxImages: 4) { MaxTrackQueries = 8 };

    public MeshGenerationDefaults Defaults { get; init; } = new();

    /// <summary>Every request of <see cref="ReconstructAsync"/>.</summary>
    public List<MeshGenerationRequest> Reconstructions { get; } = [];

    /// <summary>Every request of <see cref="GenerateAsync"/>.</summary>
    public List<MeshGenerationRequest> Generations { get; } = [];

    public async Task<MeshGenerationResult> GenerateAsync(MeshGenerationRequest request, MeshGenerationOptions? options = null, IProgress<double>? progress = null,
        CancellationToken cancellationToken = default)
    {
        Generations.Add(request);
        return new((await Reconstruct(request)).PointCloud);
    }

    public Task<SceneReconstructionResult> ReconstructAsync(MeshGenerationRequest request, SceneReconstructionOptions? options = null, IProgress<double>? progress = null,
        CancellationToken cancellationToken = default)
    {
        Reconstructions.Add(request);
        return Reconstruct(request);
    }

    private static Task<SceneReconstructionResult> Reconstruct(MeshGenerationRequest request)
    {
        int pixels = Side * (Side - 2);
        var camera = new CameraParameters(new float[] { 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0 }, 1, 1, 0, 0, new float[9]);
        var views = request.Views.Select(_ => new ReconstructedView(Side, Side - 2, new byte[3 * pixels], Enumerable.Repeat(Depth, pixels).ToArray(),
            new float[pixels], new float[3 * pixels], new float[pixels], camera)).ToArray();
        var torus = FakeMeshGenerator.Torus(48, 24);
        var cloud = new Mesh3D(torus.Positions, ReadOnlyMemory<int>.Empty, torus.Colors);
        IReadOnlyList<TrackedPoints>? tracks = null;
        if (request.TrackQueries is { Count: > 0 } queries)
        {
            int n = queries.Count;
            tracks = [.. views.Select((_, v) => new TrackedPoints(
                Enumerable.Repeat(new Vector2(1, 1), n).ToArray(),
                queries.Select(q => q + new Vector2(10 * v, 0)).ToArray(),
                Enumerable.Range(0, n).Select(i => v == views.Length - 1 && v > 0 && i == 0 ? 0.2f : 0.9f).ToArray(),
                Enumerable.Range(0, n).Select(i => i == 1 ? 0.1f : 0.8f).ToArray()))];
        }

        return Task.FromResult(new SceneReconstructionResult(views, cloud) { Tracks = tracks });
    }

    public object? GetService(Type serviceType, object? serviceKey = null) => null;

    public void Dispose()
    {
    }
}
