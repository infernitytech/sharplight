using Sharplight.Tasks;
using Sharplight.ThreeD;

namespace Sharplight.Studio.Tests.Fakes;

/// <summary>A 3D generator that returns a coloured torus (or its vertices as a point cloud), and records what it was asked.</summary>
internal sealed class FakeMeshGenerator : IMeshGenerator
{
    public TaskClientMetadata Metadata { get; } = new(Sharplight.Models.ModelKinds.ThreeDGeneration, "fake-triposr", "triposr");

    public MeshGenerationCapabilities Capabilities { get; init; } = new(SupportsImage: true, SupportsPrompt: false, MeshOutputKind.TriangleMesh);

    public MeshGenerationDefaults Defaults { get; init; } = new();

    /// <summary>When set, the generation throws it.</summary>
    public Exception? Failure { get; set; }

    /// <summary>Every request.</summary>
    public List<MeshGenerationRequest> Requests { get; } = [];

    /// <summary>The options of every request.</summary>
    public List<MeshGenerationOptions?> Options { get; } = [];

    public Task<MeshGenerationResult> GenerateAsync(MeshGenerationRequest request, MeshGenerationOptions? options = null, IProgress<double>? progress = null,
        CancellationToken cancellationToken = default)
    {
        Requests.Add(request);
        Options.Add(options);
        if (Failure is { } failure)
        {
            throw failure;
        }

        progress?.Report(1);
        var torus = Torus(48, 24);
        return Task.FromResult(new MeshGenerationResult(Capabilities.Output == MeshOutputKind.PointCloud ? new Mesh3D(torus.Positions, ReadOnlyMemory<int>.Empty, torus.Colors) : torus));
    }

    /// <summary>A torus around the Y axis (outer radius 1, tube 0.35), coloured from warm at the top to cool at the bottom.</summary>
    /// <param name="segments">Steps around the ring.</param>
    /// <param name="sides">Steps around the tube.</param>
    public static Mesh3D Torus(int segments, int sides)
    {
        var positions = new List<float>();
        var colors = new List<byte>();
        var indices = new List<int>();
        for (int i = 0; i < segments; i++)
        {
            double u = 2 * Math.PI * i / segments;
            for (int j = 0; j < sides; j++)
            {
                double v = 2 * Math.PI * j / sides;
                double r = 0.65 + (0.35 * Math.Cos(v));
                float y = (float)(0.35 * Math.Sin(v));
                positions.AddRange([(float)(r * Math.Cos(u)), y, (float)(r * Math.Sin(u))]);
                double t = (y / 0.35 + 1) / 2;
                colors.AddRange([(byte)(90 + (150 * t)), (byte)(110 + (40 * Math.Sin(u))), (byte)(230 - (150 * t))]);
                int a = (i * sides) + j;
                int b = (((i + 1) % segments) * sides) + j;
                int c = (((i + 1) % segments) * sides) + ((j + 1) % sides);
                int d = (i * sides) + ((j + 1) % sides);
                indices.AddRange([a, c, b, a, d, c]);
            }
        }

        return new Mesh3D(positions.ToArray(), indices.ToArray(), colors.ToArray());
    }

    public object? GetService(Type serviceType, object? serviceKey = null) => null;

    public void Dispose()
    {
    }
}
