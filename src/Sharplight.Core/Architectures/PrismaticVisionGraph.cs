using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Architectures;

/// <summary>
/// The vision side of Prismatic VLMs (OpenVLA): one or two plain vision transformers over the same image, each with its own preprocessing
/// (input <c>patches.{i}</c>, the host-patchified image [grid², 3 · patch²]), each tapped after its last built layer (<see cref="TowerOptions.Layers"/>,
/// Prismatic takes the second-to-last block of the timm model, without the final norm); their patch rows (class and register rows dropped) are
/// concatenated channel-wise and the GELU MLP projector (<c>projector.fc1</c>, <c>fc2</c> and, for fused backbones, <c>fc3</c>, GELU between them)
/// maps them to the language model's width. Output <see cref="EmbeddingsOutput"/> [grid², hidden]. Tower weights as in <see cref="ImageTowerGraph"/>
/// under the prefix <c>vision.{i}.</c>.
/// </summary>
internal static class PrismaticVisionGraph
{
    /// <summary>The graph name.</summary>
    public const string GraphName = "prismatic_vision";

    /// <summary>The output: one language-model embedding row per image patch.</summary>
    public const string EmbeddingsOutput = "embeddings";

    /// <summary>The patches input of tower <paramref name="tower"/>.</summary>
    /// <param name="tower">The tower index.</param>
    public static string PatchesInput(int tower) => $"patches.{tower}";

    /// <summary>The weight prefix of tower <paramref name="tower"/>.</summary>
    /// <param name="tower">The tower index.</param>
    public static string TowerPrefix(int tower) => $"vision.{tower}.";

    /// <summary>The weight prefix of the projector.</summary>
    public const string ProjectorPrefix = "projector.";

    /// <summary>Builds the graph.</summary>
    /// <param name="weight">The model's weights.</param>
    /// <param name="towers">The towers in channel order (all with the same patch grid).</param>
    public static ComputeGraph Build(Func<string, WeightInfo?> weight, IReadOnlyList<ImageTowerOptions> towers)
    {
        ArgumentOutOfRangeException.ThrowIfZero(towers.Count);
        int grid = towers[0].ImageSize / towers[0].Patch;
        int n = grid * grid;
        var b = new GraphBuilder(GraphName, weight);
        var features = new Value[towers.Count];
        for (int i = 0; i < towers.Count; i++)
        {
            var o = towers[i];
            if (o.ImageSize / o.Patch != grid)
            {
                throw new NotSupportedException($"prismatic: tower {i} has a {o.ImageSize / o.Patch}² patch grid, tower 0 a {grid}² one.");
            }

            var patches = b.Input(PatchesInput(i), InputRole.Media, DataType.F32, new Shape(n, 3 * o.Patch * o.Patch));
            var x = ImageTowerGraph.Embed(b, patches, o, out int rows);
            x = TowerBlocks.Layers(b, x, o.Tower, rows, causal: false);
            features[i] = b.Slice(x, 0, rows - n, n);
        }

        var h = features.Length == 1 ? features[0] : b.Concat(1, features);
        using (b.Group("projector"))
        {
            h = b.Linear(h, ProjectorPrefix + "fc1.weight", ProjectorPrefix + "fc1.bias");
            h = b.Linear(b.Unary("Gelu", h), ProjectorPrefix + "fc2.weight", ProjectorPrefix + "fc2.bias");
            if (b.HasWeight(ProjectorPrefix + "fc3.weight"))
            {
                h = b.Linear(b.Unary("Gelu", h), ProjectorPrefix + "fc3.weight", ProjectorPrefix + "fc3.bias");
            }
        }

        b.Output(EmbeddingsOutput, h);
        return b.Build();
    }
}
