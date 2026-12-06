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
/// <para>
/// FiLM (openvla-oft's <c>FiLMedPrismaticVisionBackbone</c>, #1912), when the towers have <c>layers.{l}.film.scale</c> / <c>film.shift</c>: the
/// language embedding <c>e</c> is the mean of the prompt's token embeddings (input <see cref="FilmTokensInput"/>, the language model's
/// <c>token_embedding.weight</c>), and every block modulates its rows between the attention residual and the MLP:
/// <c>x · (1 + scale(e)) + shift(e)</c>.
/// </para>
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

    /// <summary>Input of FiLM models: the tokens whose embeddings are averaged into the language embedding, i32 [<see cref="FilmTokenSymbol"/>].</summary>
    public const string FilmTokensInput = "film_tokens";

    /// <summary>The symbol of <see cref="FilmTokensInput"/>'s length.</summary>
    public const string FilmTokenSymbol = "L";

    /// <summary>The language model's token embedding table, which FiLM models read.</summary>
    public const string TokenEmbedding = "token_embedding.weight";

    /// <summary>Whether a model's towers are FiLM-modulated (<see cref="FilmTokensInput"/>).</summary>
    /// <param name="weight">The model's weights.</param>
    public static bool HasFilm(Func<string, WeightInfo?> weight) => weight(FilmModule(0, 0) + ".scale.weight") is not null;

    // The FiLM projections of tower t's layer l.
    private static string FilmModule(int tower, int layer) => $"{TowerPrefix(tower)}layers.{layer}.film";

    /// <summary>Builds the graph.</summary>
    /// <param name="weight">The model's weights.</param>
    /// <param name="towers">The towers in channel order (all with the same patch grid).</param>
    public static ComputeGraph Build(Func<string, WeightInfo?> weight, IReadOnlyList<ImageTowerOptions> towers)
    {
        ArgumentOutOfRangeException.ThrowIfZero(towers.Count);
        int grid = towers[0].ImageSize / towers[0].Patch;
        int n = grid * grid;
        var b = new GraphBuilder(GraphName, weight);
        Value? language = null;
        if (HasFilm(weight))
        {
            using (b.Group("film"))
            {
                var tokens = b.Input(FilmTokensInput, InputRole.Other, DataType.I32, new Shape(Dim.Sym(FilmTokenSymbol)));
                var rows = b.Gather(b.Weight(TokenEmbedding), tokens);
                language = b.Emit1("Reduce", [rows], Attributes.From(("mode", "mean"), ("axes", new long[] { 0 }), ("keepdims", true)));
            }
        }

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
            int tower = i;
            Func<int, Value, Value>? film = language is null ? null : (layer, h) =>
            {
                string m = FilmModule(tower, layer);
                var gamma = b.LinearModule(language, m + ".scale");
                var beta = b.LinearModule(language, m + ".shift");
                return b.Add(b.Mul(h, b.Scale(gamma, 1f, 1f)), beta);
            };
            x = TowerBlocks.Layers(b, x, o.Tower, rows, causal: false, afterAttention: film);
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
