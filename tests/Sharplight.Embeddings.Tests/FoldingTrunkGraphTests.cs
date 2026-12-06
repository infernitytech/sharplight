using Sharplight.Architectures;
using Sharplight.Bio;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tensors;
using Sharplight.Tests;

namespace Sharplight.Embeddings.Tests;

/// <summary>
/// ESMFold's folding trunk as a device graph (#1870, <see cref="FoldingTrunkGraph"/> through <see cref="DeviceFoldingTrunk"/>) against the host blocks
/// (<see cref="FoldingTrunkBlock"/>) on random weights of a small trunk: two blocks, C_s 64, C_z 32, at a padded length (37 residues in a 64 bucket)
/// and an exact one (64), so the padding masks of the attentions and triangle multiplications are checked as well as the arithmetic.
/// </summary>
public class FoldingTrunkGraphTests
{
    private const string Prefix = ProteinFoldingHead.Prefix + "trunk.blocks.";
    private const int Cs = 64;
    private const int Cz = 32;
    private const int Inner = 16;
    private const int Blocks = 2;
    private static readonly EsmFoldConfig s_config = new() { Blocks = Blocks, SequenceHeadWidth = 16, PairwiseHeadWidth = 8 };

    [Theory]
    [InlineData("cpu", 37)]
    [InlineData("cpu", 64)]
    [InlineData("vulkan", 37)]
    [InlineData("vulkan", 64)]
    [InlineData("vulkan", 100)]
    public void MatchesTheHostBlocks(string device, int n)
    {
        Env.Init();
        var target = Env.Device(device).Device;
        var weights = Weights(new Random(1870), Blocks, Cs, Cz, Inner, s_config);
        var random = new Random(n);
        var s = Values(random, n * Cs, 1f);
        var z = Values(random, n * n * Cz, 1f);
        var hostS = (float[])s.Clone();
        var hostZ = (float[])z.Clone();
        for (int b = 0; b < Blocks; b++)
        {
            new FoldingTrunkBlock(weights, Prefix + b, s_config).Run(hostS, hostZ, n);
        }

        using var trunk = new DeviceFoldingTrunk(graph => CompiledModel.Compile(graph, new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = target }],
            Compile = new CompileOptions { MaxTokens = 1, ContextLength = 1 },
        }), name => weights.GetValueOrDefault(name), s_config);
        trunk.Run(s, z, n);
        double sError = MaxRelative(hostS, s);
        double zError = MaxRelative(hostZ, z);
        TestContext.Current.TestOutputHelper?.WriteLine($"{device} n={n}: s {sError:E2}, z {zError:E2}");
        double bound = device == "cpu" ? 1e-4 : 1e-2;
        Assert.True(sError < bound, $"s: max error {sError:E2} of the largest value");
        Assert.True(zError < bound, $"z: max error {zError:E2} of the largest value");
    }

    // max |a − b| / max |a|.
    private static double MaxRelative(float[] expected, float[] actual)
    {
        double scale = 0, error = 0;
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.True(float.IsFinite(actual[i]), $"value {i} is {actual[i]}");
            scale = Math.Max(scale, Math.Abs(expected[i]));
            error = Math.Max(error, Math.Abs(expected[i] - actual[i]));
        }

        return error / scale;
    }

    private static float[] Values(Random random, int count, float scale)
    {
        var values = new float[count];
        for (int i = 0; i < count; i++)
        {
            values[i] = (float)((random.NextDouble() * 2) - 1) * scale;
        }

        return values;
    }

    // The weights of transformers' EsmFoldTriangularSelfAttentionBlock (biases where transformers has them). With shared, every block gets block 0's
    // values (for compiling a trunk of real sizes without gigabytes of random numbers).
    internal static Dictionary<string, WeightInfo> Weights(Random random, int blocks, int cs, int cz, int inner, EsmFoldConfig config, bool shared = false)
    {
        var weights = new Dictionary<string, WeightInfo>();
        void Add(string name, float[] values, params long[] shape)
            => weights[name] = new WeightInfo { Name = name, Type = DataType.F32, Shape = new Shape(shape.Select(Dim.Of)), Source = new MemSource(WeightValues.ToBytes(values)) };

        void Norm(string module, int c)
        {
            Add(module + ".weight", [.. Values(random, c, 0.2f).Select(v => v + 1f)], c);
            Add(module + ".bias", Values(random, c, 0.1f), c);
        }

        void Linear(string module, int outputs, int inputs, bool bias = true)
        {
            Add(module + ".weight", Values(random, outputs * inputs, 1.5f / MathF.Sqrt(inputs)), outputs, inputs);
            if (bias)
            {
                Add(module + ".bias", Values(random, outputs, 0.1f), outputs);
            }
        }

        void Mlp(string module, int c)
        {
            Norm(module + ".mlp.0", c);
            Linear(module + ".mlp.1", 4 * c, c);
            Linear(module + ".mlp.3", c, 4 * c);
        }

        for (int b = 0; b < (shared ? 1 : blocks); b++)
        {
            string m = Prefix + b;
            Norm(m + ".layernorm_1", cs);
            Linear(m + ".seq_attention.proj", 3 * cs, cs, bias: false);
            Linear(m + ".seq_attention.g_proj", cs, cs);
            Linear(m + ".seq_attention.o_proj", cs, cs);
            Norm(m + ".pair_to_sequence.layernorm", cz);
            Linear(m + ".pair_to_sequence.linear", cs / config.SequenceHeadWidth, cz, bias: false);
            Mlp(m + ".mlp_seq", cs);
            Norm(m + ".sequence_to_pair.layernorm", cs);
            Linear(m + ".sequence_to_pair.proj", 2 * inner, cs);
            Linear(m + ".sequence_to_pair.o_proj", cz, 2 * inner);
            foreach (string direction in new[] { "out", "in" })
            {
                string t = $"{m}.tri_mul_{direction}";
                Norm(t + ".layer_norm_in", cz);
                Norm(t + ".layer_norm_out", cz);
                foreach (string linear in new[] { "a_p", "a_g", "b_p", "b_g", "g", "z" })
                {
                    Linear($"{t}.linear_{linear}", cz, cz);
                }
            }

            foreach (string node in new[] { "start", "end" })
            {
                string t = $"{m}.tri_att_{node}";
                int heads = cz / config.PairwiseHeadWidth;
                Norm(t + ".layer_norm", cz);
                Linear(t + ".linear", heads, cz, bias: false);
                Linear(t + ".mha.linear_q", cz, cz, bias: false);
                Linear(t + ".mha.linear_k", cz, cz, bias: false);
                Linear(t + ".mha.linear_v", cz, cz, bias: false);
                Linear(t + ".mha.linear_g", cz, cz);
                Linear(t + ".mha.linear_o", cz, cz);
            }

            Mlp(m + ".mlp_pair", cz);
        }

        if (shared)
        {
            string first = Prefix + "0.";
            foreach (var w in weights.Values.ToList())
            {
                for (int b = 1; b < blocks; b++)
                {
                    string name = Prefix + b + "." + w.Name[first.Length..];
                    weights[name] = new WeightInfo { Name = name, Type = w.Type, Shape = w.Shape, Source = w.Source };
                }
            }
        }

        return weights;
    }
}
