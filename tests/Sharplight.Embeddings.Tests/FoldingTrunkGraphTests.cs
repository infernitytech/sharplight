using Sharplight.Architectures;
using Sharplight.Bio;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tensors;
using Sharplight.Tests;

namespace Sharplight.Embeddings.Tests;

/// <summary>
/// ESMFold's trunk passes as a device graph (#1870, #1920: <see cref="FoldingTrunkGraph"/> through <see cref="DeviceFoldingTrunk"/>) against the host
/// arithmetic (recycling norms and embeddings as <c>EsmFold</c>, <see cref="FoldingTrunkBlock"/>s, <c>trunk2sm</c>, the structure module's pair norm and
/// pair bias, the aligned-error head, and the structure module's blocks, angles and atoms as <see cref="StructureModule"/>, #1951) on random
/// weights of a small trunk: two blocks, C_s 64, C_z 32, a structure module of 3 blocks with 4 IPA heads, at a padded length (37 residues in a 64
/// bucket) and an exact one (64), two passes (the second recycles the first's states with random distogram bins), random residue types, so the
/// padding masks of the attentions and triangle multiplications are checked as well as the arithmetic.
/// </summary>
public class FoldingTrunkGraphTests
{
    private const string Head = ProteinFoldingHead.Prefix;
    private const string Prefix = Head + "trunk.blocks.";
    private const int Cs = 64;
    private const int Cz = 32;
    private const int Inner = 16;
    private const int Blocks = 2;
    private const int StructureS = 24;
    private const int StructureZ = 16;
    private const int IpaHeads = 4;
    private const int ResnetWidth = 16;
    private const int PositionBins = 8;
    private const int DistogramBins = 15;
    private const int ErrorBins = FoldingTrunkGraph.AlignedErrorBins;
    private static readonly EsmFoldConfig s_config = new()
    {
        Blocks = Blocks, SequenceHeadWidth = 16, PairwiseHeadWidth = 8, PositionBins = PositionBins, StructureBlocks = 3, IpaHeads = IpaHeads, IpaDim = 8,
        QkPoints = 2, VPoints = 3,
    };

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
        var weights = Weights(new Random(1870));
        var random = new Random(n);
        var s0 = Values(random, n * Cs, 1f);
        var bins = new int[n * n];
        var secondBins = Enumerable.Range(0, n * n).Select(_ => random.Next(DistogramBins)).ToArray();
        var restypes = Enumerable.Range(0, n).Select(_ => random.Next(ResidueConstants.RestypeCount)).ToArray();

        using var trunk = new DeviceFoldingTrunk(graph => CompiledModel.Compile(graph, new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = target }],
            Compile = new CompileOptions { MaxTokens = 1, ContextLength = 1 },
        }), name => weights.GetValueOrDefault(name), s_config);
        trunk.Begin(s0, restypes);
        var host = new HostPass(weights, n);
        var structure = new StructureModule(weights, Head + "trunk.structure_module", s_config);
        double bound = device == "cpu" ? 1e-4 : 1e-2;
        var previousS = new float[n * Cs];
        var previousZ = new float[n * n * Cz];
        foreach (var (passBins, pass) in new[] { (bins, 0), (secondBins, 1) })
        {
            var expected = host.Run(s0, previousS, previousZ, passBins);
            var (atom14, state) = trunk.Pass(passBins, recycle: pass == 0);
            var (single, pair, pairBias) = trunk.StructureInputs();
            Compare($"{device} n={n} pass {pass} single", expected.Single, single, bound);
            Compare($"{device} n={n} pass {pass} pair", expected.Pair, pair, bound);
            Compare($"{device} n={n} pass {pass} pair bias", expected.PairBias, pairBias, bound);
            // The structure module on the graph's own inputs, so its error is not the trunk's carried through it.
            var (expectedAtoms, expectedState) = structure.Run(single, pair, pairBias, restypes);
            Compare($"{device} n={n} pass {pass} structure state", expectedState, state, bound);
            Compare($"{device} n={n} pass {pass} atom14", expectedAtoms, atom14, bound);
            float ptm = trunk.Ptm(out var alignedError);
            Compare($"{device} n={n} pass {pass} aligned error", expected.AlignedError, alignedError, bound);
            Assert.True(Math.Abs(expected.Ptm - ptm) < bound, $"pTM {ptm} vs {expected.Ptm}");
            (previousS, previousZ) = (expected.S, expected.Z);
        }
    }

    // One trunk alternating lengths (#1920): the 64 bucket stays compiled beside the 128 one, and a prediction after another length starts from
    // zero recycled states again, so it repeats the first prediction exactly.
    [Fact]
    public void KeepsCompiledLengthsAndResetsTheirStates()
    {
        Env.Init();
        var weights = Weights(new Random(1870));
        int compiles = 0;
        using var trunk = new DeviceFoldingTrunk(graph =>
        {
            compiles++;
            return CompiledModel.Compile(graph, new PlacementOptions
            {
                Devices = [Env.Device("cpu")],
                Compile = new CompileOptions { MaxTokens = 1, ContextLength = 1 },
            });
        }, name => weights.GetValueOrDefault(name), s_config);
        float[] Predict(int n)
        {
            var random = new Random(n);
            var s0 = Values(random, n * Cs, 1f);
            var bins = Enumerable.Range(0, n * n).Select(_ => random.Next(DistogramBins)).ToArray();
            trunk.Begin(s0, [.. Enumerable.Range(0, n).Select(i => i % ResidueConstants.RestypeCount)]);
            trunk.Pass(new int[n * n], recycle: true);
            return trunk.Pass(bins, recycle: false).Atom14;
        }

        var first = Predict(37);
        Predict(100);
        Assert.Equal(first, Predict(37));
        Assert.Equal(2, compiles);
    }

    private static void Compare(string what, float[] expected, float[] actual, double bound)
    {
        Assert.Equal(expected.Length, actual.Length);
        double error = MaxRelative(expected, actual);
        TestContext.Current.TestOutputHelper?.WriteLine($"{what}: {error:E2}");
        Assert.True(error < bound, $"{what}: max error {error:E2} of the largest value");
    }

    // The host arithmetic of one pass (EsmFold's recycling and heads, FoldingTrunkBlock).
    private sealed class HostPass(Dictionary<string, WeightInfo> weights, int n)
    {
        private readonly FoldingLayerNorm _recycleS = FoldingLayerNorm.Read(weights, Head + "trunk.recycle_s_norm");
        private readonly FoldingLayerNorm _recycleZ = FoldingLayerNorm.Read(weights, Head + "trunk.recycle_z_norm");
        private readonly float[] _distogram = WeightValues.ReadFloats(weights[Head + "trunk.recycle_disto.weight"]);
        private readonly float[] _positions = WeightValues.ReadFloats(weights[Head + "trunk.pairwise_positional_embedding.embedding.weight"]);
        private readonly FoldingLinear _toS = FoldingLinear.Read(weights, Head + "trunk.trunk2sm_s");
        private readonly FoldingLinear _toZ = FoldingLinear.Read(weights, Head + "trunk.trunk2sm_z");
        private readonly FoldingLayerNorm _normZ = FoldingLayerNorm.Read(weights, Head + "trunk.structure_module.layer_norm_z");
        private readonly FoldingLinear _pairBias = FoldingLinear.Read(weights, Head + "trunk.structure_module.ipa.linear_b");
        private readonly FoldingLinear _errorHead = FoldingLinear.Read(weights, Head + "ptm_head");

        public Expected Run(float[] s0, float[] previousS, float[] previousZ, int[] bins)
        {
            var s = _recycleS.Apply(previousS, n);
            FoldingMath.Add(s0, s);
            var z = _recycleZ.Apply(previousZ, n * n);
            for (int i = 0; i < n; i++)
            {
                for (int j = 0; j < n; j++)
                {
                    var row = z.AsSpan(((i * n) + j) * Cz, Cz);
                    FoldingMath.Add(_distogram.AsSpan(bins[(i * n) + j] * Cz, Cz), row);
                    FoldingMath.Add(_positions.AsSpan(FoldingTrunkGraph.RelativePosition(i, j, PositionBins) * Cz, Cz), row);
                }
            }

            for (int b = 0; b < Blocks; b++)
            {
                new FoldingTrunkBlock(weights, Prefix + b, s_config).Run(s, z, n);
            }

            var pair = _normZ.Apply(_toZ.Apply(z, n * n), n * n);
            var logits = _errorHead.Apply(z, n * n);
            var centers = FoldingTrunkGraph.AlignedErrorCenters();
            var ptmWeights = FoldingTrunkGraph.PtmWeights(n);
            var error = new float[n * n];
            double ptm = 0;
            for (int i = 0; i < n; i++)
            {
                double sum = 0;
                for (int j = 0; j < n; j++)
                {
                    var row = logits.AsSpan(((i * n) + j) * ErrorBins, ErrorBins);
                    FoldingMath.Softmax(row);
                    for (int b = 0; b < ErrorBins; b++)
                    {
                        error[(i * n) + j] += row[b] * centers[b];
                        sum += row[b] * ptmWeights[b];
                    }
                }

                ptm = Math.Max(ptm, sum / n);
            }

            return new Expected(s, z, _toS.Apply(s, n), pair, _pairBias.Apply(pair, n * n), error, (float)ptm);
        }
    }

    private sealed record Expected(float[] S, float[] Z, float[] Single, float[] Pair, float[] PairBias, float[] AlignedError, float Ptm);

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

    // The weights of transformers' EsmFoldStructureModule (#1951).
    private static void StructureModuleWeights(string m, EsmFoldConfig config, int cs, int cz, int heads, int resnet, Action<string, int> norm,
        Action<string, int, int, bool> linear, Action<string, float[], long[]> add, Random random)
    {
        int d = config.IpaDim, pq = config.QkPoints, pv = config.VPoints;
        norm(m + ".layer_norm_z", cz);
        norm(m + ".layer_norm_s", cs);
        linear(m + ".linear_in", cs, cs, true);
        linear(m + ".ipa.linear_b", heads, cz, true);
        linear(m + ".ipa.linear_q", heads * d, cs, true);
        linear(m + ".ipa.linear_kv", 2 * heads * d, cs, true);
        linear(m + ".ipa.linear_q_points", 3 * heads * pq, cs, true);
        linear(m + ".ipa.linear_kv_points", 3 * heads * (pq + pv), cs, true);
        add(m + ".ipa.head_weights", Values(random, heads, 1f), [heads]);
        linear(m + ".ipa.linear_out", cs, heads * (d + (4 * pv) + cz), true);
        norm(m + ".layer_norm_ipa", cs);
        for (int l = 0; l < config.TransitionLayers; l++)
        {
            linear($"{m}.transition.layers.{l}.linear_1", cs, cs, true);
            linear($"{m}.transition.layers.{l}.linear_2", cs, cs, true);
            linear($"{m}.transition.layers.{l}.linear_3", cs, cs, true);
        }

        norm(m + ".transition.layer_norm", cs);
        linear(m + ".bb_update.linear", 6, cs, true);
        linear(m + ".angle_resnet.linear_in", resnet, cs, true);
        linear(m + ".angle_resnet.linear_initial", resnet, cs, true);
        for (int l = 0; l < config.ResnetBlocks; l++)
        {
            linear($"{m}.angle_resnet.layers.{l}.linear_1", resnet, resnet, true);
            linear($"{m}.angle_resnet.layers.{l}.linear_2", resnet, resnet, true);
        }

        linear(m + ".angle_resnet.linear_out", 2 * FoldingStructureGraph.Angles, resnet, true);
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

    // The weights of transformers' EsmFoldTriangularSelfAttentionBlock (biases where transformers has them) and of the heads around the trunk. With
    // shared, every block gets block 0's values (for compiling a trunk of real sizes without gigabytes of random numbers, #1952).
    internal static Dictionary<string, WeightInfo> Weights(Random random, int blocks = Blocks, int cs = Cs, int cz = Cz, int inner = Inner, EsmFoldConfig? config = null,
        int structureS = StructureS, int structureZ = StructureZ, int ipaHeads = IpaHeads, int resnetWidth = ResnetWidth, bool shared = false)
    {
        config ??= s_config;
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

        Norm(Head + "trunk.recycle_s_norm", cs);
        Norm(Head + "trunk.recycle_z_norm", cz);
        Add(Head + "trunk.recycle_disto.weight", Values(random, DistogramBins * cz, 1f), DistogramBins, cz);
        Add(Head + "trunk.pairwise_positional_embedding.embedding.weight", Values(random, ((2 * config.PositionBins) + 2) * cz, 1f), (2 * config.PositionBins) + 2, cz);
        Linear(Head + "trunk.trunk2sm_s", structureS, cs);
        Linear(Head + "trunk.trunk2sm_z", structureZ, cz);
        StructureModuleWeights(Head + "trunk.structure_module", config, structureS, structureZ, ipaHeads, resnetWidth, Norm, Linear, Add, random);
        Linear(Head + "ptm_head", ErrorBins, cz);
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
            foreach (var w in weights.Values.Where(w => w.Name.StartsWith(first, StringComparison.Ordinal)).ToList())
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
