using System.Runtime.InteropServices;
using Sharplight.Architectures;
using Sharplight.Graph;
using Sharplight.Llm;
using Sharplight.Llm.Serving;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Tensors;

namespace Sharplight.Families.Tests;

/// <summary>
/// Draft heads without the engine: the weights the compiled head shares with the decoder, the footprint of speculative decoding on the tiny random Qwen3.5 with an MTP layer, and Inkling 2's DSpark
/// drafter (#918) imported from the target's checkpoint against llama.cpp's conversion. Speculative decoding itself (the speculators and the
/// verification steps of the continuous-batching engine) is Sharplight Server's and tested there (#1947).
/// </summary>
public class DraftHeadImportTests
{
    private static readonly string ModelPath = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models", "hf", "tiny-random-qwen3.5-mtp");
    private const int Slots = 3;
    private const int Drafts = 3;

    private static readonly string Inkling2DsparkTarget = Path.Combine(Path.GetDirectoryName(ModelPath)!, "tiny-random-inkling2-dspark");

    private static readonly string Inkling2DsparkGguf = Path.Combine(Path.GetDirectoryName(Path.GetDirectoryName(ModelPath))!, "gguf", "tiny-random-inkling2-dspark-f32.gguf");

    private static string Inkling2DsparkDrafter(string form) => form switch
    {
        "mtp" => Path.Combine(Inkling2DsparkTarget, "mtp.safetensors"),
        "bundled" => Path.Combine(Inkling2DsparkTarget + "-bundled", "mtp.safetensors"),
        _ => Inkling2DsparkGguf,
    };

    /// <summary>
    /// The draft head shares the embedding / LM head buffers of the decoder (<see cref="LlmModel.SharedWeights"/>): compiling it
    /// (from its plan, <see cref="LlmModel.PlanDraftHead"/>) adds exactly its own weights to the device, and disposing it gives them back.
    /// </summary>
    [Fact]
    public void DraftHead_Reuses_DecoderWeights()
    {
        Assert.SkipUnless(Directory.Exists(ModelPath), $"{ModelPath} not present");
        using var device = TestDevices.OpenDevice(gpu: true);
        Assert.True(device.SharesWeights);
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = ModelPath,
            Devices = [new DeviceSlot { Device = device }], ContextLength = 512, MaxBatchTokens = 64, DeviceSampling = false,
        }, cancellationToken: TestContext.Current.CancellationToken));
        static HashSet<IWeightSource> Sources(ComputeGraph g)
            => g.Nodes.SelectMany(n => n.Inputs).Where(v => v.Weight is not null).Select(v => v.Weight!.Source).ToHashSet<IWeightSource>(ReferenceEqualityComparer.Instance);
        var decodeSources = Sources(model.Definition.Graph(WellKnown.DecodeGraph));
        var draftWeights = model.Definition.Graph(WellKnown.DraftGraph).Nodes.SelectMany(n => n.Inputs).Where(v => v.Weight is not null)
            .Select(v => v.Weight!).DistinctBy(w => w.Source, ReferenceEqualityComparer.Instance).ToList();
        long draftOnly = draftWeights.Where(w => !decodeSources.Contains(w.Source)).Sum(w => w.ByteSize);
        long reused = draftWeights.Where(w => decodeSources.Contains(w.Source)).Sum(w => w.ByteSize);
        Assert.True(reused > draftOnly, $"the head should mostly reuse the decoder's weights ({reused} reused, {draftOnly} own)");

        using var decoder = MultiSequenceCompilation.Compile(model.PlanBatchDecoder(Slots, maxLogitsRows: Slots * (Drafts + 1), draftTokens: Drafts)!);
        long resident = model.SharedWeights.ResidentBytes;
        using (var head = MultiSequenceCompilation.Compile(model.PlanDraftHead(Slots, Drafts).Decoder))
        {
            Assert.Equal(resident + draftOnly, model.SharedWeights.ResidentBytes);
        }

        Assert.Equal(resident, model.SharedWeights.ResidentBytes);
    }

    /// <summary>
    /// <see cref="M:Sharplight.Llm.LlmModel.EstimateFootprint(System.Int32,System.Nullable{System.Int32},System.Nullable{System.Int64},System.Int32,System.Boolean,System.Nullable{System.Int32},System.Nullable{System.Int32},System.Boolean,System.Nullable{System.Int32})"/> with speculation counts exactly the record states of the rollback form and the
    /// draft head's own weights (not the ones it shares with the decoder).
    /// </summary>
    [Fact]
    public void Footprint_Counts_RollbackRecords_And_DraftHead()
    {
        Assert.SkipUnless(Directory.Exists(ModelPath), $"{ModelPath} not present");
        using var device = TestDevices.OpenDevice(gpu: false);
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = ModelPath, Devices = [new DeviceSlot { Device = device }], ContextLength = 512, MaxBatchTokens = 64 }, cancellationToken: TestContext.Current.CancellationToken));
        var plain = model.EstimateFootprint(Slots, 512, maxLogitsRows: Slots * (Drafts + 1));
        var spec = model.EstimateFootprint(Slots, 512, draftTokens: Drafts);
        var withHead = model.EstimateFootprint(Slots, 512, draftTokens: Drafts, draftHead: true);

        var ms = MultiSequence.Transform(model.Definition.Graph(WellKnown.DecodeGraph), Slots, 0, 0, Drafts + 1);
        long records = ms.Graph.Nodes.SelectMany(n => n.Inputs).Select(v => v.State).OfType<StateDefinition>().Distinct()
            .Where(s => s.Name.EndsWith(RecurrentRollback.RecordStateSuffix, StringComparison.Ordinal)).Sum(s => s.Type.ByteSize(s.Shape.Elements()));
        Assert.True(records > 0);
        Assert.Equal(plain.StateBytes + records, spec.StateBytes);
        Assert.Equal(plain.WeightBytes, spec.WeightBytes);

        var decodeSources = model.Definition.Graph(WellKnown.DecodeGraph).Nodes.SelectMany(n => n.Inputs).Where(v => v.Weight is not null)
            .Select(v => v.Weight!.Source).ToHashSet<IWeightSource>(ReferenceEqualityComparer.Instance);
        long headOwn = model.Definition.Graph(WellKnown.DraftGraph).Nodes.SelectMany(n => n.Inputs).Select(v => v.Weight).OfType<WeightInfo>()
            .DistinctBy(w => w.Source, ReferenceEqualityComparer.Instance).Where(w => !decodeSources.Contains(w.Source)).Sum(w => w.ByteSize);
        Assert.Equal(spec.WeightBytes + headOwn, withHead.WeightBytes);
        Assert.True(withHead.StateBytes > spec.StateBytes, "the head's KV cache is counted");
    }

    /// <summary>
    /// The HF importer gives the canonical drafter of llama.cpp's conversion: the same <c>dflash.*</c> hyper-parameters and weights (softmax tap
    /// mixes, tiled mask embedding, unpadded Markov rows, the rnn_hidden head folded into the target's unembed as <c>markov.w2</c>).
    /// </summary>
    [Theory]
    [InlineData("mtp")]
    [InlineData("bundled")]
    public void Inkling2Dspark_HfDrafter_Matches_LlamaCppConversion(string form)
    {
        string drafterPath = Inkling2DsparkDrafter(form);
        Assert.SkipUnless(Directory.Exists(Path.GetDirectoryName(drafterPath)) && File.Exists(Inkling2DsparkGguf), $"{drafterPath} or {Inkling2DsparkGguf} not present");
        var hf = TestHost.Loader.Open(drafterPath).Primary;
        var gguf = TestHost.Loader.Open(Inkling2DsparkGguf).Primary;
        try
        {
            Assert.Equal(DflashDraftHead.Architecture, hf.Architecture);
            foreach (var key in new[] { "hidden_size", "layer_count", "head_count", "kv_head_count", "head_dim", "ffn_hidden_size", "block_size", "mask_token_id", "sliding_window", "rope.dims" })
            {
                Assert.Equal(gguf.Arch<int>(key), hf.Arch<int>(key));
            }

            foreach (var key in new[] { "norm_eps", "rope.base", "final_logit_softcap" })
            {
                Assert.Equal(gguf.Arch<float>(key), hf.Arch<float>(key));
            }

            Assert.Equal(gguf.Arch<int[]>("target_layers"), hf.Arch<int[]>("target_layers"));
            Assert.Equal(gguf.Arch<int[]>("sliding_layers"), hf.Arch<int[]>("sliding_layers"));
            Assert.Equal(gguf.Arch("sample_from_anchor", true), hf.Arch("sample_from_anchor", true));
            Assert.Equal(gguf.Arch("causal", true), hf.Arch("causal", true));

            Assert.Equal(gguf.Weights.Keys.Order(StringComparer.Ordinal), hf.Weights.Keys.Order(StringComparer.Ordinal));
            foreach (var (name, expected) in gguf.Weights)
            {
                var actual = hf.Weights[name];
                Assert.Equal(expected.Shape, actual.Shape);
                float[] e = Floats(expected), a = Floats(actual);
                // llama.cpp folds markov.w2 in f64; the rest are copies.
                double tolerance = name.StartsWith("markov.w2", StringComparison.Ordinal) ? 1e-5 : name.EndsWith(".mix", StringComparison.Ordinal) || name == "markov.context_mix" ? 1e-7 : 0;
                for (int i = 0; i < e.Length; i++)
                {
                    Assert.True(Math.Abs(e[i] - a[i]) <= tolerance * Math.Max(1, Math.Abs(e[i])), $"{name}[{i}]: {a[i]} vs llama.cpp {e[i]}");
                }
            }
        }
        finally
        {
            hf.DisposeResources();
            gguf.DisposeResources();
        }
    }

    private static float[] Floats(WeightInfo w)
    {
        Assert.Equal(DataType.F32, w.Type);
        return MemoryMarshal.Cast<byte, float>(w.ReadArray()).ToArray();
    }
}
