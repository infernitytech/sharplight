using System.Runtime.InteropServices;
using Sharplight.Architectures;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Sharplight.Tensors;
using Sharplight.Vision;

namespace Sharplight.Families.Tests;

/// <summary>
/// Inkling 2's own DSpark drafter (#918) from the target's checkpoint: vLLM's <c>mtp.safetensors</c> form and the same tensors bundled at the top
/// level of the shards (turboderp's EXL3 <c>sc_*</c> layout), both opened as <c>&lt;target&gt;/mtp.safetensors</c>, on the tiny looped Inkling 2
/// target (<c>tools/mk_tiny_inkling2_dspark.py</c>, which also writes llama.cpp's <c>--dspark</c> GGUF of the drafter: the reference conversion; artifact
/// <c>models/tiny-inkling2-dspark-issue-918.tar.gz</c>, into <c>~/models</c>).
/// </summary>
public partial class SpeculativeDecodingTests
{
    private static readonly string Inkling2DsparkTarget = Path.Combine(Path.GetDirectoryName(ModelPath)!, "tiny-random-inkling2-dspark");

    private static readonly string Inkling2DsparkGguf = Path.Combine(Path.GetDirectoryName(Path.GetDirectoryName(ModelPath))!, "gguf", "tiny-random-inkling2-dspark-f32.gguf");

    private static string Inkling2DsparkDrafter(string form) => form switch
    {
        "mtp" => Path.Combine(Inkling2DsparkTarget, "mtp.safetensors"),
        "bundled" => Path.Combine(Inkling2DsparkTarget + "-bundled", "mtp.safetensors"),
        _ => Inkling2DsparkGguf,
    };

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

    /// <summary>
    /// With the drafter (each form) greedy output equals decoding without it, several sequences in flight, and the HF drafters propose exactly
    /// what llama.cpp's conversion of the same drafter proposes.
    /// </summary>
    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Inkling2Dspark_GreedyOutput_Matches_NonSpeculativeDecoding(bool vulkan)
    {
        Assert.SkipUnless(Directory.Exists(Inkling2DsparkTarget) && Directory.Exists(Inkling2DsparkTarget + "-bundled") && File.Exists(Inkling2DsparkGguf),
            $"{Inkling2DsparkTarget} (tools/mk_tiny_inkling2_dspark.py) not present");
        using var device = OpenDevice(vulkan);
        var rng = new Random(918);
        int[][] prompts = [.. Enumerable.Range(0, 4).Select(i =>
        {
            int[] motif = [.. Enumerable.Range(0, 3 + i).Select(_ => rng.Next(10, 1000))];
            return Enumerable.Repeat(motif, 4).SelectMany(m => m).ToArray();
        })];
        var ct = TestContext.Current.CancellationToken;
        int[][]? expected = null;
        Dictionary<string, List<(int[] Context, int[] Drafts)>> proposals = [];
        foreach (var form in new[] { "gguf", "mtp", "bundled" })
        {
            using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
            {
                ModelPath = Inkling2DsparkTarget,
                Devices = [new DeviceSlot { Device = device }], ContextLength = 512, MaxBatchTokens = 64, DeviceSampling = vulkan,
                Auxiliary = { [AuxiliaryRoles.Draft] = Inkling2DsparkDrafter(form) },
            }, cancellationToken: TestContext.Current.CancellationToken));
            Assert.True(model.HasDraftHead);
            Assert.Equal(DflashDraftHead.TapsOutput, model.Definition.Properties[WellKnown.DraftHiddenSource]);
            Assert.Equal(4, model.Definition.Property<int>(WellKnown.DraftBlockSize));
            expected ??= await Generate(model, model.CreateBatchDecoder(Slots), null, prompts, SamplingOptions.Greedy, ct);
            var decoder = model.CreateBatchDecoder(Slots, maxLogitsRows: Slots * (Drafts + 1), draftTokens: Drafts);
            var recorder = new RecordingSpeculator(model.CreateMtpSpeculator(Slots, Drafts));
            var (actual, metrics, _) = await GenerateWithMetrics(model, decoder, recorder, prompts, SamplingOptions.Greedy, ct);
            Assert.Equal(expected, actual);
            Assert.True(metrics.DraftTokens > 0, "no drafts were verified");
            TestContext.Current.SendDiagnosticMessage($"{form}: {metrics.AcceptedDraftTokens} of {metrics.DraftTokens} drafts accepted, {recorder.Proposals.Count} proposals");
            proposals[form] = recorder.Proposals;
        }

        foreach (var form in new[] { "mtp", "bundled" })
        {
            int compared = 0;
            foreach (var (context, drafts) in proposals["gguf"])
            {
                var match = proposals[form].FirstOrDefault(p => p.Context.SequenceEqual(context));
                Assert.NotNull(match.Drafts);
                Assert.Equal(drafts, match.Drafts);
                compared++;
            }

            Assert.True(compared >= prompts.Length * 4, $"{form}: only {compared} proposals compared");
        }
    }

    private static float[] Floats(WeightInfo w)
    {
        Assert.Equal(DataType.F32, w.Type);
        return MemoryMarshal.Cast<byte, float>(w.ReadArray()).ToArray();
    }
}
