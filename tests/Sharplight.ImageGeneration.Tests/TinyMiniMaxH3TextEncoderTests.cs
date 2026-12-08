using System.Text.Json;
using Sharplight.Import.Diffusers;
using Sharplight.Models;
using Sharplight.Vision;
using Sharplight.VideoGeneration;

namespace Sharplight.ImageGeneration.Tests;

/// <summary>
/// MiniMax H3's text encoder in its released form — a Qwen3-VL language model cut after the conditioning layer, without final norm and LM
/// head, in transformers' names, as safetensors and as a GGUF without metadata whose matrices are Q2_K / Q4_K / Q5_K / Q6_K — on the tiny
/// random model of tools/make-tiny-minimax-h3-text-encoder.py: found beside the transformer, read from its shapes, tokenized with the embedded
/// Qwen3-VL vocabulary, and its hidden states against transformers' <c>hidden_states[cut]</c> of the uncut model.
/// </summary>
public sealed class TinyMiniMaxH3TextEncoderTests
{
    private static string Root => Env.TinyMiniMaxH3TextEncoder;

    private static string Transformer => Path.Combine(Root, "diffusion_models", "minimax_h3_tiny_t2va.safetensors");

    private static string Encoder(string file) => Path.Combine(Root, "text_encoders", file);

    private static string Reference => Path.Combine(Root, "reference");

    private static bool Present => File.Exists(Path.Combine(Reference, "index.json")) && File.Exists(Transformer);

    private static JsonElement Index()
    {
        using var document = JsonDocument.Parse(File.ReadAllBytes(Path.Combine(Reference, "index.json")));
        return document.RootElement.Clone();
    }

    private static int[] Tokens(JsonElement testCase) => [.. testCase.GetProperty("tokens").EnumerateArray().Select(t => t.GetInt32())];

    public static TheoryData<string, double> Files() => new()
    {
        // Matrices in f32 (the dequantized K-quant values), the rest bf16: the reference's weights exactly.
        { "qwen3vl_tiny_minimax_h3.safetensors", 1e-4 },
        // The same weights as K-quant blocks; the CPU's quantized matrix products round their activations.
        { "qwen3vl_tiny_minimax_h3-Q2_K_M.gguf", 3e-2 },
    };

    [Fact]
    public void TheEncoderOpensAsACutDecoder()
    {
        Assert.SkipUnless(Present, "tiny-random-minimax-h3-te missing");
        var importer = new DiffusersImporter();
        string gguf = Encoder("qwen3vl_tiny_minimax_h3-Q2_K_M.gguf");
        Assert.True(importer.CanOpen(gguf));
        var source = importer.Open(gguf);
        try
        {
            var index = Index();
            Assert.Equal("decoder", source.Architecture);
            Assert.Equal(index.GetProperty("cut").GetInt32(), source.Get("decoder.layer_count", 0));
            Assert.Equal(index.GetProperty("hidden").GetInt32(), source.Get("decoder.hidden_size", 0));
            // Not in the shapes: Qwen3-VL's rotary base and its M-RoPE sections scaled to the head width (64: 12 / 10 / 10).
            Assert.Equal(5e6f, source.Get("decoder.rope.base", 0f));
            Assert.Equal([12, 10, 10, 0], source.Get<int[]>("decoder.rope.sections", []));
            Assert.Contains("layers.1.mlp.down.weight", source.Weights.Keys);
            Assert.DoesNotContain("output_norm.weight", source.Weights.Keys);
            Assert.DoesNotContain(source.Weights.Keys, name => name.StartsWith("vision.", StringComparison.Ordinal));
            Assert.True(source.Has("tokenizer.model"));
        }
        finally
        {
            foreach (var resource in source.OwnedResources)
            {
                resource.Dispose();
            }
        }
    }

    [Fact]
    public void TheEncoderIsFoundBesideTheTransformer()
    {
        Assert.SkipUnless(Present, "tiny-random-minimax-h3-te missing");
        var companions = TestHost.Loader.Importers.FindCompanions(Transformer);
        // GGUF files come first.
        Assert.Equal(Encoder("qwen3vl_tiny_minimax_h3-Q2_K_M.gguf"), companions[AuxiliaryRoles.TextEncoder]);
        var described = new DiffusersImporter().DescribeCompanions(Transformer);
        Assert.Contains(described, file => file.Role == AuxiliaryRoles.TextEncoder);
    }

    [Fact]
    public void PromptTokensMatchTransformers()
    {
        Assert.SkipUnless(Present, "tiny-random-minimax-h3-te missing");
        using var model = Env.Load(Transformer, Env.Cpu(), new Dictionary<string, string> { [AuxiliaryRoles.TextEncoder] = Encoder("qwen3vl_tiny_minimax_h3.safetensors") });
        var tokenizer = model.CreateTokenizer(ModelComponentRoles.Tokenizer);
        foreach (var testCase in Index().GetProperty("cases").EnumerateArray())
        {
            // The prompt verbatim: no template, no special tokens.
            Assert.Equal(Tokens(testCase), tokenizer.Encode(testCase.GetProperty("prompt").GetString()!, addSpecial: false, parseSpecial: false));
        }
    }

    [Theory]
    [MemberData(nameof(Files))]
    public void HiddenStatesMatchTransformers(string file, double tolerance)
    {
        Assert.SkipUnless(Present, "tiny-random-minimax-h3-te missing");
        using var model = Env.Load(Transformer, Env.Cpu(), new Dictionary<string, string> { [AuxiliaryRoles.TextEncoder] = Encoder(file) });
        int i = 0;
        foreach (var testCase in Index().GetProperty("cases").EnumerateArray())
        {
            int[] tokens = Tokens(testCase);
            var dims = new Dictionary<string, long> { [VideoDiffusionGraphs.ContextLengthDimension] = tokens.Length };
            var hidden = GraphRunner.Run(model, ModelComponentRoles.TextEncoder, VideoDiffusionGraphs.TextEncode, VideoDiffusionGraphs.Hidden, 0, dims,
                (VideoDiffusionGraphs.Tokens, tokens));
            var (maxAbs, rms) = Env.Compare(hidden, Env.ReadFloats(Path.Combine(Reference, $"hidden_{i}.f32")));
            TestContext.Current.SendDiagnosticMessage($"{file} prompt {i}: relative RMS {rms:E2}, max {maxAbs}");
            Assert.True(rms < tolerance, $"{file} prompt {i}: max {maxAbs}, relative RMS {rms}");
            i++;
        }
    }
}
