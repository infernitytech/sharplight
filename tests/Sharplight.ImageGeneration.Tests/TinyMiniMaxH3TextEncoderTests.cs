using System.Text.Json;
using Sharplight.Architectures;
using Sharplight.Import.Diffusers;
using Sharplight.Models;
using Sharplight.Tasks;
using Sharplight.Tensors;
using Sharplight.Vision;
using Sharplight.VideoGeneration;

namespace Sharplight.ImageGeneration.Tests;

/// <summary>
/// MiniMax H3's text encoder in its released form — a Qwen3-VL language model cut after the conditioning layer, without final norm and LM
/// head, in transformers' names, as safetensors and as a GGUF without metadata whose matrices are Q2_K / Q4_K / Q5_K / Q6_K — on the tiny
/// random model of tools/make-tiny-minimax-h3-text-encoder.py: found beside the transformer, read from its shapes, tokenized with the embedded
/// Qwen3-VL vocabulary, and its hidden states against transformers' <c>hidden_states[cut]</c> of the uncut model — for prompts alone and for
/// presentations with keyframes / reference pictures (#2357: the file's Qwen3-VL vision tower, M-RoPE image rows, DeepStack), tokenized as
/// diffusers' MiniMax H3 pipeline does.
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
            Assert.True(source.Has("tokenizer.model"));
            // The vision tower: sizes from the shapes (the GGUF's patch embedding folded to 4-D), the head count and DeepStack layers
            // Qwen3-VL's for a 27-block tower, Qwen3-VL's image processor.
            var vision = VisionParameters.FromMetadata(source.Metadata, "decoder.vision.")!;
            Assert.Equal(27, vision.LayerCount);
            Assert.Equal(16, vision.HeadCount);
            Assert.Equal([8, 16, 24], vision.DeepstackLayers);
            Assert.Equal((16, 2, 2), (vision.PatchSize, vision.TemporalPatchSize, vision.SpatialMergeSize));
            Assert.Equal(index.GetProperty("hidden").GetInt32(), vision.OutHiddenSize);
            Assert.Equal((65_536L, 16_777_216L), (vision.MinPixels, vision.MaxPixels));
            Assert.Equal(new Shape(128, 3 * 2 * 16 * 16), source.Weights["vision.patch_embed.weight"].Shape);
            Assert.Contains("vision.deepstack.24.down.weight", source.Weights.Keys);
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
        var tokenizer = model.CreateTokenizer(ModelComponentRoles.Tokenizer);
        int i = 0;
        foreach (var testCase in Index().GetProperty("cases").EnumerateArray())
        {
            // The encoder has image rows (its tower is in the file): a prompt alone takes its rows' own positions and no embeddings.
            var rows = MiniMaxH3Presentation.Build(model.Definition, tokenizer, testCase.GetProperty("prompt").GetString()!, [], null);
            Assert.Equal(Tokens(testCase), rows.Tokens);
            Assert.All(rows.Tags, tag => Assert.Equal(MiniMaxH3Layout.TextTag, tag));
            var hidden = Encode(model, rows);
            var (maxAbs, rms) = Env.Compare(hidden, Env.ReadFloats(Path.Combine(Reference, $"hidden_{i}.f32")));
            TestContext.Current.SendDiagnosticMessage($"{file} prompt {i}: relative RMS {rms:E2}, max {maxAbs}");
            Assert.True(rms < tolerance, $"{file} prompt {i}: max {maxAbs}, relative RMS {rms}");
            i++;
        }
    }

    [Theory]
    [MemberData(nameof(Files))]
    public void PicturePresentationsMatchTransformers(string file, double tolerance)
    {
        Assert.SkipUnless(Present, "tiny-random-minimax-h3-te missing");
        using var model = Env.Load(Transformer, Env.Cpu(), new Dictionary<string, string> { [AuxiliaryRoles.TextEncoder] = Encoder(file) });
        var description = model.Definition.Description!.Component(ModelComponentRoles.TextEncoder);
        Assert.Contains(WellKnown.VisionEncodeGraph, description.Graphs);
        var tokenizer = model.CreateTokenizer(ModelComponentRoles.Tokenizer);
        using var encoder = MiniMaxH3Presentation.CreateEncoder(model.Definition, model.CompileComponent(ModelComponentRoles.TextEncoder, WellKnown.VisionEncodeGraph,
            cancellationToken: TestContext.Current.CancellationToken));
        var pictures = Index().GetProperty("pictures");
        var sizes = pictures.GetProperty("sizes").EnumerateArray().Select(s => (Width: s[0].GetInt32(), Height: s[1].GetInt32())).ToArray();
        int c = 0;
        foreach (var testCase in pictures.GetProperty("cases").EnumerateArray())
        {
            var references = testCase.GetProperty("references").EnumerateArray().Select(item => item.GetString()! switch
            {
                "audio" => MiniMaxH3PresentedReference.OfAudio(),
                var image => Picture(int.Parse(image["image:".Length..], System.Globalization.CultureInfo.InvariantCulture), sizes),
            }).ToList();
            var rows = MiniMaxH3Presentation.Build(model.Definition, tokenizer, testCase.GetProperty("prompt").GetString()!, references, encoder);

            // The presentation of diffusers' pipeline: its tokens (the image pads' rows carry the tower's rows instead), its modality tags and
            // transformers' get_rope_index positions with mm_token_type_ids.
            int[] tokens = Tokens(testCase);
            int[] types = [.. testCase.GetProperty("mm_token_type_ids").EnumerateArray().Select(t => t.GetInt32())];
            Assert.Equal(tokens.Length, rows.Rows);
            Assert.Equal(testCase.GetProperty("tags").EnumerateArray().Select(t => t.GetInt32()), rows.Tags);
            var positions = testCase.GetProperty("positions").EnumerateArray().ToArray();
            for (int row = 0; row < rows.Rows; row++)
            {
                Assert.Equal(types[row] == 1 ? 1f : 0f, rows.Mask![row]);
                if (types[row] == 0)
                {
                    Assert.Equal(tokens[row], rows.Tokens[row]);
                }

                for (int axis = 0; axis < 3; axis++)
                {
                    Assert.Equal(positions[row][axis].GetInt32(), rows.Positions![row * rows.PositionAxes + axis]);
                }
            }

            var hidden = Encode(model, rows);
            var (maxAbs, rms) = Env.Compare(hidden, Env.ReadFloats(Path.Combine(Reference, $"picture_hidden_{c}.f32")));
            TestContext.Current.SendDiagnosticMessage($"{file} picture case {c}: {rows.Rows} rows, relative RMS {rms:E2}, max {maxAbs}");
            Assert.True(rms < tolerance, $"{file} picture case {c}: max {maxAbs}, relative RMS {rms}");
            c++;
        }
    }

    private static MiniMaxH3PresentedReference Picture(int index, (int Width, int Height)[] sizes)
    {
        var (width, height) = sizes[index];
        return MiniMaxH3PresentedReference.OfPicture(new RgbImage(width, height, File.ReadAllBytes(Path.Combine(Reference, $"picture_{index}.rgb"))));
    }

    /// <summary>Runs the text-encoder graph over a presentation's rows (its graph is built for their count).</summary>
    private static float[] Encode(TaskModel model, MiniMaxH3PresentationRows rows)
    {
        var dims = new Dictionary<string, long> { [VideoDiffusionGraphs.ContextLengthDimension] = rows.Rows };
        return GraphRunner.Run(model, ModelComponentRoles.TextEncoder, VideoDiffusionGraphs.TextEncode, VideoDiffusionGraphs.Hidden, 0, dims,
            (VideoDiffusionGraphs.Tokens, rows.Tokens), ("positions", rows.Positions!), ("embeddings", rows.Embeddings!), ("embedding_mask", rows.Mask!));
    }
}
