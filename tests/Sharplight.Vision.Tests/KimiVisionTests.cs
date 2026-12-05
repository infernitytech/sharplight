using Sharplight.Imaging;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Tasks;
using Sharplight.Templating;

namespace Sharplight.Vision.Tests;

/// <summary>
/// The tiny Kimi towers (issue #131; tests/Sharplight.Families.Tests/tools/mk_tiny_kimi_vl.py) from PNG files through MoonViT's navit preprocessing
/// (truncating down-scale within the patch limit, PIL bicubic, black padding to whole 28-pixel units). K2.5 (<c>kimik25</c>): against transformers'
/// native kimi_k25 on the processor's pixels (kimi_vision_reference.py: <c>hf-kimi-{size}[-limit64].bin</c>; the limit of 64 patches, 16 merged tokens,
/// makes the 300×200 image scale down to 139×93) and against libmtmd (mtmd_image_embeddings.c, llama.cpp HEAD ed2153e: <c>reference-kimi-{size}.bin</c>).
/// K3.1 (<c>kimik31</c>, no public modeling code) against libmtmd only. The text model is the tiny K2.5 GGUF (vocabulary and width). The rows with a
/// checkpoint name load the same towers from safetensors through the Hugging Face importer (#168; mk_tiny_kimi_vl.py --native writes the native-name
/// K2.5 copy and the K3.1 tower paired with the K2.5 text model).
/// </summary>
public class KimiVisionTests
{
    private static readonly string Models = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models");
    private static readonly string K25 = Path.Combine(Models, "hf/tiny-random-kimi-k25-vl");

    [Theory]
    [InlineData("112x112", 0, false)]
    [InlineData("140x84", 0, false)]
    [InlineData("130x75", 0, false)]
    [InlineData("300x200", 0, false)]
    [InlineData("300x200", 16, false)]
    [InlineData("130x75", 0, true)]
    [InlineData("300x200", 16, true)]
    [InlineData("140x84", 0, false, "tiny-random-kimi-k25-vl")]
    [InlineData("300x200", 0, false, "tiny-random-kimi-k25-vl")]
    [InlineData("300x200", 16, false, "tiny-random-kimi-k25-vl")]
    [InlineData("130x75", 0, true, "tiny-random-kimi-k25-vl")]
    [InlineData("130x75", 0, false, "tiny-random-kimi-k25-vl-native")]
    [InlineData("300x200", 16, false, "tiny-random-kimi-k25-vl-native")]
    public void Kimi_k25_tower_from_png_matches_transformers(string size, int maxTokens, bool gpu, string? safetensors = null)
    {
        string reference = Path.Combine(K25, $"hf-kimi-{size}{(maxTokens > 0 ? $"-limit{maxTokens * 4}" : "")}.bin");
        using var model = safetensors is null ? Load("kimik25", maxTokens, gpu, reference) : LoadSafetensors(safetensors, maxTokens, gpu, reference);
        // A resized image differs by Pillow's rounding of a few pixels (8e-5 relative rms here).
        Check(model, size, reference, gpu ? 3e-3 : maxTokens > 0 ? 3e-4 : 2e-5, "transformers", gpu);
        string llamaCpp = Path.Combine(K25, $"reference-kimi-{size}.bin");
        if (maxTokens == 0 && File.Exists(llamaCpp))
        {
            // libmtmd is 2-3e-4 relative rms from transformers itself, also on the unresized 8×8 grid (112×112).
            Check(model, size, llamaCpp, 1e-3, "llama.cpp", gpu);
        }
    }

    [Theory]
    [InlineData("112x112", false)]
    [InlineData("140x84", false)]
    [InlineData("130x75", false)]
    [InlineData("130x75", true)]
    [InlineData("112x112", false, "tiny-random-kimi-k31-vl-k25text")]
    [InlineData("140x84", false, "tiny-random-kimi-k31-vl-k25text")]
    [InlineData("130x75", false, "tiny-random-kimi-k31-vl-k25text")]
    [InlineData("130x75", true, "tiny-random-kimi-k31-vl-k25text")]
    public void Kimi_k31_tower_from_png_matches_llama_cpp(string size, bool gpu, string? safetensors = null)
    {
        string reference = Path.Combine(Models, "hf/tiny-random-kimi-k31-vl", $"reference-kimi-{size}.bin");
        using var model = safetensors is null ? Load("kimik31", 0, gpu, reference) : LoadSafetensors(safetensors, 0, gpu, reference);
        // libmtmd's own error, 2-3e-4 relative rms from transformers on the K2.5 tower, is 4e-4 here.
        Check(model, size, reference, gpu ? 3e-3 : 1e-3, "llama.cpp", gpu);
    }

    /// <summary>
    /// ggml-org/Kimi-VL-A3B-Thinking-2506-GGUF (Q4_K_M text, f16 mmproj) in <c>~/models/gguf/Kimi-VL-A3B-Thinking-2506</c>: the tower on llama.cpp's
    /// test image resized to 896×896 (the 64×64 position grid itself, 1024 tokens) and 640×480 (resampled, padded to 644×504, 414 tokens) against
    /// Kimi-VL's remote MoonViT code in float32 on the mmproj's own weights (kimi_vl_gguf_vision_reference.py: <c>hf-moon-{size}-f16.bin</c>).
    /// </summary>
    [Theory]
    [InlineData("896x896", false)]
    [InlineData("640x480", false)]
    [InlineData("640x480", true)]
    public void Kimi_vl_a3b_tower_matches_its_remote_code(string size, bool gpu)
    {
        string dir = Path.Combine(Models, "gguf/Kimi-VL-A3B-Thinking-2506");
        string gguf = Path.Combine(dir, "Kimi-VL-A3B-Thinking-2506-Q4_K_M.gguf");
        string mmproj = Path.Combine(dir, "mmproj-Kimi-VL-A3B-Thinking-2506-f16.gguf");
        string reference = Path.Combine(dir, $"hf-moon-{size}-f16.bin");
        Assert.SkipUnless(File.Exists(gguf) && File.Exists(mmproj) && File.Exists(reference), "Kimi-VL-A3B-Thinking-2506 GGUF, mmproj or reference not available");
        var slot = gpu ? Env.Vulkan() : Env.Cpu();
        Assert.SkipWhen(slot is null, "no Vulkan device");
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = gguf,
            Devices = [slot!], ContextLength = 2048, Auxiliary = { [AuxiliaryRoles.Mmproj] = mmproj },
        }, cancellationToken: TestContext.Current.CancellationToken));
        // The GPU's reduced-precision accumulation over the 27 layers.
        CheckPng(model, Path.Combine(dir, $"moon-{size}.png"), reference, gpu ? 5e-3 : 1e-4, "transformers", gpu);
    }

    /// <summary>
    /// The whole Kimi-VL-A3B-Thinking-2506 (Q4_K_M + f16 mmproj) on the 896×896 test image through the GGUF's chat template (image part →
    /// <c>&lt;|media_start|&gt;image&lt;|media_content|&gt;&lt;|media_pad|&gt;&lt;|media_end|&gt;</c>): the greedy answer reads the newspaper's headline.
    /// llama-mtmd-cli (HEAD ed2153e) on the same files describes "a collage of newspaper clippings with letters"; with the mmproj's q / k rows
    /// permuted into its split-rope order it reads the headline too (docs/model-support.md section 7).
    /// </summary>
    [Fact]
    public void Kimi_vl_a3b_reads_the_test_image()
    {
        string dir = Path.Combine(Models, "gguf/Kimi-VL-A3B-Thinking-2506");
        string gguf = Path.Combine(dir, "Kimi-VL-A3B-Thinking-2506-Q4_K_M.gguf");
        string mmproj = Path.Combine(dir, "mmproj-Kimi-VL-A3B-Thinking-2506-f16.gguf");
        string png = Path.Combine(dir, "moon-896x896.png");
        Assert.SkipUnless(File.Exists(gguf) && File.Exists(mmproj) && File.Exists(png), "Kimi-VL-A3B-Thinking-2506 GGUF, mmproj or test image not available");
        var slot = Env.Vulkan();
        Assert.SkipWhen(slot is null, "no Vulkan device");
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = gguf,
            Devices = [slot!], ContextLength = 2048, Auxiliary = { [AuxiliaryRoles.Mmproj] = mmproj },
        }, cancellationToken: TestContext.Current.CancellationToken));
        using var vision = model.CreateVisionEncoder();
        var prompt = new ChatTemplate(model.ChatTemplate!, "", "").Render(
            [new ChatMessage("user", Parts: [ChatContentPart.Image(), ChatContentPart.FromText("Describe this image.")])],
            addGenerationPrompt: true);
        Assert.Contains("<|media_start|>image<|media_content|><|media_pad|><|media_end|>Describe this image.", prompt);
        using var session = model.CreateSession(WellKnown.DecodeMultimodalGraph);
        string text = string.Concat(new Generator(session, model.Tokenizer, vision)
            .Generate(prompt, [PngCodec.Read(png)], new TextGenerationOptions { MaxTokens = 48, Sampling = SamplingOptions.Greedy }).Select(t => t.Text));
        Console.Error.WriteLine(text);
        Assert.Contains("MEN WALK ON MOON", text);
    }

    /// <summary>
    /// The real towers of Kimi K2.5 (bartowski/moonshotai_Kimi-K2.5-GGUF <c>mmproj-moonshotai_Kimi-K2.5-f16.gguf</c>), K2.6 (unsloth/Kimi-K2.6-GGUF
    /// <c>mmproj-F16.gguf</c>, saved as <c>mmproj-Kimi-K2.6-F16.gguf</c>) and K3.1 (<c>mmproj-Kimi-K3.1-Pro-f16.gguf</c>: llama.cpp HEAD 15fcfc735's
    /// <c>convert_hf_to_gguf.py --mmproj</c> on moonshotai/Kimi-K3.1-Pro's vision_tower / mm_projector tensors alone) in
    /// <c>~/models/gguf/{Kimi-K2.5,Kimi-K2.6,Kimi-K3.1-Pro}</c> (issue #169), on llama.cpp's test image resized to 896×896 (the 64×64 position grid
    /// itself, 1024 tokens) and 640×480 (resampled grid, padded to 644×504, 414 tokens). The text model is a one-layer deepseek2 stub of the releases'
    /// width 7168 (<c>mk_kimi_stub_text_gguf.py</c>: <c>Kimi-K2.5/kimi-k25-stub-text-f32.gguf</c>; no layer of it runs). K2.5 / K2.6 against
    /// transformers' native kimi_k25 in float32 on the mmproj's own weights (<c>kimi_k25_gguf_vision_reference.py</c>: <c>hf-moon-{size}.bin</c>), K3.1
    /// (no public modeling code) against the same transformers modules with K3.1's changes (<c>kimi_k31_gguf_vision_reference.py</c>:
    /// <c>torch-moon-{size}.bin</c>), and all three against libmtmd (<c>mtmd_image_embeddings.c</c>: <c>reference-moon-{size}.bin</c>).
    /// </summary>
    [Theory]
    [InlineData("Kimi-K2.5", "mmproj-moonshotai_Kimi-K2.5-f16.gguf", "896x896", false)]
    [InlineData("Kimi-K2.5", "mmproj-moonshotai_Kimi-K2.5-f16.gguf", "640x480", false)]
    [InlineData("Kimi-K2.5", "mmproj-moonshotai_Kimi-K2.5-f16.gguf", "640x480", true)]
    [InlineData("Kimi-K2.6", "mmproj-Kimi-K2.6-F16.gguf", "896x896", false)]
    [InlineData("Kimi-K2.6", "mmproj-Kimi-K2.6-F16.gguf", "640x480", false)]
    [InlineData("Kimi-K3.1-Pro", "mmproj-Kimi-K3.1-Pro-f16.gguf", "896x896", false)]
    [InlineData("Kimi-K3.1-Pro", "mmproj-Kimi-K3.1-Pro-f16.gguf", "640x480", false)]
    [InlineData("Kimi-K3.1-Pro", "mmproj-Kimi-K3.1-Pro-f16.gguf", "640x480", true)]
    public void Kimi_real_tower_matches_references(string name, string file, string size, bool gpu)
    {
        string dir = Path.Combine(Models, "gguf", name);
        string stub = Path.Combine(Models, "gguf/Kimi-K2.5/kimi-k25-stub-text-f32.gguf");
        string mmproj = Path.Combine(dir, file);
        string png = Path.Combine(dir, $"moon-{size}.png");
        bool k31 = name.StartsWith("Kimi-K3", StringComparison.Ordinal);
        string reference = Path.Combine(dir, $"{(k31 ? "torch" : "hf")}-moon-{size}.bin");
        string llamaCpp = Path.Combine(dir, $"reference-moon-{size}.bin");
        Assert.SkipUnless(File.Exists(stub) && File.Exists(mmproj) && File.Exists(png) && File.Exists(reference) && File.Exists(llamaCpp),
            $"{name} mmproj, the stub text GGUF or the references not available");
        var slot = gpu ? Env.Vulkan() : Env.Cpu();
        Assert.SkipWhen(slot is null, "no Vulkan device");
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = stub,
            Devices = [slot!], ContextLength = 2048, Auxiliary = { [AuxiliaryRoles.Mmproj] = mmproj },
        }, cancellationToken: TestContext.Current.CancellationToken));
        // 1.4-1.9e-5 relative rms on the CPU and on llvmpipe; the NVIDIA GPUs' reduced-precision accumulation over the 27 layers is looser.
        CheckPng(model, png, reference, gpu ? 5e-3 : 1e-4, k31 ? "torch" : "transformers", gpu);
        // libmtmd's own error: its CPU GELU is an f16 table lookup (GGML_GELU_FP16) and its f16 weights multiply f16-rounded activations. It is
        // 3-5e-3 from transformers on K2.5 / K2.6 (the engine the same); on K3.1 a few tokens that grow into outliers from layer 19 on amplify it
        // to 7e-3 (640×480) and 1.4e-2 (896×896), also with an f32 mmproj and without flash attention.
        CheckPng(model, png, llamaCpp, k31 ? 2.5e-2 : 1e-2, "llama.cpp", gpu);
    }

    private static LlmModel Load(string projector, int maxTokens, bool gpu, string reference)
    {
        string gguf = Path.Combine(Models, "gguf/tiny-random-kimi-k25-vl-f32.gguf");
        string mmproj = Path.Combine(Models, "gguf", projector == "kimik25" ? "mmproj-tiny-random-kimi-k25-vl-f32.gguf" : "mmproj-tiny-random-kimi-k31-vl-f32.gguf");
        Assert.SkipUnless(File.Exists(gguf) && File.Exists(mmproj) && File.Exists(reference), "tiny Kimi GGUF, mmproj or reference not available");
        var slot = gpu ? Env.Vulkan() : Env.Cpu();
        Assert.SkipWhen(slot is null, "no Vulkan device");
        return new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = gguf,
            Devices = [slot!], ContextLength = 256, Auxiliary = { [AuxiliaryRoles.Mmproj] = mmproj },
            ImageTokens = maxTokens > 0 ? new ImageTokenLimits(null, maxTokens) : null,
        }));
    }

    /// <summary>
    /// The tiny checkpoint <paramref name="name"/> through the Hugging Face importer (#168): K2.5 in the published or transformers' native
    /// names, or the K3.1 tower with the K2.5 text model (mk_tiny_kimi_vl.py --native).
    /// </summary>
    private static LlmModel LoadSafetensors(string name, int maxTokens, bool gpu, string reference)
    {
        string dir = Path.Combine(Models, "hf", name);
        Assert.SkipUnless(File.Exists(Path.Combine(dir, "model.safetensors")) && File.Exists(reference), $"{name} or its reference not available");
        var slot = gpu ? Env.Vulkan() : Env.Cpu();
        Assert.SkipWhen(slot is null, "no Vulkan device");
        return new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = dir,
            Devices = [slot!], ContextLength = 256, ImageTokens = maxTokens > 0 ? new ImageTokenLimits(null, maxTokens) : null,
        }));
    }

    private static void Check(LlmModel model, string size, string reference, double bound, string name, bool gpu)
        => CheckPng(model, Path.Combine(K25, $"kimi-{size}.png"), reference, bound, name, gpu);

    private static void CheckPng(LlmModel model, string png, string reference, double bound, string name, bool gpu)
    {
        using var vision = model.CreateVisionEncoder();
        var pre = vision.Preprocess(PngCodec.Read(png));
        var embeddings = vision.EncodeToArray(pre);
        using var file = File.OpenRead(reference);
        using var reader = new BinaryReader(file);
        int rows = reader.ReadInt32();
        Assert.Equal((pre.TokenCount, vision.EmbeddingSize), (rows, reader.ReadInt32()));
        var expected = new float[rows * vision.EmbeddingSize];
        for (int i = 0; i < expected.Length; i++)
        {
            expected[i] = reader.ReadSingle();
        }

        var (maxAbs, _, rms) = Env.Compare(embeddings, expected);
        Console.Error.WriteLine($"{Path.GetFileName(reference)} ({(gpu ? "Vulkan" : "CPU")}) vs {name}: {rows} rows, max |diff| {maxAbs:E2}, relative rms {rms:E2}");
        Assert.True(rms < bound, $"{name}: relative rms {rms}");
    }
}
