using System.Text;
using System.Text.Json;
using Sharplight.Imaging;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Tasks;
using Sharplight.Templating;

namespace Sharplight.Vision.Tests;

/// <summary>
/// The <c>idefics3</c> and <c>gemma3</c> mmproj towers on real checkpoints after #139 (Pillow 11+'s resize pass order, <c>resize.pass_order</c>
/// <c>pillow</c>), issue #253: llama.cpp's moon-landing test image (tools/mtmd/test-1.jpeg, 640×488, saved as moon.png) through the GGUF's chat
/// template with the media marker before "Describe this image.", greedy, against llama-mtmd-cli (llama.cpp b11177, CPU,
/// <c>-p "Describe this image." --temp 0 -ngl 0</c>; its default chat template renders these two prompts like the GGUFs' Jinja templates).
/// <list type="bullet">
/// <item>SmolVLM-256M-Instruct: f16 text GGUF and mmproj converted from HuggingFaceTB/SmolVLM-256M-Instruct with llama.cpp's convert_hf_to_gguf.py
/// (98cc730cc, writes <c>clip.vision.preproc_image_size</c> 2048): 4×4 tiles plus the overview, 60 tokens identical to llama.cpp's.</item>
/// <item>gemma-3-4b-it (ggml-org/gemma-3-4b-it-GGUF Q4_K_M + mmproj-model-f16), 64 tokens. llama.cpp letterboxes the image into the 896×896 square
/// (aspect kept, black bars: <c>PAD_CEIL</c>), transformers' Gemma3ImageProcessor and the engine stretch it. On moon-letterbox-896.png (llama.cpp's
/// own resize done beforehand with Pillow bilinear: 896×684 pasted at y = 106; llama.cpp gives bit-identical embeddings for it and moon.png) the
/// engine gives llama.cpp's text; on moon.png it shares the first 23 tokens and then takes " front page" where llama.cpp takes " clipping" (the
/// continuation after that is not checked: it differs between CPU tiers and devices).</item>
/// </list>
/// The GPU cases hold the same expectations; they pass on an RTX 4090 with Vulkan and CUDA (<c>SHARPLIGHT_TEST_PROVIDER=cuda</c>), issue #295.
/// Skipped without the files in models/gguf/SmolVLM-256M-Instruct and models/gguf/gemma-3-4b-it (artifact models/siglip-vl-issue-253.tar.gz, the gemma
/// GGUFs from ggml-org/gemma-3-4b-it-GGUF; docs/model-support.md section 7).
/// </summary>
public class SiglipVlVisionTests
{
    private static readonly string Models = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/gguf");

    // llama-mtmd-cli's 60 tokens (the answer starts with the space the model generates after "Assistant:").
    private const string SmolVlm = " The image depicts a newspaper cover with a headline that reads \"MEN WALK ON MOON.\" The headline is written in bold, capital letters and is positioned at the top of the image. Below the headline, there is a subheading that reads \"ASTRONAUTS LAND ON";

    // llama-mtmd-cli's 64 tokens on moon.png.
    private const string LlamaCppGemma3 = "Here's a description of the image you sent:\n\n**Overall Impression:**\n\nThe image is a vintage newspaper clipping from *The New York Times*, announcing the historic event of the first moon landing. It has a slightly aged, worn look, typical of old newspapers.\n\n**Details:**\n\n*   **Headline";

    // The first 23 tokens, which the stretched image shares with llama.cpp's letterboxed one.
    private const string Gemma3SharedPrefix = "Here's a description of the image you sent:\n\n**Overall Impression:**\n\nThe image is a vintage newspaper";

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void SmolVlm_256m_describes_the_test_image_like_llama_cpp(bool gpu)
    {
        string dir = Path.Combine(Models, "SmolVLM-256M-Instruct");
        string text = Describe(gpu, Path.Combine(dir, "SmolVLM-256M-Instruct-f16.gguf"), Path.Combine(dir, "mmproj-SmolVLM-256M-Instruct-f16.gguf"),
            Path.Combine(dir, "moon.png"), 60, out int tokens);
        Console.Error.WriteLine($"SmolVLM-256M ({(gpu ? "GPU" : "CPU")}): {JsonSerializer.Serialize(text)}");
        // 16 tiles and the overview, 64 rows each after the pixel shuffle.
        Assert.Equal(17 * 64, tokens);
        Assert.Equal(SmolVlm, text);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Gemma3_4b_describes_the_letterboxed_test_image_like_llama_cpp(bool gpu)
    {
        string dir = Path.Combine(Models, "gemma-3-4b-it");
        string text = Describe(gpu, Path.Combine(dir, "gemma-3-4b-it-Q4_K_M.gguf"), Path.Combine(dir, "mmproj-model-f16.gguf"),
            Path.Combine(dir, "moon-letterbox-896.png"), 64, out int tokens);
        Console.Error.WriteLine($"gemma-3-4b-it letterboxed ({(gpu ? "GPU" : "CPU")}): {JsonSerializer.Serialize(text)}");
        Assert.Equal(256, tokens);
        Assert.Equal(LlamaCppGemma3, text);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Gemma3_4b_stretched_test_image_leaves_llama_cpp_after_23_tokens(bool gpu)
    {
        string dir = Path.Combine(Models, "gemma-3-4b-it");
        string text = Describe(gpu, Path.Combine(dir, "gemma-3-4b-it-Q4_K_M.gguf"), Path.Combine(dir, "mmproj-model-f16.gguf"),
            Path.Combine(dir, "moon.png"), 64, out int tokens);
        Assert.Equal(256, tokens);
        Console.Error.WriteLine($"gemma-3-4b-it stretched ({(gpu ? "GPU" : "CPU")}): {JsonSerializer.Serialize(text)}");
        // Past " front page" the stretched image's greedy text depends on the kernels' accumulation order (the CPU's avx2 and v128 tiers
        // and the run that first recorded it give three different continuations, #377), so only the shared start is checked.
        Assert.StartsWith(Gemma3SharedPrefix + " front page", text, StringComparison.Ordinal);
    }

    private static string Describe(bool gpu, string gguf, string mmproj, string png, int maxNewTokens, out int imageTokens)
    {
        Assert.SkipUnless(File.Exists(gguf) && File.Exists(mmproj) && File.Exists(png), $"{Path.GetFileName(gguf)}, its mmproj or {Path.GetFileName(png)} not available");
        var slot = gpu ? Env.Vulkan() : Env.Cpu();
        Assert.SkipWhen(slot is null, "no GPU device");
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = gguf,
            Devices = [slot!], ContextLength = 4096, Auxiliary = { [AuxiliaryRoles.Mmproj] = mmproj },
        }));
        using var vision = model.CreateVisionEncoder();
        var image = PngCodec.Read(png);
        imageTokens = vision.Preprocess(image).TokenCount;

        using var session = model.CreateSession(WellKnown.DecodeMultimodalGraph);
        var gen = new Generator(session, model.Tokenizer, vision);
        // llama-mtmd-cli puts its media marker before the prompt text.
        var prompt = new ChatTemplate(model.ChatTemplate!, "", "").Render(
            [new ChatMessage("user", vision.Parameters.ImageToken + "Describe this image.")], addGenerationPrompt: true);
        var sb = new StringBuilder();
        foreach (var t in gen.Generate(prompt, [image], new TextGenerationOptions { MaxNewTokens = maxNewTokens, Sampling = SamplingOptions.Greedy }))
        {
            sb.Append(t.Text);
        }

        return sb.ToString();
    }
}
