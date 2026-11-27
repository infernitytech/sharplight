using Sharplight.Imaging;
using Sharplight.Llm;

namespace Sharplight.Vision.Tests;

/// <summary>
/// The tiny Kimi towers (issue #131; tests/Sharplight.Families.Tests/tools/mk_tiny_kimi_vl.py) from PNG files through MoonViT's navit preprocessing
/// (truncating down-scale within the patch limit, PIL bicubic, black padding to whole 28-pixel units). K2.5 (<c>kimik25</c>): against transformers'
/// native kimi_k25 on the processor's pixels (kimi_vision_reference.py: <c>hf-kimi-{size}[-limit64].bin</c>; the limit of 64 patches, 16 merged tokens,
/// makes the 300×200 image scale down to 139×93) and against libmtmd (mtmd_image_embeddings.c, llama.cpp HEAD ed2153e: <c>reference-kimi-{size}.bin</c>).
/// K3.1 (<c>kimik31</c>, no public modeling code) against libmtmd only. The text model is the tiny K2.5 GGUF (vocabulary and width).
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
    public void Kimi_k25_tower_from_png_matches_transformers(string size, int maxTokens, bool gpu)
    {
        string reference = Path.Combine(K25, $"hf-kimi-{size}{(maxTokens > 0 ? $"-limit{maxTokens * 4}" : "")}.bin");
        using var model = Load("kimik25", maxTokens, gpu, reference);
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
    public void Kimi_k31_tower_from_png_matches_llama_cpp(string size, bool gpu)
    {
        string reference = Path.Combine(Models, "hf/tiny-random-kimi-k31-vl", $"reference-kimi-{size}.bin");
        using var model = Load("kimik31", 0, gpu, reference);
        // libmtmd's own error, 2-3e-4 relative rms from transformers on the K2.5 tower, is 4e-4 here.
        Check(model, size, reference, gpu ? 3e-3 : 1e-3, "llama.cpp", gpu);
    }

    private static LlmModel Load(string projector, int maxTokens, bool gpu, string reference)
    {
        string gguf = Path.Combine(Models, "gguf/tiny-random-kimi-k25-vl-f32.gguf");
        string mmproj = Path.Combine(Models, "gguf", projector == "kimik25" ? "mmproj-tiny-random-kimi-k25-vl-f32.gguf" : "mmproj-tiny-random-kimi-k31-vl-f32.gguf");
        Assert.SkipUnless(File.Exists(gguf) && File.Exists(mmproj) && File.Exists(reference), "tiny Kimi GGUF, mmproj or reference not available");
        var slot = gpu ? Env.Vulkan() : Env.Cpu();
        Assert.SkipWhen(slot is null, "no Vulkan device");
        return LlmModel.Load(TestHost.Loader, gguf, new LlmLoadOptions
        {
            Devices = [slot!], ContextLength = 256, Auxiliary = { [AuxiliaryRoles.Mmproj] = mmproj },
            ImageTokens = maxTokens > 0 ? new ImageTokenLimits(null, maxTokens) : null,
        });
    }

    private static void Check(LlmModel model, string size, string reference, double bound, string name, bool gpu)
    {
        using var vision = model.CreateVisionEncoder();
        var pre = vision.Preprocess(PngCodec.Read(Path.Combine(K25, $"kimi-{size}.png")));
        var embeddings = vision.Encode(pre);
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
