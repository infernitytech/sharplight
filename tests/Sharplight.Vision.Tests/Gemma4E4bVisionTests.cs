using Sharplight.Imaging;
using Sharplight.Llm;
using Sharplight.Tasks;

namespace Sharplight.Vision.Tests;

/// <summary>
/// unsloth/gemma-4-E4B-it-GGUF (<c>gemma-4-E4B-it-Q4_K_M.gguf</c> with <c>mmproj-F16.gguf</c>, issue #1335): the <c>gemma4v</c> tower with
/// clamped linears, without standardization and with a <c>gemma4a</c> audio half (Gemma4E4bAudioTests, #1337), on llama.cpp's moon-landing image
/// at 912×672 (266 rows), against libmtmd's embeddings (tests/Sharplight.Families.Tests/tools/mtmd_image_embeddings.c, llama.cpp HEAD 15fcfc735,
/// CPU: <c>reference-moon-912x672.bin</c>). Skipped without the files in models/gguf/gemma-4-E4B-it (artifact
/// <c>references/gemma-4-E4B-it-moon-issue-1335.tar.gz</c> holds the image and the reference).
/// </summary>
public class Gemma4E4bVisionTests
{
    private static readonly string Dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/gguf/gemma-4-E4B-it");
    private static readonly string Gguf = Path.Combine(Dir, "gemma-4-E4B-it-Q4_K_M.gguf");
    private static readonly string Mmproj = Path.Combine(Dir, "mmproj-F16.gguf");
    private static readonly string Png = Path.Combine(Dir, "moon-912x672.png");
    private static readonly string Reference = Path.Combine(Dir, "reference-moon-912x672.bin");

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Gemma4_e4b_tower_matches_libmtmd(bool gpu)
    {
        Assert.SkipUnless(File.Exists(Gguf) && File.Exists(Mmproj) && File.Exists(Png) && File.Exists(Reference),
            "gemma-4-E4B-it GGUF, mmproj, test image or reference not available");
        var slot = gpu ? Env.Vulkan() : Env.Cpu();
        Assert.SkipWhen(slot is null, "no Vulkan device");
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = Gguf, Devices = [slot!], ContextLength = 512, Auxiliary = { [AuxiliaryRoles.Mmproj] = Mmproj },
        }, cancellationToken: TestContext.Current.CancellationToken));
        using var vision = model.CreateVisionEncoder();
        Assert.False(vision.Parameters.Standardize);
        var pre = vision.Preprocess(PngCodec.Read(Png));
        Assert.Equal(266, pre.TokenCount);
        var embeddings = vision.EncodeToArray(pre);

        using var file = File.OpenRead(Reference);
        using var reader = new BinaryReader(file);
        int rows = reader.ReadInt32();
        Assert.Equal((pre.TokenCount, vision.EmbeddingSize), (rows, reader.ReadInt32()));
        var expected = new float[rows * vision.EmbeddingSize];
        for (int i = 0; i < expected.Length; i++)
        {
            expected[i] = reader.ReadSingle();
        }

        var (maxAbs, _, rms) = Env.Compare(embeddings, expected);
        Console.Error.WriteLine($"Gemma 4 E4B tower ({slot!.Device.Info.Provider}) vs libmtmd: {rows} rows, max |diff| {maxAbs:E2}, relative rms {rms:E2}");
        // CPU: 5.4e-3 on the Ryzen 9950X (libmtmd rounds the activations to f16 for its f16 weights; without the clamps libmtmd itself moves by 0.74).
        Assert.True(rms < (gpu ? 1.5e-2 : 1e-2), $"relative rms {rms}");
    }
}
