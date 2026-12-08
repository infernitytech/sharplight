using Sharplight.Imaging;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Tasks;

namespace Sharplight.Vision.Tests;

/// <summary>
/// The vision tower of tencent/Hy4-flash (#481): the release's 441 BF16 <c>vit.*</c> tensors (fetch_hf_vision_tensors.py with the prefix
/// <c>vit.</c>), converted by llama.cpp HEAD e89795b (<c>convert_hf_to_gguf.py --mmproj --outtype f16</c>), on llama.cpp's test image resized to
/// 640×480 (whole 32-pixel merge units) and 630×470 (resized to 640×480 by the preprocessing): 15 × 20 merged tokens plus 15 newline rows. References:
/// libmtmd on the CPU (tools/mtmd_image_embeddings.c, <c>reference-moon-{size}.bin</c>) and transformers PR 50903's <c>HYV4VLVisionModel</c> in f32 on
/// the mmproj's f16-rounded weights with the tanh GELU llama.cpp runs (<c>hf-moon-{size}.bin</c>; the port itself, vLLM and SGLang run the exact GELU
/// the config names, which moves the rows by 1-2 % relative rms; #584 settled on tanh, the form the tower was trained with). libmtmd's CPU GELU reads an f16 table (1e-3 from transformers on the aligned image).
/// The text model only supplies the vocabulary and width (AtomicChat's IQ2 GGUF with <c>hy_v4_flash.rope.dimension_sections</c> added, without
/// which libmtmd refuses the projector). Skipped without the files in <c>~/models/gguf/Hy4-flash-AD-mrope</c>.
/// </summary>
public class HyV4FlashVisionTests
{
    private static readonly string Dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/gguf/Hy4-flash-AD-mrope");

    [Theory]
    [InlineData("640x480", false)]
    [InlineData("640x480", true)]
    [InlineData("630x470", false)]
    [InlineData("630x470", true)]
    public void Hy4_flash_image_embeddings_match_references(string size, bool gpu)
    {
        string gguf = Path.Combine(Dir, "Hy4-flash-AD-IQ2_S-IQ2_XXS-00001-of-00002.gguf");
        string mmproj = Path.Combine(Dir, "mmproj-Hy4-flash-f16.gguf");
        string png = Path.Combine(Dir, $"moon-{size}.png");
        string llamaCpp = Path.Combine(Dir, $"reference-moon-{size}.bin");
        string transformers = Path.Combine(Dir, $"hf-moon-{size}.bin");
        Assert.SkipUnless(File.Exists(gguf) && File.Exists(mmproj) && File.Exists(png) && File.Exists(llamaCpp) && File.Exists(transformers),
            "Hy4-flash IQ2 GGUF, mmproj, test image or references not available");
        var slot = gpu ? Env.Vulkan() : Env.Cpu();
        Assert.SkipWhen(slot is null, "no GPU device");
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = gguf,
            Devices = [slot!], ContextLength = 1024, Auxiliary = { [AuxiliaryRoles.Mmproj] = mmproj },
        }, cancellationToken: TestContext.Current.CancellationToken));
        Assert.True(model.Definition.Graphs.ContainsKey(WellKnown.DecodeMultimodalGraph));
        Assert.Equal(4, model.Definition.Property(WellKnown.PositionAxes, 1));
        using var vision = model.CreateVisionEncoder();
        var pre = vision.Preprocess(PngCodec.Read(png));
        Assert.Equal((20, 15, 315), (pre.MergedWidth, pre.MergedHeight, pre.TokenCount));
        var embeddings = vision.EncodeToArray(pre);
        string backend = slot!.Device.GetType().Name;
        foreach (var (file, name, bound) in new[] { (llamaCpp, "libmtmd", 6e-3), (transformers, "transformers", gpu ? 3e-3 : 5e-4) })
        {
            var expected = Read(file, pre.TokenCount, vision.EmbeddingSize);
            var (maxAbs, _, rms) = Env.Compare(embeddings, expected);
            Console.Error.WriteLine($"Hy4-flash {size} ({backend}) vs {name}: max |diff| {maxAbs:E2} of range {expected.Max(MathF.Abs):F2}, relative rms {rms:E2}");
            Assert.True(rms < bound, $"{name}: relative rms {rms}");
        }
    }

    // int32 rows, int32 width, rows x width float32.
    private static float[] Read(string path, int rows, int width)
    {
        using var reader = new BinaryReader(File.OpenRead(path));
        Assert.Equal((rows, width), (reader.ReadInt32(), reader.ReadInt32()));
        var values = new float[rows * width];
        for (int i = 0; i < values.Length; i++)
        {
            values[i] = reader.ReadSingle();
        }

        return values;
    }
}
