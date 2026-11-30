using System.Buffers.Binary;

using Sharplight.Imaging;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Runtime;

namespace Sharplight.Vision.Tests;

/// <summary>
/// Hunyuan v4 Flash with images (#127): the tiny VL checkpoint of tests/Sharplight.Families.Tests/tools/mk_tiny_hy_v4_flash.py --vl (the
/// <c>hy_v4_flash</c> text model with interleaved M-RoPE sections [4, 2, 2], and the Hy4-flash vision tower: HunyuanVL's trunk on an 8×8 learned
/// position grid, the rmsnorm_mlp_adapter projector with a newline column), converted by llama.cpp HEAD bf062c6 (convert_tiny_gguf.py,
/// convert_tiny_mmproj.py) into <c>gguf/tiny-random-hy-v4-flash-vl-f32.gguf</c> and its mmproj. The image embeddings are compared with libmtmd's
/// (tools/mtmd_image_embeddings.c, <c>reference-{image}.bin</c> next to the checkpoint) for the raw prompt <c>The picture &lt;__media__&gt; shows</c>
/// (libmtmd frames the image with the start / end tokens the chat template writes around the placeholder). sine-128x96.png needs no resize
/// (whole 32-pixel merge units); cos-150x70.png is resized to 160×64, where Sharplight's bicubic filter and libmtmd's torch-style one differ
/// slightly. The greedy ids come from the transformers port (tests/Sharplight.Families.Tests/tools/hy_v4_flash_vl_hf_reference.py
/// <c>--hash-image-ids</c> on libmtmd's image embeddings): the Engram n-grams after an image hash the image placeholder id there, as in vLLM and
/// SGLang (#483), where libmtmd hashes the pad id. With the pad id the script gives libmtmd's ids (tools/mtmd_greedy.c) at window 64. The
/// safetensors checkpoint itself (#480, <c>vit.*</c> tensors, tower in the primary source) must give the same embeddings (bit for bit with the
/// GGUF + mmproj on the CPU) and ids. The window-8 cases (#477) patch the GGUF's sliding window. Skipped without the files (artifact <c>models/tiny-random-hy-v4-flash-vl-issue-127.tar.gz</c>,
/// extract into ~/models).
/// </summary>
public class TinyHyV4FlashVisionTests
{
    private static readonly string Home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
    private static readonly string Gguf = Path.Combine(Home, "models/gguf/tiny-random-hy-v4-flash-vl-f32.gguf");
    private static readonly string Mmproj = Path.Combine(Home, "models/gguf/mmproj-tiny-random-hy-v4-flash-vl-f32.gguf");
    private static readonly string Dir = Path.Combine(Home, "models/hf/tiny-random-hy-v4-flash-vl");

    private const string Prompt = "The picture <｜hy_image▁start:opensource｜><｜hy_image▁pad:opensource｜><｜hy_image▁end:opensource｜> shows";

    // transformers PR 50903 (eb1d5db4, CPU, f32; hy_v4_flash_vl_hf_reference.py 64 --hash-image-ids): 16 greedy ids after the prompt with the
    // config's window, which covers the test sequence. Smallest top-2 gaps 0.047 (sine, step 11) and 0.016 (cos, step 4). libmtmd (llama.cpp HEAD
    // bf062c6, which hashes the pad id after the image) gives sine [443, 131, 616, 75, 946, 988, 110, 827, 185, 777, 909, 615, 516, 530, 594, 39]
    // and cos [185, 612, 67, 950, 773, 140, 352, 516, 320, 67, 616, 5, 31, 944, 350, 261]; they share the first 2 / 3 ids (#483).
    private static readonly Dictionary<string, int[]> s_ids = new()
    {
        ["sine-128x96"] = [443, 131, 352, 364, 882, 988, 182, 235, 131, 610, 998, 676, 724, 44, 167, 993],
        ["cos-150x70"] = [185, 612, 67, 132, 103, 774, 210, 993, 417, 264, 681, 152, 596, 153, 475, 427],
    };

    // The same script with window 8 (--hash-image-ids): the sliding window counts rows (cache indices), as in vLLM and SGLang. libmtmd's window
    // counts M-RoPE time positions, which one image's rows share, so it gives other ids here (#477). The first 15 ids of cos-150x70: its 16th is a
    // near tie (350 over the runner-up by 0.016).
    private static readonly Dictionary<string, int[]> s_window8Ids = new()
    {
        ["sine-128x96"] = [37, 162, 764, 122, 963, 729, 84, 742, 401, 162, 989, 302, 995, 889, 624, 676],
        ["cos-150x70"] = [926, 998, 401, 856, 71, 44, 65, 94, 358, 358, 941, 245, 417, 258, 441],
    };

    // Prefilled in one pass (256 rows), and in 5-row passes whose boundaries fall inside the image.
    [Theory]
    [InlineData("sine-128x96", 256, false)]
    [InlineData("sine-128x96", 256, true)]
    [InlineData("sine-128x96", 5, false)]
    [InlineData("sine-128x96", 5, true)]
    [InlineData("cos-150x70", 256, false)]
    [InlineData("cos-150x70", 256, true)]
    [InlineData("cos-150x70", 5, false)]
    [InlineData("cos-150x70", 5, true)]
    public void Sliding_window_counts_rows_of_the_image(string image, int maxBatchTokens, bool gpu)
    {
        string png = Path.Combine(Dir, image + ".png");
        Assert.SkipUnless(File.Exists(Gguf) && File.Exists(Mmproj) && File.Exists(png), "tiny hy_v4_flash VL files not available");
        var slot = gpu ? Env.Vulkan() : Env.Cpu();
        Assert.SkipWhen(slot is null, "no GPU device");
        string gguf = Path.Combine(Path.GetTempPath(), "sl-hyv4-window-" + Guid.NewGuid().ToString("N") + ".gguf");
        try
        {
            File.WriteAllBytes(gguf, WithSlidingWindow(File.ReadAllBytes(Gguf), 64, 8));
            using var model = LlmModel.Load(TestHost.Loader, gguf, new LlmLoadOptions
            {
                Devices = [slot!], ContextLength = 256, MaxBatchTokens = maxBatchTokens, Auxiliary = { [AuxiliaryRoles.Mmproj] = Mmproj },
                KvCacheType = Sharplight.Tensors.DataType.F32,
            });
            using var vision = model.CreateVisionEncoder();
            int[] expected = s_window8Ids[image];
            using var session = model.CreateSession(WellKnown.DecodeMultimodalGraph);
            var options = new TextGenerationOptions { MaxNewTokens = expected.Length, Sampling = SamplingOptions.Greedy, StopAtEog = false };
            var ids = new Generator(session, model.Tokenizer, vision).Generate(Prompt, [PngCodec.Read(png)], options).Select(t => t.Id).ToArray();
            Console.Error.WriteLine($"hy_v4_flash window 8 {image} ({(gpu ? "GPU" : "CPU")}, {maxBatchTokens} rows per pass) greedy: {string.Join(' ', ids)}");
            Assert.Equal(expected, ids);
        }
        finally
        {
            File.Delete(gguf);
        }
    }

    // Replaces the value of the u32 metadata key "hy_v4_flash.attention.sliding_window" (GGUF: key bytes, u32 type 4, value).
    private static byte[] WithSlidingWindow(byte[] file, uint from, uint to)
    {
        var key = "hy_v4_flash.attention.sliding_window"u8;
        Span<byte> entry = stackalloc byte[key.Length + 8];
        key.CopyTo(entry);
        BinaryPrimitives.WriteUInt32LittleEndian(entry[key.Length..], 4);
        BinaryPrimitives.WriteUInt32LittleEndian(entry[(key.Length + 4)..], from);
        int at = file.AsSpan().IndexOf(entry);
        Assert.True(at >= 0, "no sliding_window entry");
        BinaryPrimitives.WriteUInt32LittleEndian(file.AsSpan(at + key.Length + 4), to);
        return file;
    }

    [Theory]
    [InlineData("sine-128x96", 3, 4, false, false)]
    [InlineData("sine-128x96", 3, 4, true, false)]
    [InlineData("cos-150x70", 2, 5, false, false)]
    [InlineData("cos-150x70", 2, 5, true, false)]
    [InlineData("sine-128x96", 3, 4, false, true)]
    [InlineData("sine-128x96", 3, 4, true, true)]
    [InlineData("cos-150x70", 2, 5, false, true)]
    [InlineData("cos-150x70", 2, 5, true, true)]
    public void Tiny_hy_v4_flash_image_matches_references(string image, int rows, int columns, bool gpu, bool huggingFace)
    {
        string png = Path.Combine(Dir, image + ".png");
        string reference = Path.Combine(Dir, $"reference-{image}.bin");
        bool checkpoint = huggingFace ? File.Exists(Path.Combine(Dir, "model.safetensors")) : File.Exists(Gguf) && File.Exists(Mmproj);
        Assert.SkipUnless(checkpoint && File.Exists(png) && File.Exists(reference), "tiny hy_v4_flash VL files not available");
        var slot = gpu ? Env.Vulkan() : Env.Cpu();
        Assert.SkipWhen(slot is null, "no GPU device");
        using var model = Load(slot!, huggingFace);
        Assert.True(model.Definition.Graphs.ContainsKey(WellKnown.DecodeMultimodalGraph));
        Assert.Equal(4, model.Definition.Property(WellKnown.PositionAxes, 1));
        using var vision = model.CreateVisionEncoder();
        var input = PngCodec.Read(png);
        var pre = vision.Preprocess(input);
        // Every grid row is followed by the newline column.
        Assert.Equal((columns, rows, rows * (columns + 1)), (pre.MergedWidth, pre.MergedHeight, pre.TokenCount));

        var embeddings = vision.Encode(pre);
        var expected = Read(reference, pre.TokenCount, vision.EmbeddingSize);
        var (maxAbs, _, rms) = Env.Compare(embeddings, expected);
        Console.Error.WriteLine($"hy_v4_flash {image} ({(huggingFace ? "HF" : "GGUF")}, {(gpu ? "GPU" : "CPU")}) vs libmtmd: max |diff| {maxAbs:E2} of range {expected.Max(MathF.Abs):F2}, relative rms {rms:E2}");
        // libmtmd's CPU GELU reads an f16 table (4e-4 relative rms on the aligned image); the resized one differs by the resampling filters as
        // well (torch-style bicubic in libmtmd, Pillow-style here; 9e-4).
        Assert.True(rms < (gpu ? 5e-3 : 2e-3), $"relative rms {rms}");

        if (huggingFace && !gpu && File.Exists(Gguf) && File.Exists(Mmproj))
        {
            // The same f32 weights and preprocessing: the embeddings of the GGUF and its mmproj, bit for bit.
            using var gguf = Load(slot!, huggingFace: false);
            using var ggufVision = gguf.CreateVisionEncoder();
            Assert.Equal(ggufVision.Encode(ggufVision.Preprocess(input)), embeddings);
        }

        // M-RoPE rows of the image: (p, p + row, p + column); the text after it continues at p + max(columns + 1, rows).
        var mm = vision.Multimodal!;
        var tokens = model.Tokenizer.Encode(Prompt, addSpecial: false, parseSpecial: true);
        var assembled = mm.Assemble(new MultimodalContext(model.Definition, t => model.Tokenizer.Encode(t, addSpecial: false, parseSpecial: true) is [var id] ? id : null),
            tokens, [pre], 0);
        int first = Array.FindIndex(assembled.ImageIndex, i => i >= 0);
        int p = assembled.Positions[first * 4];
        int last = first + pre.TokenCount - 1;
        Assert.Equal((p, p + rows - 1, p + columns), (assembled.Positions[last * 4], assembled.Positions[last * 4 + 1], assembled.Positions[last * 4 + 2]));
        Assert.Equal(p + Math.Max(columns + 1, rows), assembled.Positions[(last + 1) * 4]);

        using var session = model.CreateSession(WellKnown.DecodeMultimodalGraph);
        var ids = new Generator(session, model.Tokenizer, vision)
            .Generate(Prompt, [input], new TextGenerationOptions { MaxNewTokens = 16, Sampling = SamplingOptions.Greedy, StopAtEog = false })
            .Select(t => t.Id).ToArray();
        Console.Error.WriteLine($"hy_v4_flash {image} ({(huggingFace ? "HF" : "GGUF")}, {(gpu ? "GPU" : "CPU")}) greedy: {string.Join(' ', ids)}");
        Assert.Equal(s_ids[image], ids);
    }

    private static LlmModel Load(DeviceSlot slot, bool huggingFace)
    {
        var options = new LlmLoadOptions { Devices = [slot], ContextLength = 256, KvCacheType = Sharplight.Tensors.DataType.F32 };
        if (!huggingFace)
        {
            options.Auxiliary[AuxiliaryRoles.Mmproj] = Mmproj;
        }

        return LlmModel.Load(TestHost.Loader, huggingFace ? Dir : Gguf, options);
    }

    // int32 rows, int32 width, rows × width float32 (mtmd_image_embeddings.c).
    private static float[] Read(string path, int rows, int width)
    {
        using var file = File.OpenRead(path);
        using var reader = new BinaryReader(file);
        Assert.Equal((rows, width), (reader.ReadInt32(), reader.ReadInt32()));
        var values = new float[rows * width];
        for (int i = 0; i < values.Length; i++)
        {
            values[i] = reader.ReadSingle();
        }

        return values;
    }
}
