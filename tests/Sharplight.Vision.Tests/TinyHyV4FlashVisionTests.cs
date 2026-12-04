using System.Buffers.Binary;

using Sharplight.Imaging;
using Sharplight.Llm;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tasks;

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
/// GGUF + mmproj on the CPU) and ids. The window-8 cases (#477) patch the GGUF's sliding window. The sparse-regime cases (#478) patch the
/// indexer budget to 8 tokens (GGUF and config.json) with a long text after the image. Skipped without the files (artifact <c>models/tiny-random-hy-v4-flash-vl-issue-127.tar.gz</c>,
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
            using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
            {
                ModelPath = gguf,
                Devices = [slot!], ContextLength = 256, MaxBatchTokens = maxBatchTokens, Auxiliary = { [AuxiliaryRoles.Mmproj] = Mmproj },
                KvCacheType = Sharplight.Tensors.DataType.F32,
            }, cancellationToken: TestContext.Current.CancellationToken));
            using var vision = model.CreateVisionEncoder();
            int[] expected = s_window8Ids[image];
            using var session = model.CreateSession(WellKnown.DecodeMultimodalGraph);
            var options = new TextGenerationOptions { MaxTokens = expected.Length, Sampling = SamplingOptions.Greedy, StopAtEog = false };
            var ids = new Generator(session, model.Tokenizer, vision).Generate(Prompt, [PngCodec.Read(png)], options).Select(t => t.Id).ToArray();
            Console.Error.WriteLine($"hy_v4_flash window 8 {image} ({(gpu ? "GPU" : "CPU")}, {maxBatchTokens} rows per pass) greedy: {string.Join(' ', ids)}");
            Assert.Equal(expected, ids);
        }
        finally
        {
            File.Delete(gguf);
        }
    }

    // The sparse regime (#478): index_topk 8 (each query attends its own pool of 4 and the best earlier one) and a text after the image, so most
    // rows see more than the budget. A pool rotates at its first token's M-RoPE positions (t, y, x), as in transformers, SGLang and llama.cpp.
    private const string SparseSuffix = " a smooth wave drawn across a light background, with gentle curves that rise and fall in a regular rhythm from"
        + " the left edge to the right edge of the frame, and the colours change slowly from one side to the other as the line moves on";

    // hy_v4_flash_vl_hf_reference.py 256 --hash-image-ids --index-topk 8 --suffix SparseSuffix (98 prompt tokens). Smallest top-2 gaps: sine 0.181
    // (step 12); cos has a near tie at step 5 (0.015), so its first 4 ids. Without --hash-image-ids the script gives libmtmd's ids
    // (tools/mtmd_greedy.c, llama.cpp HEAD bf062c6, GGUF patched to top_k 8 / window 256) for all 16 steps of both images: sine
    // [556, 809, 443, 417, 427, 940, 149, 486, 704, 954, 587, 958, 556, 869, 139, 632], cos [409, 895, 119, 1, 162, 171, 576, 741, 471, 267, 44,
    // 954, 474, 366, 207, 998]. Rotating the pools at their first cache row instead (Sharplight before #478) gives sine [998, 822, 731, ...] and
    // cos [392, 250, 598, ...].
    private static readonly Dictionary<string, int[]> s_sparseIds = new()
    {
        ["sine-128x96"] = [556, 788, 441, 535, 983, 958, 841, 571, 881, 266, 122, 86, 61, 547, 586, 954],
        ["cos-150x70"] = [392, 6, 837, 488],
    };

    [Theory]
    [InlineData("sine-128x96", 256, false, false)]
    [InlineData("sine-128x96", 256, true, false)]
    [InlineData("sine-128x96", 7, false, false)]
    [InlineData("sine-128x96", 7, true, false)]
    [InlineData("cos-150x70", 256, false, false)]
    [InlineData("cos-150x70", 256, true, false)]
    [InlineData("sine-128x96", 256, false, true)]
    [InlineData("sine-128x96", 256, true, true)]
    [InlineData("cos-150x70", 7, true, true)]
    public void Sparse_indexer_pools_rotate_at_their_M_RoPE_positions(string image, int maxBatchTokens, bool gpu, bool huggingFace)
    {
        string png = Path.Combine(Dir, image + ".png");
        bool checkpoint = huggingFace ? File.Exists(Path.Combine(Dir, "model.safetensors")) : File.Exists(Gguf) && File.Exists(Mmproj);
        Assert.SkipUnless(checkpoint && File.Exists(png), "tiny hy_v4_flash VL files not available");
        var slot = gpu ? Env.Vulkan() : Env.Cpu();
        Assert.SkipWhen(slot is null, "no GPU device");
        string copy = Path.Combine(Path.GetTempPath(), "sl-hyv4-sparse-" + Guid.NewGuid().ToString("N"));
        try
        {
            string source;
            if (huggingFace)
            {
                // The checkpoint's files with index_topk 8 and a window over the whole sequence in config.json.
                Directory.CreateDirectory(copy);
                foreach (string file in Directory.GetFiles(Dir).Where(f => Path.GetFileName(f) != "config.json"))
                {
                    File.CreateSymbolicLink(Path.Combine(copy, Path.GetFileName(file)), file);
                }

                var config = System.Text.Json.Nodes.JsonNode.Parse(File.ReadAllText(Path.Combine(Dir, "config.json")))!.AsObject();
                config["index_topk"] = 8;
                config["sliding_window"] = 256;
                config["window_size"] = new System.Text.Json.Nodes.JsonArray(255, 0);
                File.WriteAllText(Path.Combine(copy, "config.json"), config.ToJsonString());
                source = copy;
            }
            else
            {
                source = copy + ".gguf";
                var bytes = WithU32(File.ReadAllBytes(Gguf), "hy_v4_flash.attention.indexer.top_k", 64, 8);
                File.WriteAllBytes(source, WithU32(bytes, "hy_v4_flash.attention.sliding_window", 64, 256));
            }

            var load = new LlmLoadOptions { ModelPath = source, Devices = [slot!], ContextLength = 256, MaxBatchTokens = maxBatchTokens, KvCacheType = Sharplight.Tensors.DataType.F32 };
            if (!huggingFace)
            {
                load.Auxiliary[AuxiliaryRoles.Mmproj] = Mmproj;
            }

            using var model = new LlmModel(TaskModel.Load(TestHost.Loader, load, cancellationToken: TestContext.Current.CancellationToken));
            using var vision = model.CreateVisionEncoder();
            int[] expected = s_sparseIds[image];
            using var session = model.CreateSession(WellKnown.DecodeMultimodalGraph);
            var options = new TextGenerationOptions { MaxTokens = expected.Length, Sampling = SamplingOptions.Greedy, StopAtEog = false };
            var ids = new Generator(session, model.Tokenizer, vision).Generate(Prompt + SparseSuffix, [PngCodec.Read(png)], options).Select(t => t.Id).ToArray();
            Console.Error.WriteLine($"hy_v4_flash sparse {image} ({(huggingFace ? "HF" : "GGUF")}, {(gpu ? "GPU" : "CPU")}, {maxBatchTokens} rows per pass) greedy: {string.Join(' ', ids)}");
            Assert.Equal(expected, ids);
        }
        finally
        {
            if (Directory.Exists(copy))
            {
                Directory.Delete(copy, recursive: true);
            }

            File.Delete(copy + ".gguf");
        }
    }

    private static readonly Lazy<string> s_sparseGguf = new(() =>
    {
        // One copy per process (written next to a unique name, then moved into place).
        string path = Path.Combine(Path.GetTempPath(), $"sl-hyv4-flash-vl-top8-{Environment.ProcessId}.gguf");
        string partial = path + "." + Guid.NewGuid().ToString("N");
        File.WriteAllBytes(partial, WithU32(File.ReadAllBytes(Gguf), "hy_v4_flash.attention.indexer.top_k", 64, 8));
        File.Move(partial, path, overwrite: true);
        AppDomain.CurrentDomain.ProcessExit += (_, _) =>
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        };
        return path;
    });

    /// <summary>The tiny VL GGUF with an indexer budget of 8 tokens (a temporary copy), or its usual path (missing) when it is not available.</summary>
    internal static string SparseGguf() => File.Exists(Gguf) ? s_sparseGguf.Value : Gguf;

    // Replaces the value of the u32 metadata key "hy_v4_flash.attention.sliding_window" (GGUF: key bytes, u32 type 4, value).
    private static byte[] WithSlidingWindow(byte[] file, uint from, uint to) => WithU32(file, "hy_v4_flash.attention.sliding_window", from, to);

    // Replaces the value of a u32 metadata key (GGUF: key bytes, u32 type 4, value).
    private static byte[] WithU32(byte[] file, string name, uint from, uint to)
    {
        var key = System.Text.Encoding.UTF8.GetBytes(name);
        Span<byte> entry = stackalloc byte[key.Length + 8];
        key.CopyTo(entry);
        BinaryPrimitives.WriteUInt32LittleEndian(entry[key.Length..], 4);
        BinaryPrimitives.WriteUInt32LittleEndian(entry[(key.Length + 4)..], from);
        int at = file.AsSpan().IndexOf(entry);
        Assert.True(at >= 0, $"no {name} entry");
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

        var embeddings = vision.EncodeToArray(pre);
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
            Assert.Equal(ggufVision.EncodeToArray(ggufVision.Preprocess(input)), embeddings);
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
            .Generate(Prompt, [input], new TextGenerationOptions { MaxTokens = 16, Sampling = SamplingOptions.Greedy, StopAtEog = false })
            .Select(t => t.Id).ToArray();
        Console.Error.WriteLine($"hy_v4_flash {image} ({(huggingFace ? "HF" : "GGUF")}, {(gpu ? "GPU" : "CPU")}) greedy: {string.Join(' ', ids)}");
        Assert.Equal(s_ids[image], ids);
    }

    private static LlmModel Load(DeviceSlot slot, bool huggingFace)
    {
        var options = new LlmLoadOptions { ModelPath = huggingFace ? Dir : Gguf, Devices = [slot], ContextLength = 256, KvCacheType = Sharplight.Tensors.DataType.F32 };
        if (!huggingFace)
        {
            options.Auxiliary[AuxiliaryRoles.Mmproj] = Mmproj;
        }

        return new LlmModel(TaskModel.Load(TestHost.Loader, options));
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
