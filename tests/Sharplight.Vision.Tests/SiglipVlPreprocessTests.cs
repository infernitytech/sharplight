using System.Text.Json;
using Sharplight.Llm;
using Sharplight.Tasks;

namespace Sharplight.Vision.Tests;

/// <summary>
/// Image preprocessing of the Gemma 3 (fixed square, bilinear) and Idefics3 / SmolVLM (longest-edge and tile-multiple Lanczos resizes, tile grid
/// and overview) towers against transformers' PIL image processors on synthetic 8-bit images (reference_preprocess.json next to the tiny checkpoints of
/// mk_tiny_siglip_vl.py, written by siglip_vl_preprocess_reference.py; the tower inputs come from the converted mmproj files), and LFM2-VL's
/// (smart resize within 64..256 tokens, or the tile grid closest to the aspect ratio plus the thumbnail; bicubic) against its torchvision processor:
/// LiquidAI/LFM2-VL-450M with the published F16 text GGUF and an mmproj converted by llama.cpp HEAD (the published one predates the tiling and
/// resize keys), and the same checkpoint read from its safetensors (<c>hf:</c> cases: the tiling keys from preprocessor_config.json). InternVL's dynamic
/// tiling (the grid of 1..12 tiles closest to the aspect ratio, bicubic, then the thumbnail) against GotOcr2ImageProcessorPil with crop_to_patches.
/// MiniCPM-V 4.6's llava-uhd slicing (the overview, then the slice grid by log aspect ratio; bicubic) against MiniCPMV4_6ImageProcessorPil on the tiny
/// checkpoint of mk_tiny_minicpmv.py (128-pixel slices, at most 9). LFM3-VL's smart resize (within the file's 64..16384 image tokens, bicubic) against
/// the remote-code torchvision Lfm3VlImageProcessor of LiquidAI/LFM3-VL-2B, with the published F16 GGUF and mmproj. Llama 4's tiling (the best-fit canvas of
/// at most 16 tiles, bilinear, black padding, then the global view; bfloat16 normalization) against the torchvision Llama4ImageProcessor on the tiny
/// checkpoint of mk_tiny_llama4_vl.py (56-pixel tiles).
/// </summary>
public class SiglipVlPreprocessTests
{
    private static readonly string Home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);

    [Theory]
    [InlineData("tiny-random-gemma3-vl")]
    [InlineData("tiny-random-idefics3")]
    [InlineData("tiny-random-internvl")]
    [InlineData("hf:tiny-random-internvl")]
    [InlineData("tiny-random-minicpmv4_6")]
    [InlineData("tiny-random-llama4-vl")]
    [InlineData("LFM2-VL-450M")]
    [InlineData("hf:LFM2-VL-450M")]
    [InlineData("LFM3-VL-2B")]
    public void Preprocessing_matches_transformers(string name)
    {
        bool safetensors = name.StartsWith("hf:", StringComparison.Ordinal);
        name = safetensors ? name["hf:".Length..] : name;
        string refPath = Path.Combine(Home, "models/hf", name, "reference_preprocess.json");
        bool real = !name.StartsWith("tiny-", StringComparison.Ordinal);
        string gguf = real ? Path.Combine(Home, "models/gguf", name, $"{name}-F16.gguf") : Path.Combine(Home, "models/gguf", $"{name}-f32.gguf");
        string mmproj = real ? Path.Combine(Home, "models/gguf", name, $"mmproj-{name}-F16-head.gguf") : Path.Combine(Home, "models/gguf", $"mmproj-{name}-f32.gguf");
        if (real && !File.Exists(mmproj))
        {
            // Releases whose published mmproj already has the current keys (LFM3-VL).
            mmproj = Path.Combine(Home, "models/gguf", name, $"mmproj-{name}-F16.gguf");
        }

        string hf = Path.Combine(Home, "models/hf", name);
        Assert.SkipUnless(File.Exists(refPath) && (safetensors ? File.Exists(Path.Combine(hf, "model.safetensors")) : File.Exists(gguf) && File.Exists(mmproj)),
            $"{name}: reference_preprocess.json, the checkpoint or mmproj not available");
        using var model = safetensors
            ? new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = hf, Devices = [Env.Cpu()], ContextLength = 64 }, cancellationToken: TestContext.Current.CancellationToken))
            : new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions { ModelPath = gguf, Devices = [Env.Cpu()], ContextLength = 64, Auxiliary = { [AuxiliaryRoles.Mmproj] = mmproj } }, cancellationToken: TestContext.Current.CancellationToken));
        using var vision = model.CreateVisionEncoder();
        var pre = vision.Preprocessor;
        using var doc = JsonDocument.Parse(File.ReadAllBytes(refPath));
        foreach (var c in doc.RootElement.GetProperty("cases").EnumerateArray())
        {
            int width = c.GetProperty("width").GetInt32();
            int height = c.GetProperty("height").GetInt32();
            var rgb = new byte[3 * width * height];
            for (int y = 0; y < height; y++)
            {
                for (int x = 0; x < width; x++)
                {
                    for (int ch = 0; ch < 3; ch++)
                    {
                        rgb[(y * width + x) * 3 + ch] = (byte)((7 * x + 3 * y + 50 * ch + x * y % 31) % 256);
                    }
                }
            }

            var ours = pre.Process(new RgbImage(width, height, rgb));
            var pixels = c.GetProperty("pixels").EnumerateArray().Select(e => e.GetSingle()).ToArray();
            int side = pre.Parameters.TileSize > 0 ? pre.Parameters.TileSize : pre.Parameters.ImageSize;
            int plane = side * side;
            // Square views of the fixed or tile size (none for towers whose views have their own size).
            var views = plane == 0 ? [] : Enumerable.Range(0, pixels.Length / (3 * plane)).Select(v => Interleave(pixels, v * 3 * plane, side, side)).ToList();
            PreprocessedImage expected;
            if (c.TryGetProperty("resized", out var resized))
            {
                // LFM3-VL: one smart-resized view of its own size.
                int rw = resized[0].GetInt32();
                int rh = resized[1].GetInt32();
                Assert.Equal((rw, rh), (ours.Width, ours.Height));
                expected = pre.Patchify(Interleave(pixels, 0, rw, rh), rw, rh);
            }
            else if (c.TryGetProperty("views", out var viewSizes))
            {
                // LFM2-VL: views of their own sizes; one view is an untiled image (the processor reports a 1 × 1 grid).
                var sized = new List<(float[], int, int)>();
                int offset = 0;
                foreach (var v in viewSizes.EnumerateArray())
                {
                    int vw = v[0].GetInt32();
                    int vh = v[1].GetInt32();
                    sized.Add((Interleave(pixels, offset, vw, vh), vw, vh));
                    offset += 3 * vw * vh;
                }

                int columns = sized.Count > 1 ? c.GetProperty("cols").GetInt32() : 0;
                int tileRows = sized.Count > 1 ? c.GetProperty("rows").GetInt32() : 0;
                Assert.Equal(columns, ours.TileColumns);
                Assert.Equal(tileRows, ours.TileRows);
                Assert.Equal(sized.Count, ours.WindowSpans.Where((_, i) => i % 2 == 0).Distinct().Count());
                expected = pre.PatchifyViews(sized, columns, tileRows);
            }
            else if (c.TryGetProperty("rows", out var rows))
            {
                int columns = c.GetProperty("cols").GetInt32();
                Assert.Equal(columns, ours.TileColumns);
                Assert.Equal(rows.GetInt32(), ours.TileRows);
                expected = pre.PatchifyTiles(views[^1], views.Take(views.Count - 1).ToList(), columns, rows.GetInt32());
            }
            else
            {
                expected = pre.Patchify(Assert.Single(views), side, side);
            }

            var (maxAbs, _, rms) = Env.Compare(ours.Patches, expected.Patches);
            int viewCount = ours.WindowSpans.Where((_, i) => i % 2 == 0).Distinct().Count();
            Console.Error.WriteLine($"{name} {width}x{height}: {Math.Max(1, viewCount)} view(s), max |diff| {maxAbs:E2}, rms {rms:E2}");
            // One 8-bit step is 2/255 after the (x/255 - 0.5)/0.5 normalization (1/255/0.229 with InternVL's ImageNet std). Both passes round to
            // 8 bits like Pillow, and the PIL-referenced towers (gemma3, idefics3, internvl, minicpmv) run Pillow 11+'s pass order
            // (resize.pass_order pillow; with the horizontal-first order idefics3 150x380 was 10 steps off). All towers stay within two steps.
            Assert.True(maxAbs <= 3f * 2 / 255f, $"{name} {width}x{height}: pixels differ by {maxAbs}");
            Assert.True(rms < 5e-3, $"{name} {width}x{height}: pixel rms {rms}");
        }
    }

    // One channels-first view [3, height, width] at offset as interleaved RGB.
    private static float[] Interleave(float[] chw, int offset, int width, int height)
    {
        int plane = width * height;
        var v = new float[3 * plane];
        for (int c = 0; c < 3; c++)
        {
            for (int i = 0; i < plane; i++)
            {
                v[i * 3 + c] = chw[offset + c * plane + i];
            }
        }

        return v;
    }
}
