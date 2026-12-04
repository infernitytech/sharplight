using Sharplight.Llm;
using Sharplight.Tasks;
using Sharplight.Tests;

namespace Sharplight.Vision.Tests;

/// <summary>
/// <see cref="VisionEncoder.Encode(RgbImage)"/> returns an owner (#1512, docs/api/buffers.md): the rows are rented from the model's pool
/// (<see cref="TaskLoadOptions.BufferPool"/>) and go back to it when the caller disposes them.
/// </summary>
public class VisionEncoderBufferTests
{
    private static RgbImage Image(int w, int h)
    {
        var rgb = new byte[w * h * 3];
        for (int i = 0; i < rgb.Length; i++)
        {
            rgb[i] = (byte)(i * 37 % 251);
        }

        return new RgbImage(w, h, rgb);
    }

    [Fact]
    public void Encoded_rows_go_back_to_the_pool_on_dispose()
    {
        var def = Tiny.Build(visionInPrimary: true, visionAuxiliary: false);
        var pool = new CountingBufferPool();
        using var encoder = VisionEncoder.Create(def, [Env.Cpu()], limits: new ImageTokenLimits(null, 64), pool: pool,
            cancellationToken: TestContext.Current.CancellationToken);
        Assert.Same(pool, encoder.BufferPool);
        var image = Image(96, 64);
        float[] expected = encoder.EncodeToArray(image);
        using (var rows = encoder.Encode(image))
        {
            Assert.Equal(1, pool.Outstanding);
            Assert.Equal(expected.Length, rows.Length);
            Assert.Equal(expected, rows.Span.ToArray());
        }

        Assert.Equal(0, pool.Outstanding);
        Assert.Equal(1, pool.Returned);
    }

    [Fact]
    public void A_models_buffer_pool_reaches_its_vision_encoder()
    {
        string models = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "models/gguf");
        string gguf = Path.Combine(models, "tiny-random-gemma3-vl-f32.gguf");
        string mmproj = Path.Combine(models, "mmproj-tiny-random-gemma3-vl-f32.gguf");
        Assert.SkipUnless(File.Exists(gguf) && File.Exists(mmproj), "tiny-random-gemma3-vl GGUF or mmproj not available");
        var pool = new CountingBufferPool();
        using var model = new LlmModel(TaskModel.Load(TestHost.Loader, new LlmLoadOptions
        {
            ModelPath = gguf, Auxiliary = { [AuxiliaryRoles.Mmproj] = mmproj }, Devices = [Env.Cpu()], ContextLength = 256,
            ImageTokens = new ImageTokenLimits(null, 128), BufferPool = pool,
        }, cancellationToken: TestContext.Current.CancellationToken));
        using var vision = model.CreateVisionEncoder();
        Assert.Same(pool, vision.BufferPool);
        var rows = vision.Encode(Image(64, 64));
        Assert.Equal(1, pool.Outstanding);
        Assert.Equal(0, rows.Length % vision.EmbeddingSize);
        rows.Dispose();
        rows.Dispose();   // idempotent: no double return
        Assert.Equal(0, pool.Outstanding);
    }
}
