namespace Sharplight.ImageCodecs.Tests;

/// <summary>
/// Decodes every fixture in <c>Fixtures/&lt;format&gt;/</c> and compares it exactly with Pillow's decode of the same file, stored next to
/// it as a lossless PNG of the same name (written by <c>tools/gen-jpeg-tests.py</c> and <c>tools/gen-webp-tests.py</c>; Pillow wraps
/// libjpeg-turbo and libwebp, as Skia does, #2296).
/// </summary>
public sealed class PillowFixtureTests
{
    public static TheoryData<string> Jpeg => Fixtures("jpeg");

    public static TheoryData<string> WebP => Fixtures("webp");

    [Theory]
    [MemberData(nameof(Jpeg))]
    public void Jpeg_MatchesPillow(string file) => Check(file);

    [Theory]
    [MemberData(nameof(WebP))]
    public void WebP_MatchesPillow(string file) => Check(file);

    private static void Check(string file)
    {
        string path = Path.Combine(AppContext.BaseDirectory, "Fixtures", file);
        var reference = ImageCodec.DecodeSamples(File.ReadAllBytes(Path.ChangeExtension(path, ".png")));
        var format = reference.Channels == 1 ? ImagePixelFormat.Grayscale : ImagePixelFormat.Rgb;
        var actual = ImageCodec.DecodeSamples(File.ReadAllBytes(path), format);

        Assert.Equal((reference.Width, reference.Height, reference.Channels), (actual.Width, actual.Height, actual.Channels));
        int mismatches = 0;
        int largest = 0;
        for (int i = 0; i < reference.Pixels.Length; i++)
        {
            int difference = Math.Abs(reference.Pixels.Span[i] - actual.Pixels.Span[i]);
            mismatches += difference == 0 ? 0 : 1;
            largest = Math.Max(largest, difference);
        }

        Assert.True(mismatches == 0, $"{mismatches} of {reference.Pixels.Length} samples differ from Pillow (largest difference {largest})");
    }

    private static TheoryData<string> Fixtures(string format)
    {
        string folder = Path.Combine(AppContext.BaseDirectory, "Fixtures", format);
        var data = new TheoryData<string>();
        if (!Directory.Exists(folder))
        {
            return data;
        }

        foreach (string file in Directory.GetFiles(folder).Where(f => !f.EndsWith(".png", StringComparison.Ordinal)).Order(StringComparer.Ordinal))
        {
            data.Add(Path.Combine(format, Path.GetFileName(file)));
        }

        return data;
    }
}
