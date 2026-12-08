using Sharplight.Imaging;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Studio.Services.Runtime;

namespace Sharplight.Studio.Tests;

/// <summary>
/// Chat images decode with <c>Sharplight.ImageCodecs</c> (#2335, before: StbImageSharp, whose JPEG is up to ±2 off Pillow), so the model sees
/// the pixels the served API and the reference implementations feed it.
/// </summary>
public sealed class ChatImageDecodingTests
{
    private static byte[] Fixture(string name) => File.ReadAllBytes(Path.Combine(AppContext.BaseDirectory, "Fixtures", name));

    [Fact]
    public void AJpeg_DecodesToPillowsPixels()
    {
        using var expected = PngCodec.Decode(Fixture("baseline-420-37x23.png"));
        using var image = ChatRequestMapper.DecodeImage(new ImageData(Fixture("baseline-420-37x23.jpg"), "image/jpeg", null));
        Assert.Equal((37, 23), (image.Width, image.Height));
        Assert.Equal(expected.Rgb.ToArray(), image.Rgb.ToArray());
    }

    [Fact]
    public void AnImageWithoutInlineData_IsRefused()
        => Assert.Throws<ArgumentException>(() => ChatRequestMapper.DecodeImage(new ImageData(default, "image/png", "https://example.com/a.png")));
}
