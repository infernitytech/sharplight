using Microsoft.Extensions.DependencyInjection;
using Sharplight.Hosting.Loaders;
using Sharplight.Imaging;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Vision;

namespace Sharplight.Hosting.Tests;

/// <summary>
/// #1055: hosted chat models decode image parts through the registered <c>IImageDecoder</c> (<c>services.AddImageCodecs()</c>), and Hosting itself
/// carries no codecs (no StbImageSharp, no Sharplight.ImageCodecs).
/// </summary>
public sealed class ChatImageDecoderTests
{
    [Fact]
    public void WithoutARegisteredDecoder_TheChatLayerDefaultIsUsed()
    {
        Assert.Null(ServiceOf(new ServiceCollection()).ImageDecoder);
    }

    [Fact]
    public void TheRegisteredDecoderDecodesImageParts()
    {
        var decode = ServiceOf(new ServiceCollection().AddImageCodecs()).ImageDecoder;
        Assert.NotNull(decode);
        var image = new RgbImage(2, 1, new byte[] { 1, 2, 3, 250, 251, 252 });
        var decoded = decode(new ImageData(PngCodec.Encode(image).ToArray(), "image/png", null));
        Assert.Equal((2, 1), (decoded.Width, decoded.Height));
        Assert.Equal(image.Rgb.ToArray(), decoded.Rgb.ToArray());
    }

    [Fact]
    public void HostingReferencesNoImageCodecs()
    {
        var references = typeof(ModelHostManager).Assembly.GetReferencedAssemblies().Select(name => name.Name).ToArray();
        Assert.DoesNotContain("StbImageSharp", references);
        Assert.DoesNotContain("Sharplight.ImageCodecs", references);
    }

    private static ModelServiceOptions ServiceOf(IServiceCollection services)
    {
        var options = ModelHostingJson.Parse("""{ "models": [ { "name": "a", "path": "/a.slm" } ] }""");
        var settings = HostedModelSettings.Resolve(options.Models[0], options.Defaults);
        var context = new HostedModelLoadContext(settings, new SharplightHostingOptions(), null!, services.BuildServiceProvider());
        return ChatModelLoaderFactory.CreateChatOptions(context).Service;
    }
}
