using Microsoft.Extensions.DependencyInjection;
using Sharplight.Hosting.Loaders;
using Sharplight.Llm.Serving.Chat;
using Sharplight.Video;

namespace Sharplight.Hosting.Tests;

/// <summary>
/// #1067: hosted chat models decode video files through the registered <see cref="IVideoDecoder"/> (<c>AddSharplightVideo()</c>, a
/// <see cref="ChatVideoDecoder"/> over it); without an available one only decoded frames are accepted, and Hosting carries no FFmpeg.
/// </summary>
public sealed class ChatVideoDecoderWiringTests
{
    [Fact]
    public void AnAvailableRegisteredDecoderDecodesVideoParts()
    {
        var services = new ServiceCollection().AddVideoCodecCatalogs();
        services.AddSingleton<IVideoDecoder>(new StubVideoDecoder(available: true));
        Assert.NotNull(ServiceOf(services).VideoDecoder);
    }

    [Fact]
    public void WithoutAnAvailableDecoder_OnlyDecodedFramesAreAccepted()
    {
        Assert.Null(ServiceOf(new ServiceCollection()).VideoDecoder);
        var services = new ServiceCollection().AddVideoCodecCatalogs();
        services.AddSingleton<IVideoDecoder>(new StubVideoDecoder(available: false));
        Assert.Null(ServiceOf(services).VideoDecoder);
    }

    [Fact]
    public void HostingReferencesNoVideoCodecs()
    {
        var references = typeof(ModelHostManager).Assembly.GetReferencedAssemblies().Select(name => name.Name).ToArray();
        Assert.DoesNotContain("Sharplight.Video", references);
        Assert.DoesNotContain("FFmpeg.AutoGen", references);
    }

    private static ModelServiceOptions ServiceOf(IServiceCollection services)
    {
        var options = ModelHostingJson.Parse("""{ "models": [ { "name": "a", "path": "/a.slm" } ] }""");
        var settings = HostedModelSettings.Resolve(options.Models[0], options.Defaults);
        var context = new HostedModelLoadContext(settings, new SharplightHostingOptions(), null!, services.BuildServiceProvider());
        return ChatModelLoaderFactory.CreateChatOptions(context).Service;
    }
}
