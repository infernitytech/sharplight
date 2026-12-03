using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Options;
using Sharplight.AspNetCore;

namespace Sharplight.Serving.Tests;

/// <summary>The ASP.NET Core service registrations (#363): idempotent <c>AddSharplightServer</c>, speech registrations with default names and <c>configure</c>.</summary>
public sealed class ServerRegistrationTests
{
    [Fact]
    public void AddSharplightServer_twice_registers_one_context_and_one_engine_lifetime()
    {
        var services = new ServiceCollection()
            .AddSharplightServer(o => o.ServeHostModels = true)
            .AddSharplightServer(o => o.UnknownModelFallsBackToDefault = true);
        Assert.Single(services, d => d.ServiceType == typeof(SharplightServerContext));
        Assert.Single(services, d => d.ServiceType == typeof(IHostedService));
        using var provider = services.BuildServiceProvider();
        var options = provider.GetRequiredService<IOptions<SharplightServerOptions>>().Value;
        Assert.True(options.ServeHostModels);
        Assert.True(options.UnknownModelFallsBackToDefault);
    }

    [Fact]
    public void Speech_registrations_default_to_the_model_name_and_apply_configure()
    {
        using var recognizer = new FakeSpeechRecognizer();
        using var synthesizer = new FakeSpeechSynthesizer();
        var services = new ServiceCollection()
            .AddSharplightSpeechRecognizer(recognizer, configure: m => m.MaxRequestBodyBytes = 1234)
            .AddSharplightSpeechSynthesizer(synthesizer);
        using var provider = services.BuildServiceProvider();
        var models = provider.GetRequiredService<AudioApiOptions>();
        Assert.Same(recognizer, models.Recognizers["fake-whisper"]);
        Assert.Same(synthesizer, models.Synthesizers["fake-tts"]);
        Assert.Equal("fake-whisper", models.DefaultRecognizer);
        Assert.Equal("fake-tts", models.DefaultSynthesizer);
        Assert.Equal(1234, models.MaxRequestBodyBytes);
    }
}
