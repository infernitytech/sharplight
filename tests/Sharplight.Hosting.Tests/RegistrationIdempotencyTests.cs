using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Options;
using Sharplight.Audio;
using Sharplight.Cpu;
using Sharplight.Import.Onnx;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Video;

namespace Sharplight.Hosting.Tests;

/// <summary>Provider, importer, audio and video registrations are idempotent and take <c>configure</c> callbacks (#363).</summary>
public sealed class RegistrationIdempotencyTests
{
    [Fact]
    public void AddCpuProvider_twice_registers_one_provider_with_the_configured_options()
    {
        var services = new ServiceCollection()
            .AddCpuProvider(o => o.Threads = 3)
            .AddCpuProvider();
        Assert.Single(services, d => d.ServiceType == typeof(IExecutionProvider));
        using var provider = services.BuildServiceProvider();
        Assert.IsType<CpuProvider>(Assert.Single(provider.GetServices<IExecutionProvider>()));
        Assert.Equal(3, provider.GetRequiredService<IOptions<CpuProviderOptions>>().Value.Threads);
    }

    [Fact]
    public void CpuProvider_rejects_a_non_positive_thread_count()
        => Assert.Throws<ArgumentOutOfRangeException>(() => new CpuProvider(new CpuProviderOptions { Threads = 0 }));

    [Fact]
    public void AddOnnxImporter_twice_registers_one_importer_with_the_configured_options()
    {
        var services = new ServiceCollection()
            .AddOnnxImporter(o => o.MaxUnrolledLoop = 7)
            .AddOnnxImporter();
        using var provider = services.BuildServiceProvider();
        Assert.Single(provider.GetServices<IModelImporter>(), i => i is OnnxImporter);
        Assert.Equal(7, provider.GetRequiredService<IOptions<OnnxImportOptions>>().Value.MaxUnrolledLoop);
    }

    [Fact]
    public void AddSharplightAudio_twice_registers_one_decoder_and_one_encoder()
    {
        var services = new ServiceCollection().AddSharplightAudio().AddSharplightAudio();
        Assert.Single(services, d => d.ServiceType == typeof(IAudioFileDecoder));
        Assert.Single(services, d => d.ServiceType == typeof(IAudioFileEncoder));
    }

    [Fact]
    public void AddSharplightVideo_twice_registers_the_encoders_once()
    {
        int once = new ServiceCollection().AddSharplightVideo().Count(d => d.ServiceType == typeof(IVideoEncoder));
        int twice = new ServiceCollection().AddSharplightVideo().AddSharplightVideo().Count(d => d.ServiceType == typeof(IVideoEncoder));
        Assert.Equal(once, twice);
    }
}
