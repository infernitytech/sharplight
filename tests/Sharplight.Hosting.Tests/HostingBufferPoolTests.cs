using Microsoft.Extensions.DependencyInjection;

namespace Sharplight.Hosting.Tests;

/// <summary>
/// The pool hosting registers (#1517, docs/api/buffers.md): <see cref="BufferPool.Shared"/> by default, a clearing <see cref="ArrayBufferPool"/> with
/// <c>clearBuffersOnReturn</c>, an application's own registration kept; hosted models (<see cref="Tasks.TaskLoadOptions.BufferPool"/>) and the
/// audio file encoders rent from it.
/// </summary>
public sealed class HostingBufferPoolTests
{
    [Fact]
    public void Hosting_registers_the_shared_pool_by_default()
    {
        var services = new ServiceCollection();
        services.AddSharplightHosting(_ => { });
        using var provider = services.BuildServiceProvider();
        Assert.Same(BufferPool.Shared, provider.GetRequiredService<BufferPool>());
    }

    [Fact]
    public void ClearBuffersOnReturn_registers_a_clearing_pool_that_the_encoders_use()
    {
        var options = ModelHostingJson.Parse("""{ "clearBuffersOnReturn": true }""");
        Assert.True(options.ClearBuffersOnReturn);
        var services = new ServiceCollection();
        services.AddSharplightHosting(o => o.ClearBuffersOnReturn = options.ClearBuffersOnReturn);
        services.AddWavAudioCodecs();
        using var provider = services.BuildServiceProvider();
        var pool = Assert.IsType<ArrayBufferPool>(provider.GetRequiredService<BufferPool>());
        Assert.True(pool.ClearOnReturn);

        // A returned array comes back wiped.
        using (var buffer = pool.Rent<byte>(4096))
        {
            buffer.Span.Fill(0xAB);
        }

        using (var again = pool.Rent<byte>(4096))
        {
            Assert.DoesNotContain((byte)0xAB, again.Span.ToArray());
        }

        // The WAV encoder rents its files from the registered pool.
        using var wav = provider.GetRequiredService<Sharplight.Audio.IAudioFileEncoder>().Encode(new Sharplight.Audio.AudioBuffer(new float[100], 8000));
        Assert.Equal(244, wav.Length);
    }

    [Fact]
    public void An_application_pool_wins()
    {
        var own = new ArrayBufferPool();
        var services = new ServiceCollection();
        services.AddSingleton<BufferPool>(own);
        services.AddSharplightHosting(o => o.ClearBuffersOnReturn = true);
        using var provider = services.BuildServiceProvider();
        Assert.Same(own, provider.GetRequiredService<BufferPool>());
    }
}
