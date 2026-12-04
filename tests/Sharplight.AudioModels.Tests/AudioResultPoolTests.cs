using Microsoft.Extensions.DependencyInjection;
using Sharplight.Audio;
using Sharplight.Models;
using Sharplight.Tasks;
using Sharplight.Tests;

namespace Sharplight.AudioModels.Tests;

/// <summary>
/// Audio results go back to the model's pool on Dispose (#1513, docs/api/buffers.md): codec codes and decoded audio (EnCodec), audio and text
/// embeddings (CLAP) and separated stems (HTDemucs), each with <see cref="CountingBufferPool"/> as <see cref="TaskLoadOptions.BufferPool"/>.
/// </summary>
public sealed class AudioResultPoolTests
{
    private static TaskModel Load(string name, BufferPool pool)
        => TaskModel.Load(AudioModels.Services.GetRequiredService<ModelLoader>(),
            new TaskLoadOptions { ModelPath = AudioModels.Model(name), Devices = [AudioModels.Open(false)], BufferPool = pool }, TestContext.Current.CancellationToken);

    [Fact]
    public async Task Codec_codes_and_decoded_audio_go_back_to_the_models_pool()
    {
        AudioModels.Require(AudioModels.Model("encodec_24khz"), AudioModels.Reference("encodec_in.f32"));
        var pool = new CountingBufferPool();
        using var model = Load("encodec_24khz", pool);
        using var codec = AudioModels.Client<IAudioCodec>(model);
        var input = new AudioBuffer(AudioModels.Floats("encodec_in.f32"), 24000);
        int before = pool.Outstanding;

        var codes = await codec.EncodeAsync(input, new AudioCodecOptions { Codebooks = 8 }, TestContext.Current.CancellationToken);
        Assert.True(pool.Outstanding > before, "the codes are not pooled");
        var audio = await codec.DecodeAsync(codes, TestContext.Current.CancellationToken);
        Assert.True(audio.IsPooled);
        Assert.True(audio.FrameCount > 0);
        codes.Dispose();
        audio.Dispose();
        Assert.Equal(before, pool.Outstanding);
        Assert.Throws<ObjectDisposedException>(() => audio.Samples);
    }

    [Fact]
    public async Task Embeddings_go_back_to_the_models_pool()
    {
        AudioModels.Require(AudioModels.Model("clap-htsat-unfused"), AudioModels.Reference("clap_in.f32"));
        var pool = new CountingBufferPool();
        using var model = Load("clap-htsat-unfused", pool);
        using var embedder = AudioModels.Client<IAudioEmbedder>(model);
        int before = pool.Outstanding;

        using (var audio = await embedder.EmbedAudioAsync(new AudioBuffer(AudioModels.Floats("clap_in.f32"), 48000), new AudioEmbeddingOptions(), TestContext.Current.CancellationToken))
        {
            using var text = await embedder.EmbedTextAsync("a dog barking", new AudioEmbeddingOptions(), TestContext.Current.CancellationToken);
            Assert.Equal(embedder.Dimensions, audio.Embedding.Length);
            Assert.Equal(embedder.Dimensions, text.Embedding.Length);
            Assert.Equal(before + 2, pool.Outstanding);
        }

        Assert.Equal(before, pool.Outstanding);
    }

    [Fact]
    public async Task Separated_stems_go_back_to_the_models_pool()
    {
        AudioModels.Require(AudioModels.Model("htdemucs"));
        var pool = new CountingBufferPool();
        using var model = Load("htdemucs", pool);
        using var separator = AudioModels.Client<IAudioSeparator>(model);
        var mixture = new AudioBuffer(new float[separator.SampleRate * 2], separator.SampleRate, 2);
        int before = pool.Outstanding;

        var stems = await separator.SeparateAsync(mixture, cancellationToken: TestContext.Current.CancellationToken);
        Assert.NotEmpty(stems);
        Assert.All(stems, stem => Assert.True(stem.Audio.IsPooled, stem.Name));
        Assert.Equal(before + stems.Count, pool.Outstanding);
        foreach (var stem in stems)
        {
            stem.Dispose();
        }

        Assert.Equal(before, pool.Outstanding);
    }
}
