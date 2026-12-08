using Microsoft.Extensions.DependencyInjection;
using Sharplight.Audio;
using Sharplight.Models;
using Sharplight.Speech;
using Sharplight.Tasks;
using Sharplight.Tests;

namespace Sharplight.TextToSpeech.Tests;

/// <summary>
/// Synthesized audio goes back to the model's pool on Dispose (#1513, docs/api/buffers.md): Kokoro on the CPU with <see cref="CountingBufferPool"/>
/// as <see cref="TaskLoadOptions.BufferPool"/>, the whole utterance and every streamed chunk (each its own owner).
/// </summary>
public sealed class SynthesisPoolTests
{
    [Fact]
    public async Task Whole_and_streamed_audio_go_back_to_the_models_pool()
    {
        TtsModels.Require(Path.Combine(TtsModels.Kokoro, "kokoro-v1_0.pth"));
        var pool = new CountingBufferPool();
        using var model = TaskModel.Load(TtsModels.Services.GetRequiredService<ModelLoader>(),
            new TaskLoadOptions { ModelPath = TtsModels.Kokoro, Devices = [TtsModels.Open(false)], BufferPool = pool }, TestContext.Current.CancellationToken);
        using var synthesizer = TtsModels.Synthesizer(model);
        var options = new SpeechSynthesisOptions { Voice = SpeechVoice.Named("af_heart") };
        int before = pool.Outstanding;

        using (var result = await synthesizer.SynthesizeAsync("Hello there.", options, TestContext.Current.CancellationToken))
        {
            Assert.True(result.Audio.IsPooled);
            Assert.True(result.Audio.FrameCount > 0);
        }

        Assert.Equal(before, pool.Outstanding);

        var chunks = new List<AudioBuffer>();
        long allocated = GC.GetTotalAllocatedBytes(precise: true);
        await foreach (var chunk in synthesizer.SynthesizeStreamingAsync("Hello there. How are you today?", options, TestContext.Current.CancellationToken))
        {
            Assert.True(chunk.IsPooled);
            chunks.Add(chunk);
        }

        allocated = GC.GetTotalAllocatedBytes(precise: true) - allocated;
        Assert.True(chunks.Count >= 2, $"{chunks.Count} chunks");
        Assert.Equal(before + chunks.Count, pool.Outstanding);
        long samples = chunks.Sum(c => (long)c.Samples.Length);
        TestContext.Current.SendDiagnosticMessage($"Kokoro cpu streaming: {chunks.Count} chunks, {samples} samples ({samples * 4} B pooled), "
            + $"{allocated / chunks.Count} B allocated per chunk on all threads (model compute included)");
        foreach (var chunk in chunks)
        {
            chunk.Dispose();
        }

        Assert.Equal(before, pool.Outstanding);
    }
}
