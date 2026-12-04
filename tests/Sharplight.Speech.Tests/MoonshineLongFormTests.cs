using Sharplight.Audio;
using Sharplight.Runtime;
using Sharplight.Tasks;
using Xunit;

namespace Sharplight.Speech.Tests;

/// <summary>
/// Moonshine (no timestamp tokens, no chunking in its metadata) on a recording longer than its 30 s window (#1461): the recognizer chunks it at the
/// encoder's window with a 1 s overlap (<see cref="WaveformChunking.ForWindow"/>) instead of cutting hard windows. LibriSpeech (29.4 s) followed by
/// jfk.wav (11 s) on the CPU with moonshine-tiny, against the transcripts of the parts.
/// </summary>
public sealed class MoonshineLongFormTests
{
    /// <summary>The splice's text has the parts' words and no glued words.</summary>
    [Fact]
    public async Task Window_chunking_keeps_every_word_once()
    {
        string path = SpeechEnvironment.HuggingFace("moonshine-tiny");
        if (!SpeechEnvironment.Available(path, "cpu") || !File.Exists(SpeechEnvironment.Audio(SpeechEnvironment.LibriSpeechName)))
        {
            Assert.Skip($"{path} or the LibriSpeech recording is missing.");
        }

        var ct = TestContext.Current.CancellationToken;
        using var model = TaskModel.Load(TestHost.Loader, new TaskLoadOptions { ModelPath = path, Devices = [new DeviceSlot { Device = SpeechEnvironment.Device("cpu")! }] }, ct);
        var libri = WavFile.Read(SpeechEnvironment.Audio(SpeechEnvironment.LibriSpeechName)).ConvertTo(16000, 1).Samples.ToArray();
        var jfk = WavFile.Read(SpeechEnvironment.Jfk).ConvertTo(16000, 1).Samples.ToArray();
        using var recognizer = new EncoderDecoderSpeechRecognizer(model);
        Assert.Null(recognizer.Chunking);
        string reference = (await recognizer.TranscribeAsync(new AudioBuffer(libri, 16000), cancellationToken: ct)).Text + " "
            + (await recognizer.TranscribeAsync(new AudioBuffer(jfk, 16000), cancellationToken: ct)).Text;
        var result = await recognizer.TranscribeAsync(new AudioBuffer((float[])[.. libri, .. jfk], 16000), cancellationToken: ct);
        int errors = CanaryLongFormTests.WordErrors(reference, result.Text);
        TestContext.Current.TestOutputHelper?.WriteLine($"reference: {reference}\nmerged ({errors} word errors, {result.Segments.Count} segments): {result.Text}");
        Assert.Equal(2, result.Segments.Count);
        Assert.DoesNotMatch(CanaryLongFormTests.Glued(), result.Text);
        Assert.True(errors <= 2, $"{errors} word errors: {result.Text}");
    }
}
