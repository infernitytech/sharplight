using System.Runtime.CompilerServices;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Audio;
using Sharplight.Models;
using Sharplight.Speech;
using Sharplight.Tasks;
using Xunit;

namespace Sharplight.Core.Tests.Speech;

/// <summary>
/// <see cref="SpeechRecognitionOptions.VoiceActivity"/> with a detector attached by <see cref="SpeechRecognizerExtensions.WithVoiceActivityDetector"/> or taken
/// from the container (#1084).
/// </summary>
public sealed class VoiceActivityAttachmentTests
{
    private const int Rate = 16000;

    [Fact]
    public async Task An_attached_detector_presegments_and_keeps_the_recording_timeline()
    {
        using var inner = new WindowRecognizer();
        var detector = new FixedDetector([new SpeechSegment(Rate, 2 * Rate, Rate), new SpeechSegment(40 * Rate, 41 * Rate, Rate)]);
        using var recognizer = inner.WithVoiceActivityDetector(detector);
        var audio = new AudioBuffer(new float[45 * Rate], Rate);

        var result = await recognizer.TranscribeAsync(audio, new SpeechRecognitionOptions { VoiceActivity = new VoiceActivityDetectionOptions { Threshold = 0.7f } },
            TestContext.Current.CancellationToken);

        Assert.Equal(0.7f, detector.Options!.Threshold);
        Assert.Equal([TimeSpan.FromSeconds(1), TimeSpan.FromSeconds(40)], result.Segments.Select(s => s.Start));
        Assert.Equal([TimeSpan.FromSeconds(1), TimeSpan.FromSeconds(1)], inner.Windows);
        Assert.All(inner.Requests, request => Assert.Null(request!.VoiceActivity));
        Assert.Equal("w w", result.Text);
        Assert.Same(detector, recognizer.GetService(typeof(IVoiceActivityDetector)));

        inner.Windows.Clear();
        await recognizer.TranscribeAsync(audio, cancellationToken: TestContext.Current.CancellationToken);
        Assert.Equal([TimeSpan.FromSeconds(45)], inner.Windows);
        Assert.Equal(1, detector.Calls);
    }

    [Fact]
    public async Task Without_a_detector_in_the_container_the_request_fails()
    {
        using var inner = new WindowRecognizer();
        var audio = new AudioBuffer(new float[Rate], Rate);
        var options = new SpeechRecognitionOptions { VoiceActivity = new() };
        var empty = new ServiceCollection().BuildServiceProvider();
        await Assert.ThrowsAsync<InvalidOperationException>(async () =>
        {
            await foreach (var _ in VoiceActivityPresegmentation.TranscribeAsync(inner, empty, audio, options, TestContext.Current.CancellationToken))
            {
            }
        });

        var detector = new FixedDetector([new SpeechSegment(0, Rate / 2, Rate)]);
        var services = new ServiceCollection().AddSingleton<IVoiceActivityDetector>(detector).BuildServiceProvider();
        var segments = new List<TranscriptionSegment>();
        await foreach (var segment in VoiceActivityPresegmentation.TranscribeAsync(inner, services, audio, options, TestContext.Current.CancellationToken))
        {
            segments.Add(segment);
        }

        Assert.Single(segments);
        Assert.Equal(1, detector.Calls);
    }

    // Transcribes every window as one segment " w" over the whole window.
    private sealed class WindowRecognizer : ISpeechRecognizer
    {
        public List<TimeSpan> Windows { get; } = [];

        public List<SpeechRecognitionOptions?> Requests { get; } = [];

        public TaskClientMetadata Metadata { get; } = new(ModelKinds.SpeechRecognition, "windows", "fake");

        public int SampleRate => Rate;

        public object? GetService(Type serviceType, object? serviceKey = null) => null;

        public async Task<SpeechRecognitionResult> TranscribeAsync(AudioBuffer audio, SpeechRecognitionOptions? options = null, CancellationToken cancellationToken = default)
        {
            var segments = new List<TranscriptionSegment>();
            await foreach (var segment in TranscribeStreamingAsync(audio, options, cancellationToken))
            {
                segments.Add(segment);
            }

            return new SpeechRecognitionResult(string.Concat(segments.Select(s => s.Text)).Trim(), null, segments, audio.Duration);
        }

        public async IAsyncEnumerable<TranscriptionSegment> TranscribeStreamingAsync(AudioBuffer audio, SpeechRecognitionOptions? options = null,
            [EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            await Task.Yield();
            Windows.Add(audio.Duration);
            Requests.Add(options);
            yield return new TranscriptionSegment { Start = TimeSpan.Zero, End = audio.Duration, Text = " w" };
        }

        public void Dispose()
        {
        }
    }

    private sealed class FixedDetector(IReadOnlyList<SpeechSegment> segments) : IVoiceActivityDetector
    {
        public int Calls { get; private set; }

        public VoiceActivityDetectionOptions? Options { get; private set; }

        public TaskClientMetadata Metadata { get; } = new(ModelKinds.VoiceActivity, "fixed", "fake");

        public int SampleRate => Rate;

        public int FrameSamples => 512;

        public object? GetService(Type serviceType, object? serviceKey = null) => null;

        public IVoiceActivityStream CreateStream(int? sampleRate = null) => throw new NotSupportedException();

        public Task<PooledBuffer<float>> GetProbabilitiesAsync(AudioBuffer audio, CancellationToken cancellationToken = default)
            => Task.FromResult(PooledBuffer<float>.FromArray(new float[audio.FrameCount / FrameSamples]));

        public Task<IReadOnlyList<SpeechSegment>> DetectAsync(AudioBuffer audio, VoiceActivityDetectionOptions? options = null, CancellationToken cancellationToken = default)
        {
            Calls++;
            Options = options;
            return Task.FromResult(segments);
        }

        public void Dispose()
        {
        }
    }
}
