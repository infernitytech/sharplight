using Microsoft.Extensions.DependencyInjection;
using Sharplight.Audio;
using Sharplight.Models;
using Sharplight.Speech;
using Sharplight.Tasks;
using Xunit;

namespace Sharplight.Core.Tests.Tasks;

/// <summary>Task clients prepared at load (#1463, #1468): <see cref="TaskClientProvider.CreateAsync{TClient}"/> and <see cref="ITaskClient.PrepareAsync"/>.</summary>
public class TaskClientWarmUpTests
{
    [Fact]
    public async Task CreateAsyncWarmsASpeechRecognizerUpWithASecondOfSilence()
    {
        using var services = Services();
        using var model = TaskClientProviderTests.Model(ModelKinds.SpeechRecognition, "plain");

        using var client = await services.GetRequiredService<TaskClientProvider>().CreateAsync<ISpeechRecognizer>(model, TestContext.Current.CancellationToken);

        var recognizer = (RecordingRecognizer)client;
        var audio = Assert.Single(recognizer.Requests);
        Assert.Equal(recognizer.SampleRate, audio.SampleRate);
        Assert.Equal(1, audio.Channels);
        Assert.Equal(TimeSpan.FromSeconds(1), audio.Duration);
        Assert.All(audio.Samples.ToArray(), sample => Assert.Equal(0f, sample));
    }

    [Fact]
    public async Task WarmUpOffLeavesTheWorkToTheFirstRequest()
    {
        using var services = Services();
        using var model = TaskClientProviderTests.ModelWith(new TaskLoadOptions { WarmUp = false }, ModelKinds.SpeechRecognition, "plain");
        var provider = services.GetRequiredService<TaskClientProvider>();

        using var created = await provider.CreateAsync<ISpeechRecognizer>(model, TestContext.Current.CancellationToken);
        await TaskClientProvider.PrepareAsync(created, model, TestContext.Current.CancellationToken);

        Assert.Empty(((RecordingRecognizer)created).Requests);
        // Create never prepares, whatever the option says.
        using var warm = TaskClientProviderTests.Model(ModelKinds.SpeechRecognition, "plain");
        using var plain = provider.Create<ISpeechRecognizer>(warm);
        Assert.Empty(((RecordingRecognizer)plain).Requests);
    }

    [Fact]
    public async Task ClientsWithoutPreparationAreCreatedAsBefore()
    {
        using var services = new ServiceCollection()
            .AddSharplightTasks()
            .AddTaskClientDelegate<ITaskClient>("depth-estimation", m => new PlainClient(m))
            .BuildServiceProvider();
        using var model = TaskClientProviderTests.Model("depth-estimation", "dpt");

        using var client = await services.GetRequiredService<TaskClientProvider>().CreateAsync<ITaskClient>(model, TestContext.Current.CancellationToken);

        Assert.IsType<PlainClient>(client);
    }

    [Fact]
    public async Task VoiceActivityWrapperForwardsThePreparation()
    {
        using var model = TaskClientProviderTests.Model(ModelKinds.SpeechRecognition, "plain");
        var inner = new PreparingRecognizer(model);
        using ISpeechRecognizer wrapped = inner.WithVoiceActivityDetector(new SilentDetector());

        await wrapped.PrepareAsync(TestContext.Current.CancellationToken);

        Assert.Equal(1, inner.Preparations);
        Assert.Empty(inner.Requests);
    }

    [Fact]
    public async Task VoiceActivityWrapperPreparesTheDetectorToo()
    {
        using var model = TaskClientProviderTests.Model(ModelKinds.SpeechRecognition, "plain");
        var detector = new SilentDetector();
        using ISpeechRecognizer wrapped = new PreparingRecognizer(model).WithVoiceActivityDetector(detector);

        await wrapped.PrepareAsync(TestContext.Current.CancellationToken);

        var audio = Assert.Single(detector.Requests);
        Assert.Equal(detector.SampleRate, audio.FrameCount);
    }

    [Fact]
    public async Task VoiceActivityDetectorWarmsUpWithASecondOfSilence()
    {
        var detector = new SilentDetector();

        await ((ITaskClient)detector).PrepareAsync(TestContext.Current.CancellationToken);

        var audio = Assert.Single(detector.Requests);
        Assert.Equal(detector.SampleRate, audio.SampleRate);
        Assert.Equal(1, audio.Channels);
        Assert.Equal(TimeSpan.FromSeconds(1), audio.Duration);
        Assert.All(audio.Samples.ToArray(), sample => Assert.Equal(0f, sample));
    }

    [Fact]
    public async Task CreateAsyncWarmsASpeechSynthesizerUpWithAShortText()
    {
        using var services = new ServiceCollection()
            .AddSharplightTasks()
            .AddTaskClientDelegate<ISpeechSynthesizer>(ModelKinds.SpeechSynthesis, m => new RecordingSynthesizer(m, needsVoice: false))
            .BuildServiceProvider();
        using var model = TaskClientProviderTests.Model(ModelKinds.SpeechSynthesis, "plain");

        using var client = await services.GetRequiredService<TaskClientProvider>().CreateAsync<ISpeechSynthesizer>(model, TestContext.Current.CancellationToken);

        var request = Assert.Single(((RecordingSynthesizer)client).Requests);
        Assert.False(string.IsNullOrWhiteSpace(request.Text));
        Assert.Null(request.Options);
    }

    [Fact]
    public async Task ASynthesizerThatNeedsAVoiceIsCreatedUnprepared()
    {
        using var services = new ServiceCollection()
            .AddSharplightTasks()
            .AddTaskClientDelegate<ISpeechSynthesizer>(ModelKinds.SpeechSynthesis, m => new RecordingSynthesizer(m, needsVoice: true))
            .BuildServiceProvider();
        using var model = TaskClientProviderTests.Model(ModelKinds.SpeechSynthesis, "cloning");

        using var client = await services.GetRequiredService<TaskClientProvider>().CreateAsync<ISpeechSynthesizer>(model, TestContext.Current.CancellationToken);

        Assert.Single(((RecordingSynthesizer)client).Requests);
    }

    [Fact]
    public async Task ACancelledSynthesizerWarmUpThrows()
    {
        using var model = TaskClientProviderTests.Model(ModelKinds.SpeechSynthesis, "cloning");
        using ISpeechSynthesizer synthesizer = new RecordingSynthesizer(model, needsVoice: true);
        using var cancelled = new CancellationTokenSource();
        await cancelled.CancelAsync();

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => synthesizer.PrepareAsync(cancelled.Token));
    }

    private static ServiceProvider Services()
        => new ServiceCollection()
            .AddSharplightTasks()
            .AddTaskClientDelegate<ISpeechRecognizer>(ModelKinds.SpeechRecognition, m => new RecordingRecognizer(m))
            .BuildServiceProvider();

    private sealed class RecordingRecognizer(TaskModel model) : ISpeechRecognizer
    {
        public List<AudioBuffer> Requests { get; } = [];

        public TaskClientMetadata Metadata { get; } = TaskClientMetadata.For(model.Definition);

        public int SampleRate => 24000;

        public object? GetService(Type serviceType, object? serviceKey = null) => null;

        public Task<SpeechRecognitionResult> TranscribeAsync(AudioBuffer audio, SpeechRecognitionOptions? options = null, CancellationToken cancellationToken = default)
        {
            // The warm-up's silence is pooled and disposed after the call (#1513): keep a copy.
            Requests.Add(audio.Detach());
            return Task.FromResult(new SpeechRecognitionResult("", null, [], audio.Duration));
        }

        public async IAsyncEnumerable<TranscriptionSegment> TranscribeStreamingAsync(AudioBuffer audio, SpeechRecognitionOptions? options = null,
            [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            Requests.Add(audio);
            await Task.CompletedTask;
            yield break;
        }

        public void Dispose()
        {
        }
    }

    /// <summary>A recognizer with its own preparation, which wrappers must call instead of the default warm-up.</summary>
    private sealed class PreparingRecognizer(TaskModel model) : ISpeechRecognizer
    {
        private readonly RecordingRecognizer _recorder = new(model);

        public int Preparations { get; private set; }

        public List<AudioBuffer> Requests => _recorder.Requests;

        public TaskClientMetadata Metadata => _recorder.Metadata;

        public int SampleRate => _recorder.SampleRate;

        public object? GetService(Type serviceType, object? serviceKey = null) => null;

        public Task PrepareAsync(CancellationToken cancellationToken = default)
        {
            Preparations++;
            return Task.CompletedTask;
        }

        public Task<SpeechRecognitionResult> TranscribeAsync(AudioBuffer audio, SpeechRecognitionOptions? options = null, CancellationToken cancellationToken = default)
            => _recorder.TranscribeAsync(audio, options, cancellationToken);

        public IAsyncEnumerable<TranscriptionSegment> TranscribeStreamingAsync(AudioBuffer audio, SpeechRecognitionOptions? options = null,
            CancellationToken cancellationToken = default)
            => _recorder.TranscribeStreamingAsync(audio, options, cancellationToken);

        public void Dispose()
        {
        }
    }

    private sealed class RecordingSynthesizer(TaskModel model, bool needsVoice) : ISpeechSynthesizer
    {
        public List<(string Text, SpeechSynthesisOptions? Options)> Requests { get; } = [];

        public TaskClientMetadata Metadata { get; } = TaskClientMetadata.For(model.Definition);

        public int SampleRate => 24000;

        public IReadOnlyList<string> Voices => [];

        public object? GetService(Type serviceType, object? serviceKey = null) => null;

        public Task<SpeechSynthesisResult> SynthesizeAsync(string text, SpeechSynthesisOptions? options = null, CancellationToken cancellationToken = default)
        {
            cancellationToken.ThrowIfCancellationRequested();
            Requests.Add((text, options));
            if (needsVoice && options?.Voice is null)
            {
                throw new InvalidOperationException("This model has no built-in voices.");
            }

            return Task.FromResult(new SpeechSynthesisResult(new AudioBuffer(new float[SampleRate / 10], SampleRate, 1), null));
        }

        public async IAsyncEnumerable<AudioBuffer> SynthesizeStreamingAsync(string text, SpeechSynthesisOptions? options = null,
            [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            yield return (await SynthesizeAsync(text, options, cancellationToken)).Audio;
        }

        public void Dispose()
        {
        }
    }

    private sealed class SilentDetector : IVoiceActivityDetector
    {
        public List<AudioBuffer> Requests { get; } = [];

        public TaskClientMetadata Metadata { get; } = new(ModelKinds.VoiceActivity, "silent", "fake");

        public int SampleRate => 16000;

        public int FrameSamples => 512;

        public object? GetService(Type serviceType, object? serviceKey = null) => null;

        public IVoiceActivityStream CreateStream(int? sampleRate = null) => throw new NotSupportedException();

        public Task<PooledBuffer<float>> GetProbabilitiesAsync(AudioBuffer audio, CancellationToken cancellationToken = default)
        {
            Requests.Add(audio);
            return Task.FromResult(PooledBuffer<float>.FromArray(new float[audio.FrameCount / FrameSamples]));
        }

        public Task<IReadOnlyList<SpeechSegment>> DetectAsync(AudioBuffer audio, VoiceActivityDetectionOptions? options = null, CancellationToken cancellationToken = default)
            => Task.FromResult<IReadOnlyList<SpeechSegment>>([]);

        public void Dispose()
        {
        }
    }

    private sealed class PlainClient(TaskModel model) : ITaskClient
    {
        public TaskClientMetadata Metadata { get; } = TaskClientMetadata.For(model.Definition);

        public object? GetService(Type serviceType, object? serviceKey = null) => null;

        public void Dispose()
        {
        }
    }
}
