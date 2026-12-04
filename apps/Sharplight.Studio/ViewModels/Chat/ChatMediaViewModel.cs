using System.Collections.ObjectModel;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Threading.Channels;
using CommunityToolkit.Mvvm.ComponentModel;
using Sharplight.ImageGeneration;
using Sharplight.Models;
using Sharplight.Speech;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services;
using Sharplight.Studio.Services.Audio;
using Sharplight.Studio.Services.Imaging;
using Sharplight.Studio.Services.Runtime;
using Sharplight.Studio.ViewModels.Inference;

namespace Sharplight.Studio.ViewModels.Chat;

/// <summary>
/// What the chat does beyond text, shared by its conversations: dictation (the microphone, transcribed by a resident speech-recognition
/// model into the prompt), reading answers aloud (a resident speech-synthesis model, played while it is generated), and pictures (a
/// resident image-generation model behind the <c>/image</c> command). Every model is leased from the runtime like on the pages of its kind
/// and every call runs off the UI thread. Which model serves each purpose is a setting (<see cref="VoiceSettings"/>).
/// </summary>
internal sealed partial class ChatMediaViewModel : ObservableObject
{
    private readonly StudioServices _services;
    private IRecording? _recording;
    private CancellationTokenSource? _speech;
    private int _voiceRefresh;
    private bool _refreshingVoices;

    /// <summary>The first entry of <see cref="Voices"/>: the model's own default voice.</summary>
    public const string DefaultVoice = "Default voice";

    public ChatMediaViewModel(StudioServices services)
    {
        _services = services;
        var settings = services.Settings.Current.Voice;
        Recognizers = Prefer(new ModelPickerViewModel(services, ModelKinds.SpeechRecognition), settings.RecognitionModel,
            id => services.Settings.Update(current => current with { Voice = current.Voice with { RecognitionModel = id } }));
        Synthesizers = Prefer(new ModelPickerViewModel(services, ModelKinds.SpeechSynthesis), settings.SynthesisModel,
            id => services.Settings.Update(current => current with { Voice = current.Voice with { SynthesisModel = id } }));
        Voices = [DefaultVoice];
        _selectedVoice = DefaultVoice;
        Synthesizers.PropertyChanged += (_, args) =>
        {
            if (args.PropertyName == nameof(ModelPickerViewModel.SelectedModel))
            {
                _ = RefreshVoicesAsync();
            }
        };
        Synthesizers.SelectedModelStateChanged += (_, _) => _ = RefreshVoicesAsync();
        Painters = Prefer(new ModelPickerViewModel(services, ModelKinds.ImageGeneration), settings.ImageModel,
            id => services.Settings.Update(current => current with { Voice = current.Voice with { ImageModel = id } }));
        ReadAloud = settings.ReadAloud;
        InitializeOwnVoices();
        services.Runtime.ModelsChanged += (_, _) => services.Dispatcher.Post(() => OnPropertyChanged(nameof(CanReadAloud)));
        _ = RefreshVoicesAsync();
    }

    /// <summary>The volume answers are read at (shared by every player in Studio).</summary>
    public AudioPlaybackHub Hub => _services.Player.Hub;

    /// <summary>The voices of the chosen speech-synthesis model (<see cref="DefaultVoice"/> first); only the default when the model offers none.</summary>
    public ObservableCollection<string> Voices { get; }

    /// <summary>The voice that reads answers aloud (one of <see cref="Voices"/>); remembered in the settings.</summary>
    public string SelectedVoice
    {
        get => _selectedVoice;
        set
        {
            if (SetProperty(ref _selectedVoice, value) && !_refreshingVoices && value is not null)
            {
                string? remembered = value == DefaultVoice ? null : value;
                _services.Settings.Update(current => current with { Voice = current.Voice with { SynthesisVoice = remembered } });
            }
        }
    }

    private string _selectedVoice;

    /// <summary>The chosen model offers voices to choose from.</summary>
    public bool HasVoices => Voices.Count > 1;

    /// <summary>
    /// Lists the voices of the chosen speech-synthesis model (leasing it off the UI thread once it is resident), keeps the remembered
    /// voice when the model has it and the default otherwise.
    /// </summary>
    /// <returns>A task that completes when the list is set.</returns>
    internal async Task RefreshVoicesAsync()
    {
        int version = ++_voiceRefresh;
        IReadOnlyList<string> voices = [];
        if (Synthesizers.SelectedModel?.Model is { State: ResidentState.Ready or ResidentState.Busy } model)
        {
            try
            {
                voices = await Task.Run(async () =>
                {
                    using var lease = await model.AcquireClientAsync<ISpeechSynthesizer>(CancellationToken.None).ConfigureAwait(false);
                    return lease.Client.Voices;
                });
            }
            catch (Exception error) when (error is NotSupportedException or InvalidOperationException)
            {
                voices = [];
            }
        }

        if (version != _voiceRefresh)
        {
            return;
        }

        _refreshingVoices = true;
        try
        {
            string? remembered = _services.Settings.Current.Voice.SynthesisVoice;
            Voices.Clear();
            Voices.Add(DefaultVoice);
            foreach (string voice in voices)
            {
                Voices.Add(voice);
            }

            SelectedVoice = remembered is not null && voices.Contains(remembered) ? remembered : DefaultVoice;
            OnPropertyChanged(nameof(HasVoices));
        }
        finally
        {
            _refreshingVoices = false;
        }
    }

    /// <summary>The resident speech-recognition models and the chosen one (dictation).</summary>
    public ModelPickerViewModel Recognizers { get; }

    /// <summary>The resident speech-synthesis models and the chosen one (reading answers aloud).</summary>
    public ModelPickerViewModel Synthesizers { get; }

    /// <summary>The resident image-generation models and the chosen one (the <c>/image</c> command).</summary>
    public ModelPickerViewModel Painters { get; }

    /// <summary>Read every answer aloud while it is generated.</summary>
    [ObservableProperty]
    public partial bool ReadAloud { get; set; }

    /// <summary>The microphone is recording.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(DictationText))]
    public partial bool IsRecording { get; set; }

    /// <summary>A recording is being transcribed.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(DictationText))]
    public partial bool IsTranscribing { get; set; }

    /// <summary>An answer is being read aloud.</summary>
    [ObservableProperty]
    public partial bool IsSpeaking { get; set; }

    /// <summary>A speech-recognition model is resident, so the microphone button is offered.</summary>
    public bool CanDictate => Recognizers.HasModels;

    /// <summary>A speech-synthesis model is resident, so answers can be read aloud.</summary>
    public bool CanSpeak => Synthesizers.HasModels;

    /// <summary>
    /// Answers can be read aloud while they are generated: a speech-synthesis model is resident, or a resident chat model speaks in its own voice
    /// (<see cref="ModelCapabilities.SpeechOutput"/>).
    /// </summary>
    public bool CanReadAloud => CanSpeak || _services.Runtime.LoadedModels.Any(model => model.Capabilities.HasFlag(ModelCapabilities.SpeechOutput));

    /// <summary>An image-generation model is resident, so the <c>/image</c> command works.</summary>
    public bool CanPaint => Painters.HasModels;

    /// <summary>The label of the microphone button.</summary>
    public string DictationText => IsTranscribing ? "Transcribing" : IsRecording ? "Stop" : "Dictate";

    partial void OnReadAloudChanged(bool value)
    {
        if (_services.Settings.Current.Voice.ReadAloud != value)
        {
            _services.Settings.Update(current => current with { Voice = current.Voice with { ReadAloud = value } });
        }

        if (!value)
        {
            StopSpeaking();
        }
    }

    /// <summary>
    /// Starts recording the microphone, or stops it and returns what the recognition model made of it.
    /// </summary>
    /// <returns><c>null</c> when recording started or nothing could be done (see <paramref name="notice"/>), else the transcript (possibly empty).</returns>
    /// <param name="notice">Receives a problem to show the user, or null.</param>
    public async Task<string?> ToggleDictationAsync(Action<string?> notice)
    {
        if (IsTranscribing)
        {
            return null;
        }

        if (_recording is { } running)
        {
            return await FinishDictationAsync(running, notice);
        }

        if (Recognizers.SelectedModel is null)
        {
            notice("Load a speech-to-text model to dictate (Models, then Library).");
            return null;
        }

        if (!_services.Recorder.IsAvailable)
        {
            notice(_services.Recorder.Description);
            return null;
        }

        notice(null);
        try
        {
            string path = RecordingPath;
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            _recording = _services.Recorder.Start(path);
            IsRecording = true;
        }
        catch (Exception error) when (error is IOException or InvalidOperationException or System.ComponentModel.Win32Exception or NotSupportedException)
        {
            notice($"The microphone could not be recorded: {error.Message}");
        }

        return null;
    }

    /// <summary>Stops a recording in progress without transcribing it.</summary>
    public async Task CancelDictationAsync()
    {
        if (_recording is { } running)
        {
            _recording = null;
            IsRecording = false;
            await running.StopAsync();
            running.Dispose();
        }
    }

    /// <summary>Reads <paramref name="markdown"/> aloud with the chosen synthesis model, playing the audio while it is generated; replaces what is being read.</summary>
    /// <param name="markdown">The answer as shown in the chat (markup is not spoken).</param>
    /// <param name="notice">Receives a problem to show the user, or null.</param>
    public async Task SpeakAsync(string markdown, Action<string?> notice)
    {
        StopSpeaking();
        string text = SpeakableText.From(markdown);
        if (text.Length == 0)
        {
            return;
        }

        if (Synthesizers.SelectedModel?.Model is not { } model)
        {
            notice("Load a text-to-speech model to read answers aloud.");
            return;
        }

        if (!_services.Player.IsAvailable)
        {
            notice(_services.Player.Description);
            return;
        }

        string? voice = SelectedVoice == DefaultVoice ? null : SelectedVoice;
        var speech = new CancellationTokenSource();
        _speech = speech;
        IsSpeaking = true;
        _services.Player.Hub.Claim(this, StopSpeaking);
        try
        {
            await Task.Run(async () =>
            {
                using var lease = await model.AcquireClientAsync<ISpeechSynthesizer>(speech.Token).ConfigureAwait(false);
                await _services.Player.PlayStreamAsync(lease.Client.SynthesizeStreamingAsync(text, voice is null ? null : new SpeechSynthesisOptions { Voice = voice }, speech.Token), speech.Token).ConfigureAwait(false);
            }, CancellationToken.None);
        }
        catch (OperationCanceledException)
        {
            // Stopped by the user or replaced by another answer.
        }
        catch (Exception error) when (error is not OutOfMemoryException)
        {
            notice($"The answer could not be read aloud: {error.GetBaseException().Message}");
        }
        finally
        {
            if (ReferenceEquals(_speech, speech))
            {
                _speech = null;
                IsSpeaking = false;
                _services.Player.Hub.Release(this);
            }

            speech.Dispose();
        }
    }

    /// <summary>
    /// Starts reading an answer aloud while it is generated (Read aloud on): feed its content into the returned <see cref="SpokenAnswer"/> as it
    /// streams, and each sentence is synthesized and played as soon as it is complete, in one playback (Stop, or the next answer, ends it).
    /// The chat model's own voice is preferred when it has one (<see cref="ModelCapabilities.SpeechOutput"/>): the answer's <see cref="SpokenAnswer.OwnVoice"/>
    /// then goes with the chat request and the model speaks the answer itself, from the generation (MiniCPM-o speaks from the answer's hidden states, so it
    /// cannot read arbitrary sentences, #1180). Otherwise, or when the model declines, the chosen speech-synthesis model reads the sentences with the chosen
    /// voice. Replaces what is being read.
    /// </summary>
    /// <param name="chatModel">The model that writes the answer, or null.</param>
    /// <param name="notice">Receives a problem to show the user, or null.</param>
    /// <returns>The answer to feed, or null when nothing can read it (no synthesis model, no voice of its own, no audio device).</returns>
    public SpokenAnswer? BeginSpeaking(ILoadedModel? chatModel, Action<string?> notice)
    {
        var own = chatModel is not null && chatModel.Capabilities.HasFlag(ModelCapabilities.SpeechOutput) ? chatModel : null;
        var chosen = Synthesizers.SelectedModel?.Model;
        if (own is null && chosen is null)
        {
            return null;
        }

        if (!_services.Player.IsAvailable)
        {
            notice(_services.Player.Description);
            return null;
        }

        StopSpeaking();
        string? voice = SelectedVoice == DefaultVoice ? null : SelectedVoice;
        var speech = new CancellationTokenSource();
        _speech = speech;
        IsSpeaking = true;
        _services.Player.Hub.Claim(this, StopSpeaking);
        // The chosen voice belongs to the chosen synthesis model; the chat model speaks with the voice chosen for it (its default unless one was chosen, #1205).
        var answer = new SpokenAnswer(speech, own is null ? null : new ChatVoice(OwnVoiceRequest));
        answer.Playback = PlayAnswerAsync(answer, chosen, voice, speech, notice);
        return answer;
    }

    private async Task PlayAnswerAsync(SpokenAnswer answer, ILoadedModel? chosen, string? voice, CancellationTokenSource speech, Action<string?> notice)
    {
        try
        {
            await Task.Run(async () =>
            {
                if (answer.OwnVoice is { } own)
                {
                    var audio = await own.Audio.WaitAsync(speech.Token).ConfigureAwait(false);
                    if (audio is not null)
                    {
                        await _services.Player.PlayStreamAsync(audio, speech.Token).ConfigureAwait(false);
                        return;
                    }

                    if (chosen is null)
                    {
                        // Nothing else reads: say why the model's voice did not speak, when it failed.
                        if (own.Failure is { } failure)
                        {
                            notice($"The answer could not be read aloud: {failure.GetBaseException().Message}");
                        }

                        return;
                    }
                }

                // Read the sentences with the chosen model (the chat model has no voice of its own, or declined).
                using var lease = await chosen!.AcquireClientAsync<ISpeechSynthesizer>(speech.Token).ConfigureAwait(false);
                var options = voice is null ? null : new SpeechSynthesisOptions { Voice = voice };
                await _services.Player.PlayStreamAsync(SynthesizeSentencesAsync(lease.Client, answer.Sentences, options, speech.Token), speech.Token).ConfigureAwait(false);
            }, CancellationToken.None);
        }
        catch (OperationCanceledException)
        {
            // Stopped by the user, replaced by another answer, or the answer failed.
        }
        catch (Exception error) when (error is not OutOfMemoryException)
        {
            notice($"The answer could not be read aloud: {error.GetBaseException().Message}");
        }
        finally
        {
            answer.Cancel();   // also releases the chat model's own voice (its spoken answer and lease)
            if (ReferenceEquals(_speech, speech))
            {
                _speech = null;
                IsSpeaking = false;
                _services.Player.Hub.Release(this);
            }

            speech.Dispose();
        }
    }

    private static async IAsyncEnumerable<Sharplight.Audio.AudioBuffer> SynthesizeSentencesAsync(ISpeechSynthesizer synthesizer, ChannelReader<string> sentences,
        SpeechSynthesisOptions? options, [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        await foreach (string sentence in sentences.ReadAllAsync(cancellationToken).ConfigureAwait(false))
        {
            await foreach (var chunk in synthesizer.SynthesizeStreamingAsync(sentence, options, cancellationToken).ConfigureAwait(false))
            {
                yield return chunk;
            }
        }
    }

    /// <summary>Stops reading aloud.</summary>
    public void StopSpeaking() => _speech?.Cancel();

    /// <summary>Generates one picture for <paramref name="prompt"/> with the chosen image model.</summary>
    /// <param name="prompt">What to draw.</param>
    /// <param name="cancellationToken">Stops generation between denoising steps.</param>
    /// <exception cref="InvalidOperationException">No image-generation model is resident.</exception>
    public async Task<GeneratedPicture> GenerateImageAsync(string prompt, CancellationToken cancellationToken)
    {
        var model = Painters.SelectedModel?.Model ?? throw new InvalidOperationException("Load an image-generation model to create pictures (Models, then Library).");
        return await Task.Run(async () =>
        {
            var watch = Stopwatch.StartNew();
            using var lease = await model.AcquireClientAsync<IImageGenerator>(cancellationToken).ConfigureAwait(false);
            ImageGenerationResult? result = null;
            await foreach (var update in lease.Client.GenerateStreamingAsync(new ImageGenerationRequest { Prompt = prompt }, new ImageGenerationOptions(), cancellationToken).ConfigureAwait(false))
            {
                result = update.Result ?? result;
            }

            // The picture keeps only the PNG, so the generated images go back to the pool once it is encoded (#1514).
            using var owned = result ?? throw new InvalidOperationException($"{model.Id} returned no image.");
            var image = owned.Images.FirstOrDefault() ?? throw new InvalidOperationException($"{model.Id} returned no image.");
            return new GeneratedPicture(ImageFiles.ToPng(image, System.IO.Compression.CompressionLevel.Optimal), model.Id, owned.Seed, image.Width, image.Height,
                watch.Elapsed.TotalSeconds);
        }, CancellationToken.None).ConfigureAwait(false);
    }

    private async Task<string?> FinishDictationAsync(IRecording running, Action<string?> notice)
    {
        _recording = null;
        IsRecording = false;
        await running.StopAsync();
        running.Dispose();
        var model = Recognizers.SelectedModel?.Model;
        if (model is null)
        {
            notice("The speech-to-text model is gone.");
            return null;
        }

        IsTranscribing = true;
        try
        {
            string path = RecordingPath;
            return await Task.Run(async () =>
            {
                using var audio = _services.Decoder.Decode(path);
                using var lease = await model.AcquireClientAsync<ISpeechRecognizer>(CancellationToken.None).ConfigureAwait(false);
                var transcript = await lease.Client.TranscribeAsync(audio, null, CancellationToken.None).ConfigureAwait(false);
                return transcript.Text.Trim();
            }, CancellationToken.None);
        }
        catch (Exception error) when (error is not OutOfMemoryException)
        {
            notice($"The recording could not be transcribed: {error.GetBaseException().Message}");
            return null;
        }
        finally
        {
            IsTranscribing = false;
        }
    }

    private string RecordingPath => Path.Combine(_services.Pages.DirectoryFor("chat"), "recordings", "recording.wav");

    private ModelPickerViewModel Prefer(ModelPickerViewModel picker, string? preferred, Action<string> remember)
    {
        picker.PreferredId = preferred;
        if (preferred is not null && picker.Models.FirstOrDefault(option => option.Id == preferred) is { } option)
        {
            picker.SelectedModel = option;
        }

        picker.PropertyChanged += (_, args) =>
        {
            if (args.PropertyName == nameof(ModelPickerViewModel.SelectedModel) && !picker.IsRefreshing && picker.SelectedModel is { } chosen)
            {
                picker.PreferredId = chosen.Id;
                remember(chosen.Id);
            }
            else if (args.PropertyName == nameof(ModelPickerViewModel.HasModels))
            {
                OnPropertyChanged(nameof(CanDictate));
                OnPropertyChanged(nameof(CanSpeak));
                OnPropertyChanged(nameof(CanReadAloud));
                OnPropertyChanged(nameof(CanPaint));
            }
        };
        return picker;
    }
}
