using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using Sharplight.Audio;
using Sharplight.Models;
using Sharplight.Speech;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services.Runtime;
using Sharplight.Studio.ViewModels.Inference.Parameters;

namespace Sharplight.Studio.ViewModels.Audio;

/// <summary>
/// The voices of a codec whose decoder speaks in a voice (<see cref="IVoicedAudioCodec"/>: MiniCPM-o 4.5's token2wav, #1205): the round trip decodes in the chosen
/// voice (the <c>codecvoice</c> choice: the codec's built-in voices and the saved voices of its family), the input audio becomes a saved voice when the codec clones
/// voices (<see cref="IVoiceCloner"/>), and saved voices are deleted. Saved voices join the decoder with <see cref="IVoicedAudioCodec.AddVoice"/>, which streams their
/// large caches from the library's file (never <see cref="VoiceLibrary.Load"/>, which reads all of it: ~33 MB per second of recording).
/// </summary>
internal sealed partial class AudioPageViewModel
{
    private int _codecVoiceRefresh;
    private IReadOnlyList<string> _builtInCodecVoices = [];

    /// <summary>The saved voices (the voice library in the storage layout's data folder, shared with the Speak page, the chat and the server).</summary>
    public VoiceLibrary VoiceLibrary => new(Services.StorageLocation.Current);

    /// <summary>The chosen codec decodes in a voice (<see cref="IVoicedAudioCodec"/>), so the page offers its voices.</summary>
    [ObservableProperty]
    public partial bool IsVoicedCodec { get; set; }

    /// <summary>The chosen codec takes voices from recordings (<see cref="IVoiceCloner"/>).</summary>
    [ObservableProperty]
    [NotifyCanExecuteChangedFor(nameof(SaveCodecVoiceCommand))]
    public partial bool CanCloneCodecVoice { get; set; }

    /// <summary>The name a voice taken from the input audio gets.</summary>
    [ObservableProperty]
    [NotifyCanExecuteChangedFor(nameof(SaveCodecVoiceCommand))]
    public partial string CodecVoiceName { get; set; } = "";

    /// <summary>A voice is being taken from the input audio.</summary>
    [ObservableProperty]
    [NotifyCanExecuteChangedFor(nameof(SaveCodecVoiceCommand))]
    public partial bool IsSavingCodecVoice { get; set; }

    /// <summary>The chosen voice is a saved one (so it can be deleted).</summary>
    [ObservableProperty]
    [NotifyCanExecuteChangedFor(nameof(DeleteCodecVoiceCommand))]
    public partial bool IsSavedCodecVoiceChosen { get; set; }

    private ChoiceParameterViewModel CodecVoiceParameter => Panel.Parameters.OfType<ChoiceParameterViewModel>().First(candidate => candidate.Key == "codecvoice");

    /// <summary>The voice the round trip decodes in, or null for the codec's default (or a codec without voices).</summary>
    private string? ChosenCodecVoice => IsVoicedCodec && CodecVoiceParameter.Value is { Length: > 0 } voice ? voice : null;

    private bool CanSaveCodecVoice() => CanCloneCodecVoice && !IsSavingCodecVoice && CodecVoiceName.Trim().Length > 0;

    /// <summary>Takes a voice from the input audio with the chosen codec, saves it in the voice library and chooses it.</summary>
    [RelayCommand(CanExecute = nameof(CanSaveCodecVoice))]
    private async Task SaveCodecVoiceAsync()
    {
        var model = SelectedModel;
        var audio = _audio;
        string name = CodecVoiceName.Trim();
        if (model is null || audio is null)
        {
            Notice = "Choose the recording of the voice first (the speaker alone, at most 30 s).";
            return;
        }

        if (_builtInCodecVoices.Contains(name, StringComparer.Ordinal))
        {
            Notice = $"'{name}' is one of the model's own voices: choose another name.";
            return;
        }

        Notice = "";
        IsSavingCodecVoice = true;
        try
        {
            var library = VoiceLibrary;
            using (var lease = await model.AcquireClientAsync<IAudioCodec>(CancellationToken.None))
            {
                if (lease.Client.GetService(typeof(IVoiceCloner)) is not IVoiceCloner cloner)
                {
                    Notice = "This codec cannot take a voice from a recording.";
                    return;
                }

                var voice = await cloner.CreateVoiceAsync(name, audio);
                await Task.Run(() =>
                {
                    library.Save(voice);

                    // The decoder now streams the voice from the library instead of holding the whole cache in memory.
                    if (lease.Client.GetService(typeof(IVoicedAudioCodec)) is IVoicedAudioCodec voiced)
                    {
                        voiced.AddVoice(library, voice.Name);
                    }
                });
            }

            CodecVoiceName = "";
            await RefreshCodecVoicesAsync(model, name);
        }
        catch (Exception error) when (error is IOException or InvalidOperationException or NotSupportedException or ArgumentException or InvalidDataException)
        {
            Notice = $"The voice could not be saved: {error.Message}";
        }
        finally
        {
            IsSavingCodecVoice = false;
        }
    }

    private bool CanDeleteCodecVoice() => IsSavedCodecVoiceChosen;

    /// <summary>Deletes the chosen saved voice from the voice library (and from the resident codec's voices).</summary>
    [RelayCommand(CanExecute = nameof(CanDeleteCodecVoice))]
    private async Task DeleteCodecVoiceAsync()
    {
        string name = CodecVoiceParameter.Value;
        if (name.Length == 0 || _builtInCodecVoices.Contains(name, StringComparer.Ordinal))
        {
            return;
        }

        var library = VoiceLibrary;
        await Task.Run(() => library.Delete(name));
        if (SelectedModel is { State: ResidentState.Ready or ResidentState.Busy } model)
        {
            try
            {
                using var lease = await model.AcquireClientAsync<IAudioCodec>(CancellationToken.None);
                (lease.Client.GetService(typeof(IVoicedAudioCodec)) as IVoicedAudioCodec)?.RemoveVoice(name);
            }
            catch (Exception error) when (error is NotSupportedException or InvalidOperationException)
            {
                // The model went away: nothing holds the voice any more.
            }
        }

        await RefreshCodecVoicesAsync(SelectedModel, null);
    }

    /// <summary>
    /// Lists the voices of the chosen codec once it is resident (asking a sleeping model would load it): its built-in voices (the default first) and the saved
    /// voices of its family; hides the choice for codecs without voices. Selects <paramref name="select"/> when given.
    /// </summary>
    /// <param name="model">The chosen model.</param>
    /// <param name="select">The voice to choose, or null to keep the choice.</param>
    /// <returns>A task that completes when the choices are set.</returns>
    internal async Task RefreshCodecVoicesAsync(ILoadedModel? model, string? select)
    {
        int version = ++_codecVoiceRefresh;
        IReadOnlyList<string> builtIn = [];
        IReadOnlyList<string> saved = [];
        string defaultVoice = "";
        bool voicedCodec = false;
        bool cloning = false;
        if (model is { Kind: ModelKinds.AudioCodec, State: ResidentState.Ready or ResidentState.Busy })
        {
            try
            {
                var library = VoiceLibrary;
                (voicedCodec, cloning, defaultVoice, builtIn, saved) = await Task.Run(async () =>
                {
                    using var lease = await model.AcquireClientAsync<IAudioCodec>(CancellationToken.None).ConfigureAwait(false);
                    if (lease.Client.GetService(typeof(IVoicedAudioCodec)) is not IVoicedAudioCodec voiced)
                    {
                        return (false, false, "", (IReadOnlyList<string>)[], (IReadOnlyList<string>)[]);
                    }

                    return (true, lease.Client.GetService(typeof(IVoiceCloner)) is not null, voiced.DefaultVoice, voiced.BuiltInVoices, library.List(voiced.VoiceArchitecture));
                });
            }
            catch (Exception error) when (error is NotSupportedException or InvalidOperationException or IOException)
            {
                voicedCodec = false;
            }
        }

        if (version != _codecVoiceRefresh)
        {
            return;
        }

        _builtInCodecVoices = builtIn;
        var parameter = CodecVoiceParameter;
        string keep = select ?? parameter.Value;
        var choices = new List<ParameterChoice> { new("", defaultVoice.Length > 0 ? $"Default ({defaultVoice})" : "Default voice") };
        choices.AddRange(builtIn.Where(voice => voice != defaultVoice).Select(voice => new ParameterChoice(voice, voice)));
        choices.AddRange(saved.Where(voice => !builtIn.Contains(voice, StringComparer.Ordinal)).Select(voice => new ParameterChoice(voice, $"{voice} (saved)")));
        parameter.SetChoices(choices);
        if (choices.Any(choice => choice.Value == keep))
        {
            parameter.Deserialize(keep);
        }

        IsVoicedCodec = voicedCodec;
        CanCloneCodecVoice = voicedCodec && cloning;
        Panel.SetVisible("codecvoice", voicedCodec && Mode == AudioMode.Codec);
        UpdateSavedCodecVoiceChosen();
    }

    private void UpdateSavedCodecVoiceChosen()
    {
        string voice = CodecVoiceParameter.Value;
        IsSavedCodecVoiceChosen = IsVoicedCodec && voice.Length > 0 && !_builtInCodecVoices.Contains(voice, StringComparer.Ordinal);
    }

    /// <summary>
    /// Decodes the round trip's codes: in <paramref name="voice"/> when the codec has voices (a saved voice joins the decoder first, streamed from the library), else
    /// as <see cref="IAudioCodec.DecodeAsync"/> does.
    /// </summary>
    private async Task<AudioBuffer> DecodeInVoiceAsync(IAudioCodec codec, CodecCodes codes, string? voice, CancellationToken cancellationToken)
    {
        if (voice is null || codec.GetService(typeof(IVoicedAudioCodec)) is not IVoicedAudioCodec voiced)
        {
            return await codec.DecodeAsync(codes, cancellationToken).ConfigureAwait(false);
        }

        if (!voiced.Voices.Contains(voice, StringComparer.Ordinal))
        {
            var library = VoiceLibrary;
            await Task.Run(() =>
            {
                if (library.ArchitectureOf(voice) != voiced.VoiceArchitecture)
                {
                    throw new InvalidOperationException($"The voice '{voice}' is gone from the voice library.");
                }

                voiced.AddVoice(library, voice);
            }, cancellationToken).ConfigureAwait(false);
        }

        return await voiced.DecodeAsync(codes, voice, cancellationToken).ConfigureAwait(false);
    }
}
