using System.Collections.ObjectModel;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using Sharplight.Speech;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services.Audio;
using Sharplight.Studio.Services.Runtime;

namespace Sharplight.Studio.ViewModels.Chat;

/// <summary>
/// The voice a chat model that speaks in its own voice reads answers with (<see cref="ModelCapabilities.SpeechOutput"/>: MiniCPM-o 4.5, #1205): its built-in voices
/// and the saved voices of its family (<see cref="ILoadedModel.GetOwnVoicesAsync"/>, listed on request since listing loads its speech models), a voice taken from a
/// recording (<see cref="ILoadedModel.CreateOwnVoiceAsync"/>, saved in the voice library the model was loaded with: Studio's) and deleting saved voices.
/// </summary>
internal sealed partial class ChatMediaViewModel
{
    private int _ownVoiceRefresh;
    private bool _refreshingOwnVoices;
    private string? _ownArchitecture;
    private IReadOnlyList<string> _savedOwnVoices = [];
    private IRecording? _ownVoiceRecording;
    private string _selectedOwnVoice = DefaultVoice;

    /// <summary>The saved voices (the voice library in the storage layout's data folder, shared with the Speak and Audio pages and the server).</summary>
    public VoiceLibrary VoiceLibrary => new(_services.StorageLocation.Current);

    /// <summary>The resident chat model that speaks in its own voice (the first one), or null.</summary>
    public ILoadedModel? OwnVoiceModel => _services.Runtime.LoadedModels.FirstOrDefault(model => model.Capabilities.HasFlag(ModelCapabilities.SpeechOutput));

    /// <summary>A resident chat model speaks in its own voice, so its voices are offered.</summary>
    public bool HasOwnVoiceModel => OwnVoiceModel is not null;

    /// <summary>The voices of the chat model's own voice (<see cref="DefaultVoice"/> first; saved voices too once <see cref="OwnVoicesLoaded"/>).</summary>
    public ObservableCollection<string> OwnVoices { get; } = [];

    /// <summary>The voice the chat model reads answers with (one of <see cref="OwnVoices"/>); remembered in the settings.</summary>
    public string SelectedOwnVoice
    {
        get => _selectedOwnVoice;
        set
        {
            if (value is null || !SetProperty(ref _selectedOwnVoice, value))
            {
                return;
            }

            UpdateSavedOwnVoiceChosen();
            if (!_refreshingOwnVoices)
            {
                string? remembered = value == DefaultVoice ? null : value;
                _services.Settings.Update(current => current with { Voice = current.Voice with { ChatModelVoice = remembered } });
            }
        }
    }

    /// <summary>The chat model's voices were listed (its speech models are loaded).</summary>
    [ObservableProperty]
    public partial bool OwnVoicesLoaded { get; set; }

    /// <summary>The voices are being listed (the speech models load on first use).</summary>
    [ObservableProperty]
    [NotifyCanExecuteChangedFor(nameof(LoadOwnVoicesCommand))]
    public partial bool IsLoadingOwnVoices { get; set; }

    /// <summary>The chat model takes voices from recordings.</summary>
    [ObservableProperty]
    [NotifyCanExecuteChangedFor(nameof(SaveOwnVoiceCommand))]
    public partial bool CanCreateOwnVoice { get; set; }

    /// <summary>The name a voice taken from <see cref="OwnVoiceRecording"/> gets.</summary>
    [ObservableProperty]
    [NotifyCanExecuteChangedFor(nameof(SaveOwnVoiceCommand))]
    public partial string OwnVoiceName { get; set; } = "";

    /// <summary>The recording (an audio file) a new voice is taken from: the speaker alone, at most 30 s.</summary>
    [ObservableProperty]
    [NotifyCanExecuteChangedFor(nameof(SaveOwnVoiceCommand))]
    public partial string OwnVoiceRecording { get; set; } = "";

    /// <summary>A voice is being taken from the recording.</summary>
    [ObservableProperty]
    [NotifyCanExecuteChangedFor(nameof(SaveOwnVoiceCommand))]
    public partial bool IsSavingOwnVoice { get; set; }

    /// <summary>The microphone is recording the voice's recording.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(OwnVoiceRecordText))]
    public partial bool IsRecordingOwnVoice { get; set; }

    /// <summary>The chosen voice is a saved one (so it can be deleted).</summary>
    [ObservableProperty]
    [NotifyCanExecuteChangedFor(nameof(DeleteOwnVoiceCommand))]
    public partial bool IsSavedOwnVoiceChosen { get; set; }

    /// <summary>A problem with the chat model's voices to show under them, or empty.</summary>
    [ObservableProperty]
    public partial string OwnVoiceNotice { get; set; } = "";

    /// <summary>The text of the record button.</summary>
    public string OwnVoiceRecordText => IsRecordingOwnVoice ? "Stop recording" : "Record";

    /// <summary>The voice a request asks the chat model for, or null for its default.</summary>
    internal string? OwnVoiceRequest => SelectedOwnVoice == DefaultVoice ? null : SelectedOwnVoice;

    private string OwnVoiceRecordingPath => Path.Combine(_services.Pages.DirectoryFor("chat"), "recordings", "voice.wav");

    private void InitializeOwnVoices()
    {
        OwnVoices.Add(DefaultVoice);
        if (_services.Settings.Current.Voice.ChatModelVoice is { Length: > 0 } remembered)
        {
            // Asked for by name until the voices are listed (the model reports an unknown voice when it speaks).
            OwnVoices.Add(remembered);
            _selectedOwnVoice = remembered;
        }

        _services.Runtime.ModelsChanged += (_, _) => _services.Dispatcher.Post(OnOwnVoiceModelsChanged);
    }

    private void OnOwnVoiceModelsChanged()
    {
        OnPropertyChanged(nameof(HasOwnVoiceModel));
        if (OwnVoiceModel is null && OwnVoicesLoaded)
        {
            OwnVoicesLoaded = false;
            CanCreateOwnVoice = false;
        }
    }

    private bool CanLoadOwnVoices() => !IsLoadingOwnVoices;

    /// <summary>Lists the voices of the resident chat model's own voice (loads its speech models on first use).</summary>
    /// <returns>A task that completes when the list is set.</returns>
    [RelayCommand(CanExecute = nameof(CanLoadOwnVoices))]
    internal Task LoadOwnVoicesAsync() => RefreshOwnVoicesAsync(null);

    /// <summary>Lists the voices of the chat model's own voice and keeps the chosen one when it is still there (selects <paramref name="select"/> when given).</summary>
    private async Task RefreshOwnVoicesAsync(string? select)
    {
        if (OwnVoiceModel is not { } model)
        {
            return;
        }

        int version = ++_ownVoiceRefresh;
        IsLoadingOwnVoices = true;
        OwnVoiceNotice = "";
        try
        {
            var library = VoiceLibrary;
            var (voices, saved) = await Task.Run(async () =>
            {
                var own = await model.GetOwnVoicesAsync(CancellationToken.None).ConfigureAwait(false);
                IReadOnlyList<string> savedNames = own.Architecture is { } architecture ? library.List(architecture) : [];
                return (own, savedNames);
            });
            if (version != _ownVoiceRefresh)
            {
                return;
            }

            _ownArchitecture = voices.Architecture;
            _savedOwnVoices = saved;
            CanCreateOwnVoice = voices.CanCreate;
            _refreshingOwnVoices = true;
            try
            {
                string keep = select ?? SelectedOwnVoice;
                OwnVoices.Clear();
                OwnVoices.Add(DefaultVoice);
                foreach (string voice in voices.Voices.Where(voice => voice != voices.DefaultVoice))
                {
                    OwnVoices.Add(voice);
                }

                SelectedOwnVoice = OwnVoices.Contains(keep) ? keep : DefaultVoice;
            }
            finally
            {
                _refreshingOwnVoices = false;
            }

            // The choice may have fallen back to the default: remember what is chosen now.
            string? remembered = OwnVoiceRequest;
            _services.Settings.Update(current => current with { Voice = current.Voice with { ChatModelVoice = remembered } });
            OwnVoicesLoaded = true;
            UpdateSavedOwnVoiceChosen();
        }
        catch (Exception error) when (error is not OutOfMemoryException)
        {
            OwnVoiceNotice = $"The voices could not be listed: {error.GetBaseException().Message}";
        }
        finally
        {
            if (version == _ownVoiceRefresh)
            {
                IsLoadingOwnVoices = false;
            }
        }
    }

    private bool CanSaveOwnVoice() => CanCreateOwnVoice && !IsSavingOwnVoice && OwnVoiceName.Trim().Length > 0 && OwnVoiceRecording.Trim().Length > 0;

    /// <summary>Takes a voice from the recording with the chat model, saves it in the voice library and chooses it.</summary>
    [RelayCommand(CanExecute = nameof(CanSaveOwnVoice))]
    private async Task SaveOwnVoiceAsync()
    {
        string name = OwnVoiceName.Trim();
        string path = OwnVoiceRecording.Trim();
        if (OwnVoiceModel is not { } model)
        {
            return;
        }

        if (!File.Exists(path))
        {
            OwnVoiceNotice = $"{path} does not exist.";
            return;
        }

        OwnVoiceNotice = "";
        IsSavingOwnVoice = true;
        try
        {
            await Task.Run(async () =>
            {
                var recording = _services.Decoder.Decode(path);
                await model.CreateOwnVoiceAsync(name, recording, CancellationToken.None).ConfigureAwait(false);
            });
            OwnVoiceName = "";
            await RefreshOwnVoicesAsync(name);
        }
        catch (Exception error) when (error is not OutOfMemoryException)
        {
            OwnVoiceNotice = $"The voice could not be saved: {error.GetBaseException().Message}";
        }
        finally
        {
            IsSavingOwnVoice = false;
        }
    }

    private bool CanDeleteOwnVoice() => IsSavedOwnVoiceChosen;

    /// <summary>Deletes the chosen saved voice from the voice library (the chat model drops it at its next answer).</summary>
    [RelayCommand(CanExecute = nameof(CanDeleteOwnVoice))]
    private async Task DeleteOwnVoiceAsync()
    {
        string name = SelectedOwnVoice;
        string? architecture = _ownArchitecture;
        if (architecture is null || !_savedOwnVoices.Contains(name, StringComparer.Ordinal))
        {
            return;
        }

        var library = VoiceLibrary;
        await Task.Run(() =>
        {
            if (library.ArchitectureOf(name) == architecture)
            {
                library.Delete(name);
            }
        });
        await RefreshOwnVoicesAsync(DefaultVoice);
    }

    /// <summary>Starts recording the microphone for a new voice, or stops and takes the recording.</summary>
    [RelayCommand]
    private async Task ToggleOwnVoiceRecordingAsync()
    {
        if (_ownVoiceRecording is { } running)
        {
            await running.StopAsync();
            running.Dispose();
            _ownVoiceRecording = null;
            IsRecordingOwnVoice = false;
            OwnVoiceRecording = OwnVoiceRecordingPath;
            return;
        }

        if (!_services.Recorder.IsAvailable)
        {
            OwnVoiceNotice = _services.Recorder.Description;
            return;
        }

        OwnVoiceNotice = "";
        try
        {
            Directory.CreateDirectory(Path.GetDirectoryName(OwnVoiceRecordingPath)!);
            _ownVoiceRecording = _services.Recorder.Start(OwnVoiceRecordingPath);
            IsRecordingOwnVoice = true;
        }
        catch (Exception error) when (error is IOException or InvalidOperationException or System.ComponentModel.Win32Exception or NotSupportedException)
        {
            OwnVoiceNotice = $"The microphone could not be recorded: {error.Message}";
        }
    }

    private void UpdateSavedOwnVoiceChosen() => IsSavedOwnVoiceChosen = _savedOwnVoices.Contains(SelectedOwnVoice, StringComparer.Ordinal);
}
