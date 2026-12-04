using System.Collections.ObjectModel;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services;
using Sharplight.Studio.Services.Compatibility;
using Sharplight.Studio.Services.Library;
using Sharplight.Studio.Services.Runtime;
using Sharplight.Studio.ViewModels.Models;

namespace Sharplight.Studio.ViewModels.Inference;

/// <summary>
/// *Load from library* on a task page (#1364): the library models the page can run that are not resident, in a drop-down beside the model
/// picker, loaded in one click with the default load settings (<c>Settings &gt; Engine</c>), the same request the library's load panel builds
/// with its choices untouched. *Options* opens that panel for the chosen model; a model the defaults cannot load (a speech synthesizer that
/// needs its vocoder, an image model file without its companion files) goes there as well.
/// </summary>
internal sealed partial class LibraryLoaderViewModel : ObservableObject
{
    private readonly StudioServices _services;
    private readonly ModelPickerViewModel _picker;
    private readonly Action<LibraryEntry> _openOptions;
    private readonly List<LibraryEntry> _all = [];
    private CancellationTokenSource? _loading;

    /// <param name="services">The services (library, runtime, settings).</param>
    /// <param name="picker">The page's model picker: its kinds decide which library models are offered, and it chooses the model once it loaded.</param>
    /// <param name="openOptions">Opens the library's load panel for a model.</param>
    public LibraryLoaderViewModel(StudioServices services, ModelPickerViewModel picker, Action<LibraryEntry> openOptions)
    {
        _services = services;
        _picker = picker;
        _openOptions = openOptions;
        services.Runtime.ModelsChanged += (_, _) => services.Dispatcher.Post(Update);
        picker.PropertyChanged += (_, args) =>
        {
            if (args.PropertyName == nameof(ModelPickerViewModel.HasModels))
            {
                OnPropertyChanged(nameof(ShowPicker));
            }
        };
    }

    /// <summary>The library models of the page's kinds that are not resident, most recently used first.</summary>
    public ObservableCollection<LibraryEntryViewModel> Entries { get; } = [];

    /// <summary>The model <see cref="LoadCommand"/> loads.</summary>
    [ObservableProperty]
    [NotifyCanExecuteChangedFor(nameof(LoadCommand), nameof(OptionsCommand))]
    public partial LibraryEntryViewModel? SelectedEntry { get; set; }

    /// <summary>The library has a model of the page's kinds that is not loaded.</summary>
    public bool HasEntries => Entries.Count > 0;

    /// <summary>A load started here is running.</summary>
    [ObservableProperty]
    [NotifyCanExecuteChangedFor(nameof(LoadCommand), nameof(OptionsCommand))]
    public partial bool IsLoading { get; set; }

    /// <summary>The load's progress (0..1).</summary>
    [ObservableProperty]
    public partial double Progress { get; set; }

    /// <summary>The load's progress text, or why it failed; empty otherwise.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasStatus))]
    public partial string Status { get; set; } = "";

    /// <summary>There is a status to show.</summary>
    public bool HasStatus => Status.Length > 0;

    /// <summary>The page shows its model picker: a model is resident, or there is nothing in the library to load instead (the empty picker then says *Load a model*).</summary>
    public bool ShowPicker => _picker.HasModels || !HasEntries;

    /// <summary>The last load failed: its message is shown until dismissed or the next load.</summary>
    public bool HasError => HasStatus && !IsLoading;

    /// <summary>Shown beside the drop-down: there is something to load, a load runs or the last one failed.</summary>
    public bool IsVisible => HasEntries || IsLoading || HasStatus;

    partial void OnIsLoadingChanged(bool value)
    {
        OnPropertyChanged(nameof(IsVisible));
        OnPropertyChanged(nameof(HasError));
    }

    partial void OnStatusChanged(string value)
    {
        OnPropertyChanged(nameof(IsVisible));
        OnPropertyChanged(nameof(HasError));
    }

    /// <summary>Reads the library again (when the page opens: models may have been downloaded or added since).</summary>
    public async Task RefreshAsync()
    {
        IReadOnlyList<LibraryEntry> entries;
        try
        {
            entries = await _services.Library.ListAsync(CancellationToken.None);
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            return;
        }

        _all.Clear();
        _all.AddRange(entries.Where(Offers));
        Update();
    }

    /// <summary>
    /// Whether the page runs <paramref name="entry"/>: a model of one of the picker's kinds the engine can run, or, on a page of OCR models, a
    /// chat model that reads text from images (the rule of <see cref="ModelPickerViewModel.Offers"/>).
    /// </summary>
    /// <param name="entry">A library model.</param>
    public bool Offers(LibraryEntry entry)
        => ModelKindCatalog.For(entry.Kind).Runnable
           && (_picker.Kinds.Contains(entry.Kind, StringComparer.OrdinalIgnoreCase)
               || entry.Capabilities.HasFlag(ModelCapabilities.TextRecognition) && _picker.Kinds.Contains(Sharplight.Models.ModelKinds.Ocr, StringComparer.OrdinalIgnoreCase));

    /// <summary>Lists the offered models that are not resident; the choice stays while its model is listed.</summary>
    private void Update()
    {
        var resident = _services.Runtime.LoadedModels.Select(model => model.Path).ToHashSet(StringComparer.Ordinal);
        var shown = _all.Where(entry => !resident.Contains(entry.Path))
            .OrderByDescending(entry => _services.Usage.LastUsed(entry.Path) ?? DateTimeOffset.MinValue)
            .ThenBy(entry => entry.DisplayName, StringComparer.OrdinalIgnoreCase)
            .ToList();
        string? chosen = SelectedEntry?.Entry.Path;
        if (!shown.SequenceEqual(Entries.Select(item => item.Entry)))
        {
            Entries.Clear();
            foreach (var entry in shown)
            {
                Entries.Add(new LibraryEntryViewModel(entry));
            }
        }

        SelectedEntry = Entries.FirstOrDefault(item => item.Entry.Path == chosen) ?? Entries.FirstOrDefault();
        OnPropertyChanged(nameof(HasEntries));
        OnPropertyChanged(nameof(IsVisible));
        OnPropertyChanged(nameof(ShowPicker));
    }

    private bool CanLoad() => SelectedEntry is not null && !IsLoading;

    /// <summary>Loads the chosen model with the default load settings and chooses it in the picker.</summary>
    [RelayCommand(CanExecute = nameof(CanLoad))]
    private async Task LoadAsync()
    {
        if (SelectedEntry is not { } item)
        {
            return;
        }

        var entry = item.Entry;
        // Busy from the first moment: building the request reads the model (weight formats), and a second click must not start another load.
        IsLoading = true;
        Progress = 0;
        Status = $"Loading {entry.DisplayName}…";
        using var cancellation = new CancellationTokenSource();
        _loading = cancellation;
        try
        {
            if (await BuildRequestAsync(item) is not { } request)
            {
                Status = "";
                _openOptions(entry);
                return;
            }

            cancellation.Token.ThrowIfCancellationRequested();
            using var log = new DispatchingProgress<LoadStatus>(_services.Dispatcher, ShowLoadStatus, static (_, _) => true);
            var model = await Task.Run(() => _services.Runtime.LoadAsync(request, log, cancellation.Token), CancellationToken.None);
            log.Flush();
            IsLoading = false;
            Status = "";
            _picker.Select(model);
        }
        catch (OperationCanceledException)
        {
            IsLoading = false;
            Status = "";
        }
        catch (Exception error) when (error is not OutOfMemoryException)
        {
            IsLoading = false;
            Status = ImportFailure.Describe(error, error.GetBaseException().Message, entry.Path);
        }
        finally
        {
            _loading = null;
            IsLoading = false;
        }
    }

    /// <summary>
    /// The request of the load panel with its choices untouched: the same defaults, unique id, companions found beside the file, audio tower and
    /// weight-format probe as a load from the library; null when the model needs a choice the defaults cannot make (vocoder, companion files).
    /// </summary>
    private async Task<ModelLoadRequest?> BuildRequestAsync(LibraryEntryViewModel item)
    {
        var panel = new LoadOptionsViewModel(item, _services, static _ => { }, static () => { });
        try
        {
            if (panel.NeedsChoices)
            {
                return null;
            }

            await panel.WeightProbe;
            return panel.ToRequest();
        }
        finally
        {
            panel.CloseCommand.Execute(null);
        }
    }

    private void ShowLoadStatus(LoadStatus status)
    {
        if (IsLoading)
        {
            Status = status.Text;
            Progress = status.Fraction;
        }
    }

    /// <summary>Cancels the running load.</summary>
    [RelayCommand]
    private void Cancel() => _loading?.Cancel();

    /// <summary>Hides the message of a failed load.</summary>
    [RelayCommand]
    private void Dismiss()
    {
        if (!IsLoading)
        {
            Status = "";
        }
    }

    private bool CanOpenOptions() => SelectedEntry is not null && !IsLoading;

    /// <summary>Opens the library's load panel for the chosen model (device, context, KV cache, companions ...).</summary>
    [RelayCommand(CanExecute = nameof(CanOpenOptions))]
    private void Options()
    {
        if (SelectedEntry is { } item)
        {
            _openOptions(item.Entry);
        }
    }
}
