using System.Collections.ObjectModel;
using System.Reflection;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using Sharplight.Hub;
using Sharplight.Runtime;
using Sharplight.Studio.Models;
using Sharplight.Audio;
using Sharplight.Studio.Services;
using Sharplight.Studio.Services.Audio;
using Sharplight.Studio.ViewModels.Models;
using Sharplight.Studio.ViewModels.Updates;

namespace Sharplight.Studio.ViewModels.Settings;

/// <summary>The settings page: appearance, storage, defaults, engine options and data.</summary>
internal sealed partial class SettingsPageViewModel : PageViewModel
{
    private static readonly Dictionary<string, string> s_featureDescriptions = new(StringComparer.Ordinal)
    {
        [DeviceFeatures.MatrixF16] = "Accelerated f16 matrix multiply",
        [DeviceFeatures.MatrixBF16] = "Accelerated bf16 matrix multiply",
        [DeviceFeatures.MatrixInt8] = "Accelerated int8 matrix multiply",
        [DeviceFeatures.MatrixFp8] = "Accelerated fp8 (E4M3) matrix multiply",
        [DeviceFeatures.MatrixWorkgroup] = "Workgroup-wide matrix multiply",
        [DeviceFeatures.Float16] = "Native f16 arithmetic in kernels",
        [DeviceFeatures.BFloat16] = "Native bf16 types in kernels",
        [DeviceFeatures.Float8] = "Native 8-bit float types in kernels",
        [DeviceFeatures.IntDot] = "Packed int8 dot products",
        [DeviceFeatures.SubgroupOps] = "Subgroup reductions and shuffles",
        [DeviceFeatures.SubgroupSizeControl] = "Pinned subgroup size",
        [DeviceFeatures.MemoryBudget] = "Live memory budget including other processes",
    };

    private readonly StudioServices _services;
    private bool _initializing;

    public SettingsPageViewModel(StudioServices services)
    {
        _services = services;
        Updates = new UpdatesViewModel(services);
        Storage = new StorageSettingsViewModel(services);
        CodingTools = new CodingToolsSettingsViewModel(services);
        Load();
        _initializing = true;
        SelectedTabIndex = Enum.TryParse<SettingsTab>(services.Settings.Current.SettingsTab, out var tab) ? (int)tab : 0;
        _initializing = false;
    }

    /// <summary>Index of the selected tab (see <see cref="SettingsTab"/>); remembered across restarts.</summary>
    [ObservableProperty]
    public partial int SelectedTabIndex { get; set; }

    /// <summary>The selected tab.</summary>
    public SettingsTab SelectedTab => (SettingsTab)SelectedTabIndex;

    /// <summary>Opens a tab (deep links such as Check for Updates and the storage notice).</summary>
    public void ShowTab(SettingsTab tab) => SelectedTabIndex = (int)tab;

    partial void OnSelectedTabIndexChanged(int value)
    {
        if (!_initializing)
        {
            _services.Settings.Update(current => current with { SettingsTab = ((SettingsTab)value).ToString() });
        }
    }

    /// <summary>Update checks: version, channel, automatic check and the pending update (shared with the update dialog).</summary>
    public UpdatesViewModel Updates { get; }

    /// <summary>Where everything is kept: portable, system or custom location, and changing it.</summary>
    public StorageSettingsViewModel Storage { get; }

    /// <summary>Claude Code, Codex CLI and OpenCode pointed at the server, and back.</summary>
    public CodingToolsSettingsViewModel CodingTools { get; }

    /// <inheritdoc/>
    public override string Title => "Settings";

    /// <inheritdoc/>
    public override string Icon => "IconSettings";

    /// <summary>Theme choices.</summary>
    public IReadOnlyList<ThemeChoice> Themes => ThemeChoice.All;

    /// <summary>Accent choices.</summary>
    public IReadOnlyList<AccentPalette> Accents => AccentPalette.All;

    /// <summary>KV cache choices.</summary>
    public IReadOnlyList<KvCacheChoice> KvCacheChoices => KvCacheChoice.All;

    /// <summary>The matrix precision choices.</summary>
    public IReadOnlyList<MatrixPrecisionChoice> MatrixPrecisionChoices => MatrixPrecisionChoice.All;

    /// <summary>Device features with their switches.</summary>
    public ObservableCollection<FeatureToggleViewModel> Features { get; } = [];

    /// <summary>The engine feature toggles set at startup.</summary>
    public ObservableCollection<EngineToggleViewModel> EngineToggles { get; } = [];

    /// <summary>The devices found.</summary>
    public IReadOnlyList<ComputeDeviceOption> Devices => _services.Runtime.Devices;

    /// <summary>The physical GPUs with the provider picker (Automatic, Vulkan, CUDA) and the provider in use.</summary>
    public ObservableCollection<GpuProviderViewModel> GpuProviders { get; } = [];

    /// <summary>The machine has a GPU, so the compute devices card is shown.</summary>
    public bool HasGpus => GpuProviders.Count > 0;

    /// <summary>Theme.</summary>
    [ObservableProperty]
    public partial ThemeChoice Theme { get; set; }

    /// <summary>Accent.</summary>
    [ObservableProperty]
    public partial AccentPalette Accent { get; set; }

    /// <summary>Model store location choices.</summary>
    public IReadOnlyList<StoreLocationChoice> StoreLocations => StoreLocationChoice.All;

    /// <summary>Where the model store is: with the other data (default), the system folder or <see cref="ModelsDirectory"/>.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(IsCustomStore))]
    public partial StoreLocationChoice StoreLocation { get; set; } = StoreLocationChoice.All[0];

    /// <summary>The custom store folder is in use, so its path can be edited.</summary>
    public bool IsCustomStore => StoreLocation.Value == ModelStoreLocation.Custom;

    /// <summary>The custom model store folder.</summary>
    [ObservableProperty]
    public partial string ModelsDirectory { get; set; } = "";

    /// <summary>The store in effect.</summary>
    [ObservableProperty]
    public partial string StoreRoot { get; set; } = "";

    /// <summary>Where <see cref="StoreRoot"/> comes from.</summary>
    [ObservableProperty]
    public partial string StoreRootSource { get; set; } = "";

    /// <summary>Hugging Face token.</summary>
    [ObservableProperty]
    public partial string HuggingFaceToken { get; set; } = "";

    /// <summary>The feed is offered (#2603: off for now): its channel, address and the model update check are shown.</summary>
    public bool IsFeedAvailable => _services.Feed.Enabled;

    /// <summary>The channels of the Sharplight model feed to pick from.</summary>
    public IReadOnlyList<FeedChannelChoice> FeedChannels => FeedChannelChoice.All;

    /// <summary>The model feed channel packages are listed and installed from.</summary>
    [ObservableProperty]
    public partial FeedChannelChoice FeedChannel { get; set; } = FeedChannelChoice.All[0];

    /// <summary>Address of the model feed; empty uses the official feed.</summary>
    [ObservableProperty]
    public partial string FeedUrl { get; set; } = "";

    /// <summary>The address the official feed is at.</summary>
    /// <summary>Check the feed for newer versions of installed models every day and badge the Models page.</summary>
    [ObservableProperty]
    public partial bool CheckModelUpdates { get; set; }

    public string DefaultFeedUrl => Services.Feed.FeedOptions.DefaultUrl;

    /// <summary>System prompt of new chats.</summary>
    [ObservableProperty]
    public partial string DefaultSystemPrompt { get; set; } = "";

    /// <summary>Thinking on by default.</summary>
    [ObservableProperty]
    public partial bool EnableThinking { get; set; }

    /// <summary>Default temperature.</summary>
    [ObservableProperty]
    public partial double Temperature { get; set; }

    /// <summary>Default top-p.</summary>
    [ObservableProperty]
    public partial double TopP { get; set; }

    /// <summary>Default top-k.</summary>
    [ObservableProperty]
    public partial double TopK { get; set; }

    /// <summary>Default min-p.</summary>
    [ObservableProperty]
    public partial double MinP { get; set; }

    /// <summary>Default answer limit.</summary>
    [ObservableProperty]
    public partial double MaxTokens { get; set; }

    /// <summary>Default device.</summary>
    [ObservableProperty]
    public partial ComputeDeviceOption? DefaultDevice { get; set; }

    /// <summary>Default context length.</summary>
    [ObservableProperty]
    public partial double ContextLength { get; set; }

    /// <summary>Default prompt chunk.</summary>
    [ObservableProperty]
    public partial double BatchTokens { get; set; }

    /// <summary>Default slots.</summary>
    [ObservableProperty]
    public partial double Slots { get; set; }

    /// <summary>Default KV cache type.</summary>
    [ObservableProperty]
    public partial KvCacheChoice KvCache { get; set; }

    /// <summary>Default CPU offload.</summary>
    [ObservableProperty]
    public partial bool CpuOffload { get; set; }

    /// <summary>Device memory kept free, MiB (used when <see cref="ReserveAutomatic"/> is off).</summary>
    [ObservableProperty]
    public partial double ReserveMiB { get; set; }

    /// <summary>Each device keeps its own reserve (<see cref="ResidencySettings.ReserveFor"/>) instead of <see cref="ReserveMiB"/>.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(ReserveText))]
    public partial bool ReserveAutomatic { get; set; }

    /// <summary>
    /// What each device keeps free with the current choice, e.g. <c>Apple M6 GPU (Metal): 512 MiB · CPU: 1 GiB</c> (one entry per physical
    /// device; the split choice is left out).
    /// </summary>
    public string ReserveText
    {
        get
        {
            var residency = new ResidencySettings { ReserveMiB = ReserveAutomatic ? null : Math.Max(0, (int)ReserveMiB) };
            var devices = Devices.Where(device => !device.IsSplit).GroupBy(device => device.GpuKey ?? device.Id).Select(group => group.First());
            return string.Join(" · ", devices.Select(device => $"{device.Name}: {ByteFormat.Format(residency.ReserveFor(device.PlacementReserveBytes))}"));
        }
    }

    /// <summary>Resident model limit (0 = none).</summary>
    [ObservableProperty]
    public partial double MaxLoadedModels { get; set; }

    /// <summary>Idle unload timeout in minutes (0 = never).</summary>
    [ObservableProperty]
    public partial double IdleUnloadMinutes { get; set; }

    /// <summary>Pin models loaded by hand.</summary>
    [ObservableProperty]
    public partial bool PinManualLoads { get; set; }

    /// <summary>Fit estimates count only free memory.</summary>
    [ObservableProperty]
    public partial bool FitAvailableMemoryOnly { get; set; }

    /// <summary>Load library models on demand.</summary>
    [ObservableProperty]
    public partial bool LoadOnDemand { get; set; }

    /// <summary>Default precision of the products of f32-weight matmuls; Reduced is the opt-in to faster, lower-precision math.</summary>
    [ObservableProperty]
    public partial MatrixPrecisionChoice MatrixPrecision { get; set; }

    /// <summary>Compile kernels after a download.</summary>
    [ObservableProperty]
    public partial bool PrecompileAfterDownload { get; set; }

    /// <summary>Threads of the CPU kernels; 0 = one per logical processor.</summary>
    [ObservableProperty]
    public partial double CpuThreads { get; set; }

    /// <summary>Register the experimental WebGPU provider (from the next start).</summary>
    [ObservableProperty]
    public partial bool WebGpuProvider { get; set; }

    /// <summary>Whether this package ships the WebGPU provider (the setting is shown only then).</summary>
    public bool WebGpuProviderShipped => Sharplight.Studio.Services.Runtime.StudioProviderExtensions.ShipsWebGpu;

    /// <summary>Keep compiled kernels in the compilation cache of the storage location.</summary>
    [ObservableProperty]
    public partial bool UseCompilationCache { get; set; }

    /// <summary>Keep the source files after converting.</summary>
    [ObservableProperty]
    public partial bool KeepSourceFiles { get; set; }

    /// <summary>Use the system's title bar instead of Studio's own one.</summary>
    [ObservableProperty]
    public partial bool UseSystemTitleBar { get; set; }

    /// <summary>Audio output choices: the system default and the devices found.</summary>
    public IReadOnlyList<AudioDeviceChoice> OutputDevices { get; private set; } = [AudioDeviceChoice.SystemDefault];

    /// <summary>Microphone choices: the system default and the devices found.</summary>
    public IReadOnlyList<AudioDeviceChoice> InputDevices { get; private set; } = [AudioDeviceChoice.SystemDefault];

    /// <summary>The device Studio plays audio through.</summary>
    [ObservableProperty]
    public partial AudioDeviceChoice SelectedOutputDevice { get; set; } = AudioDeviceChoice.SystemDefault;

    /// <summary>The microphone Studio records.</summary>
    [ObservableProperty]
    public partial AudioDeviceChoice SelectedInputDevice { get; set; } = AudioDeviceChoice.SystemDefault;

    /// <summary>The audio backend in use, or why there is none.</summary>
    public string AudioStatus => _services.AudioDevices.IsAvailable ? $"Audio backend: {_services.AudioDevices.Description}." : _services.AudioDevices.Description;

    /// <summary>Feedback of the last action.</summary>
    [ObservableProperty]
    public partial string? Message { get; set; }

    /// <summary>App version.</summary>
    public string Version => typeof(SettingsPageViewModel).Assembly.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion.Split('+')[0] ?? "dev";

    /// <summary>The third-party software Studio ships or is built on (#1243).</summary>
    public IReadOnlyList<ThirdPartyCredit> Credits => ThirdPartyCredits.All;

    /// <summary>The repository's overview of the vendored and built third-party sources.</summary>
    public string ThirdPartyNoticesUrl => ThirdPartyCredits.NoticesUrl;

    /// <summary>.NET runtime.</summary>
    public string Runtime => System.Runtime.InteropServices.RuntimeInformation.FrameworkDescription;

    /// <summary>Features disabled through <c>SHARPLIGHT_DISABLE_FEATURES</c>.</summary>
    public string EnvironmentDisabled
    {
        get
        {
            var effective = DeviceFeatures.Effective(new HashSet<string>(DeviceFeatures.All, StringComparer.OrdinalIgnoreCase));
            var disabled = DeviceFeatures.All.Where(feature => !effective.Contains(feature)).ToList();
            return disabled.Count == 0 ? "" : "Disabled by SHARPLIGHT_DISABLE_FEATURES: " + string.Join(", ", disabled);
        }
    }

    /// <summary>Shows the store settings again (they can change outside this page, e.g. by the store migration offer).</summary>
    public override Task ActivateAsync()
    {
        _initializing = true;
        var settings = _services.Settings.Current;
        StoreLocation = StoreLocationChoice.Get(Services.Settings.StoreLocation.Effective(settings));
        ModelsDirectory = settings.ModelsDirectory ?? "";
        RefreshStore();
        _initializing = false;
        Storage.Reset();
        return Task.CompletedTask;
    }

    partial void OnThemeChanged(ThemeChoice value)
    {
        Save();
        if (!_initializing)
        {
            _services.Theme.Apply(value.Value, Accent.Name);
        }
    }

    partial void OnAccentChanged(AccentPalette value)
    {
        Save();
        if (!_initializing)
        {
            _services.Theme.Apply(Theme.Value, value.Name);
        }
    }

    partial void OnStoreLocationChanged(StoreLocationChoice value) => Save();

    partial void OnModelsDirectoryChanged(string value) => Save();

    partial void OnHuggingFaceTokenChanged(string value) => Save();

    partial void OnFeedChannelChanged(FeedChannelChoice value) => Save();

    partial void OnFeedUrlChanged(string value) => Save();

    partial void OnCheckModelUpdatesChanged(bool value) => Save();

    partial void OnDefaultSystemPromptChanged(string value) => Save();

    partial void OnEnableThinkingChanged(bool value) => Save();

    partial void OnTemperatureChanged(double value) => Save();

    partial void OnTopPChanged(double value) => Save();

    partial void OnTopKChanged(double value) => Save();

    partial void OnMinPChanged(double value) => Save();

    partial void OnMaxTokensChanged(double value) => Save();

    partial void OnDefaultDeviceChanged(ComputeDeviceOption? value) => Save();

    partial void OnContextLengthChanged(double value) => Save();

    partial void OnBatchTokensChanged(double value) => Save();

    partial void OnSlotsChanged(double value) => Save();

    partial void OnKvCacheChanged(KvCacheChoice value) => Save();

    partial void OnCpuOffloadChanged(bool value) => Save();

    partial void OnMatrixPrecisionChanged(MatrixPrecisionChoice value) => Save();

    partial void OnReserveMiBChanged(double value)
    {
        OnPropertyChanged(nameof(ReserveText));
        Save();
    }

    partial void OnReserveAutomaticChanged(bool value) => Save();

    partial void OnMaxLoadedModelsChanged(double value) => Save();

    partial void OnIdleUnloadMinutesChanged(double value) => Save();

    partial void OnPinManualLoadsChanged(bool value) => Save();
    partial void OnFitAvailableMemoryOnlyChanged(bool value) => Save();

    partial void OnLoadOnDemandChanged(bool value) => Save();

    partial void OnPrecompileAfterDownloadChanged(bool value) => Save();

    partial void OnUseCompilationCacheChanged(bool value) => Save();

    partial void OnCpuThreadsChanged(double value) => Save();

    partial void OnWebGpuProviderChanged(bool value) => Save();

    partial void OnKeepSourceFilesChanged(bool value) => Save();

    partial void OnUseSystemTitleBarChanged(bool value) => Save();

    partial void OnSelectedOutputDeviceChanged(AudioDeviceChoice value) => Save();

    partial void OnSelectedInputDeviceChanged(AudioDeviceChoice value) => Save();

    [RelayCommand]
    private async Task BrowseModelsDirectoryAsync()
    {
        var folder = await _services.Platform.PickFolderAsync("Model store");
        if (folder is not null)
        {
            ModelsDirectory = folder;
            StoreLocation = StoreLocationChoice.Get(ModelStoreLocation.Custom);
        }
    }

    [RelayCommand]
    private void ResetModelsDirectory() => StoreLocation = StoreLocationChoice.Get(ModelStoreLocation.Application);

    [RelayCommand]
    private void OpenModelsDirectory()
    {
        try
        {
            Directory.CreateDirectory(StoreRoot);
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            Message = $"Cannot create {StoreRoot}: {error.Message}";
            return;
        }

        _services.Platform.Open(StoreRoot);
    }

    /// <summary>The folder with Studio's log files (follows the storage mode).</summary>
    public string LogsDirectory => _services.StorageLocation.Current.LogsDirectory;

    /// <summary>Opens a third-party project's page.</summary>
    [RelayCommand]
    private void OpenCreditLink(string? url)
    {
        if (!string.IsNullOrEmpty(url))
        {
            _services.Platform.Open(url);
        }
    }

    [RelayCommand]
    private void OpenLogsDirectory()
    {
        try
        {
            Directory.CreateDirectory(LogsDirectory);
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            Message = $"Cannot create {LogsDirectory}: {error.Message}";
            return;
        }

        _services.Platform.Open(LogsDirectory);
    }

    [RelayCommand]
    private void ResetDefaults()
    {
        var defaults = new AppSettings();
        _services.Settings.Update(current => current with
        {
            DefaultLoad = defaults.DefaultLoad,
            DefaultSampling = defaults.DefaultSampling,
            DefaultSystemPrompt = defaults.DefaultSystemPrompt,
            EnableThinking = defaults.EnableThinking,
            DisabledFeatures = [],
            FeatureToggles = defaults.FeatureToggles,
        });
        Load();
        Message = "Defaults restored.";
    }

    [RelayCommand]
    private void AddEngineToggle() => EngineToggles.Add(new EngineToggleViewModel("", "", Save, RemoveEngineToggle));

    private void RemoveEngineToggle(EngineToggleViewModel row)
    {
        EngineToggles.Remove(row);
        Save();
    }

    /// <summary>The valid rows by the name as typed; of rows naming the same toggle the last one counts.</summary>
    private Dictionary<string, string> ReadEngineToggles()
    {
        var toggles = new Dictionary<string, string>();
        foreach (var row in EngineToggles.Where(row => FeatureToggles.IsValidName(row.Name)))
        {
            string name = row.Name.Trim();
            string canonical = FeatureToggles.ParseAssignment(name + "=").Key;
            foreach (var other in toggles.Keys.Where(key => FeatureToggles.ParseAssignment(key + "=").Key == canonical).ToList())
            {
                toggles.Remove(other);
            }

            toggles[name] = (row.Value ?? "").Trim();
        }

        return toggles;
    }

    [RelayCommand]
    private async Task ClearStatisticsAsync()
    {
        await _services.Stats.ClearAsync();
        Message = "Statistics cleared.";
    }

    private void Load()
    {
        _initializing = true;
        var settings = _services.Settings.Current;
        Theme = ThemeChoice.All.First(choice => choice.Value == settings.Theme);
        Accent = AccentPalette.Get(settings.Accent);
        StoreLocation = StoreLocationChoice.Get(Services.Settings.StoreLocation.Effective(settings));
        ModelsDirectory = settings.ModelsDirectory ?? "";
        HuggingFaceToken = settings.HuggingFaceToken ?? "";
        FeedChannel = FeedChannelChoice.For(settings.FeedChannel);
        FeedUrl = settings.FeedUrl ?? "";
        CheckModelUpdates = settings.CheckModelUpdates;
        DefaultSystemPrompt = settings.DefaultSystemPrompt;
        EnableThinking = settings.EnableThinking;
        var sampling = settings.DefaultSampling;
        Temperature = sampling.Temperature;
        TopP = sampling.TopP;
        TopK = sampling.TopK;
        MinP = sampling.MinP;
        MaxTokens = sampling.MaxTokens;
        var load = settings.DefaultLoad;
        DefaultDevice = Devices.FirstOrDefault(device => device.Id == load.DeviceId) ?? Devices.FirstOrDefault();
        ContextLength = load.ContextLength;
        BatchTokens = load.BatchTokens;
        Slots = load.Slots;
        KvCache = KvCacheChoice.For(load.KvCacheType);
        CpuOffload = load.CpuOffload;
        MatrixPrecision = MatrixPrecisionChoice.All.FirstOrDefault(choice => choice.Value == load.MatrixPrecision) ?? MatrixPrecisionChoice.All[0];
        var residency = settings.Residency;
        ReserveAutomatic = residency.ReserveMiB is null;
        // Automatic: the field starts at the old flat default for a user who turns it off.
        ReserveMiB = residency.ReserveMiB ?? 1024;
        MaxLoadedModels = residency.MaxLoadedModels;
        IdleUnloadMinutes = residency.IdleUnloadMinutes;
        PinManualLoads = residency.PinManualLoads;
        FitAvailableMemoryOnly = residency.FitAvailableMemoryOnly;
        LoadOnDemand = residency.LoadOnDemand;
        PrecompileAfterDownload = settings.PrecompileAfterDownload;
        UseCompilationCache = settings.UseCompilationCache;
        CpuThreads = settings.CpuThreads;
        WebGpuProvider = settings.WebGpuProvider;
        KeepSourceFiles = settings.KeepSourceFiles;
        UseSystemTitleBar = settings.UseSystemTitleBar;
        OutputDevices = AudioDeviceChoice.List(_services.AudioDevices, AudioDeviceKind.Playback);
        InputDevices = AudioDeviceChoice.List(_services.AudioDevices, AudioDeviceKind.Capture);
        SelectedOutputDevice = OutputDevices.FirstOrDefault(choice => choice.Name == settings.AudioOutputDevice) ?? AudioDeviceChoice.SystemDefault;
        SelectedInputDevice = InputDevices.FirstOrDefault(choice => choice.Name == settings.AudioInputDevice) ?? AudioDeviceChoice.SystemDefault;
        Features.Clear();
        var disabled = settings.DisabledFeatures.ToHashSet(StringComparer.OrdinalIgnoreCase);
        foreach (var feature in DeviceFeatures.All)
        {
            Features.Add(new FeatureToggleViewModel(feature, s_featureDescriptions.GetValueOrDefault(feature, feature), !disabled.Contains(feature), Save));
        }

        EngineToggles.Clear();
        foreach (var (name, value) in settings.FeatureToggles ?? new Dictionary<string, string>())
        {
            EngineToggles.Add(new EngineToggleViewModel(name, value ?? "", Save, RemoveEngineToggle));
        }

        GpuProviders.Clear();
        foreach (var gpu in _services.Runtime.Gpus)
        {
            GpuProviders.Add(new GpuProviderViewModel(gpu, OnProviderChosen));
        }

        OnPropertyChanged(nameof(HasGpus));
        RefreshStore();
        _initializing = false;
    }

    /// <summary>
    /// A GPU's provider was picked: it is saved by the GPU's identity, and the default device follows when it is an entry of that GPU
    /// (so the choice takes effect for every load that names no provider itself).
    /// </summary>
    private void OnProviderChosen(GpuProviderViewModel row, ProviderChoice choice)
    {
        _services.Settings.Update(current =>
        {
            var choices = new Dictionary<string, ProviderChoice>(current.DeviceProviders);
            if (choice == ProviderChoice.Automatic)
            {
                choices.Remove(row.Key);
            }
            else
            {
                choices[row.Key] = choice;
            }

            return current with { DeviceProviders = choices };
        });
        var gpu = _services.Runtime.Gpus.FirstOrDefault(candidate => candidate.Key == row.Key);
        if (gpu is null)
        {
            return;
        }

        row.Refresh(gpu);
        // The device list changes order: the picker must not save the selection it loses and regains while it reloads.
        var previous = DefaultDevice;
        bool following = previous?.GpuKey == row.Key;
        _initializing = true;
        OnPropertyChanged(nameof(Devices));
        DefaultDevice = following ? Devices.FirstOrDefault(device => device.Id == gpu.Effective.Id) ?? previous : previous;
        _initializing = false;
        if (following)
        {
            Save();
        }
    }

    private void RefreshStore()
    {
        StoreRoot = _services.Settings.StoreRoot;
        StoreRootSource = _services.Settings.StoreRootSource;
        Storage.Refresh();
    }

    private void Save()
    {
        if (_initializing)
        {
            return;
        }

        _services.Settings.Update(current => current with
        {
            Theme = Theme.Value,
            Accent = Accent.Name,
            // Never chosen and still the default: stays unset, so the store is reported as the default.
            ModelsLocation = current.ModelsLocation is null && Services.Settings.StoreLocation.ToStoreSettings(current) is null
                && StoreLocation.Value == ModelStoreLocation.Application
                ? null
                : StoreLocation.Value,
            ModelsDirectory = string.IsNullOrWhiteSpace(ModelsDirectory) ? null : ModelsDirectory.Trim(),
            HuggingFaceToken = string.IsNullOrWhiteSpace(HuggingFaceToken) ? null : HuggingFaceToken.Trim(),
            FeedChannel = FeedChannel.Value == Services.Feed.FeedOptions.Stable ? null : FeedChannel.Value,
            FeedUrl = string.IsNullOrWhiteSpace(FeedUrl) ? null : FeedUrl.Trim(),
            CheckModelUpdates = CheckModelUpdates,
            DefaultSystemPrompt = DefaultSystemPrompt,
            EnableThinking = EnableThinking,
            DefaultSampling = current.DefaultSampling with
            {
                Temperature = Math.Clamp(Temperature, 0, 2),
                TopP = Math.Clamp(TopP, 0, 1),
                TopK = Math.Max(0, (int)TopK),
                MinP = Math.Clamp(MinP, 0, 1),
                MaxTokens = Math.Max(0, (int)MaxTokens),
            },
            DefaultLoad = current.DefaultLoad with
            {
                DeviceId = DefaultDevice?.Id,
                ContextLength = Math.Max(256, (int)ContextLength),
                BatchTokens = Math.Max(16, (int)BatchTokens),
                Slots = Math.Max(1, (int)Slots),
                KvCacheType = KvCache.Value,
                CpuOffload = CpuOffload,
                MatrixPrecision = MatrixPrecision.Value,
            },
            Residency = current.Residency with
            {
                ReserveMiB = ReserveAutomatic ? null : Math.Max(0, (int)ReserveMiB),
                MaxLoadedModels = Math.Max(0, (int)MaxLoadedModels),
                IdleUnloadMinutes = Math.Max(0, (int)IdleUnloadMinutes),
                PinManualLoads = PinManualLoads,
                FitAvailableMemoryOnly = FitAvailableMemoryOnly,
                LoadOnDemand = LoadOnDemand,
            },
            DisabledFeatures = [.. Features.Where(feature => !feature.IsEnabled).Select(feature => feature.Name)],
            FeatureToggles = ReadEngineToggles(),
            PrecompileAfterDownload = PrecompileAfterDownload,
            UseCompilationCache = UseCompilationCache,
            CpuThreads = Math.Max(0, (int)CpuThreads),
            WebGpuProvider = WebGpuProvider,
            KeepSourceFiles = KeepSourceFiles,
            UseSystemTitleBar = UseSystemTitleBar,
            AudioOutputDevice = SelectedOutputDevice.Name,
            AudioInputDevice = SelectedInputDevice.Name,
        });
        RefreshStore();
    }
}
