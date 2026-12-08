using Sharplight.Hub;

namespace Sharplight.Studio.Models;

/// <summary>Everything the user configures, persisted as JSON in the app's configuration directory.</summary>
internal sealed record AppSettings
{
    /// <summary>
    /// Where the model store is: with the other data (the storage layout's <c>models</c> folder), the system folder or
    /// <see cref="ModelsDirectory"/>. Null when never chosen: a custom folder when <see cref="ModelsDirectory"/> is set (settings of
    /// earlier versions), else the default (with the other data). <c>--models-dir</c> and <c>SHARPLIGHT_MODELS</c> take precedence.
    /// </summary>
    public ModelStoreLocation? ModelsLocation { get; init; }

    /// <summary>The custom model store directory (<see cref="ModelStoreLocation.Custom"/>).</summary>
    public string? ModelsDirectory { get; init; }

    /// <summary>The offer to move the models of a previous store (the system store or the portable store) was answered; it is made once.</summary>
    public bool StoreMigrationAnswered { get; init; }

    /// <summary>
    /// Hugging Face access token for gated and private repositories; null uses <c>HF_TOKEN</c>. Studio has no secret-storage
    /// abstraction (OS keyring) yet, so the token is kept in the settings file as plain text; it is sent only to huggingface.co
    /// (<c>HubRequests.Get</c> attaches it to the Hub's own host alone, never to the CDN a download redirects to).
    /// </summary>
    public string? HuggingFaceToken { get; init; }

    /// <summary>Colour theme.</summary>
    public AppTheme Theme { get; init; } = AppTheme.Dark;

    /// <summary>Key of the accent palette (see <c>AccentPalette</c>).</summary>
    public string Accent { get; init; } = "Violet";

    /// <summary>Defaults for loading models.</summary>
    public LoadSettings DefaultLoad { get; init; } = new();

    /// <summary>Defaults for new conversations.</summary>
    public SamplingSettings DefaultSampling { get; init; } = new();

    /// <summary>System prompt of new conversations.</summary>
    public string DefaultSystemPrompt { get; init; } = "You are a helpful assistant.";

    /// <summary>Let reasoning models think before answering by default.</summary>
    public bool EnableThinking { get; init; } = true;

    /// <summary>
    /// The provider chosen per physical GPU (Settings &gt; Engine &gt; Compute devices), by GPU identity (<c>ComputeDeviceOption.GpuKey</c>).
    /// A GPU without an entry is <see cref="ProviderChoice.Automatic"/>.
    /// </summary>
    public IReadOnlyDictionary<string, ProviderChoice> DeviceProviders { get; init; } = new Dictionary<string, ProviderChoice>();

    /// <summary>Device features never to use (provider-neutral names such as <c>matrix_f16</c>).</summary>
    public IReadOnlyList<string> DisabledFeatures { get; init; } = [];

    /// <summary>Threads of the CPU kernels (CPU loads and CPU offload); 0 = the engine's default, one per logical processor. Applies from the next start.</summary>
    public int CpuThreads { get; init; }

    /// <summary>
    /// Registers the experimental WebGPU provider (wgpu-native, #2185) after Vulkan and CUDA, in the packages that ship it (linux-x64,
    /// linux-arm64, win-x64, osx-arm64). Off by default. Applies from the next start.
    /// </summary>
    public bool WebGpuProvider { get; init; }

    /// <summary>Engine feature toggles (<c>Sharplight.Runtime.FeatureToggles</c>, names without the <c>SHARPLIGHT_</c> prefix or with it), set when Studio starts.</summary>
    public IReadOnlyDictionary<string, string> FeatureToggles { get; init; } = new Dictionary<string, string>();

    /// <summary>
    /// Frame the main window with the system's title bar instead of Studio's own one (which is used only where the window manager
    /// moves and resizes windows on request).
    /// </summary>
    public bool UseSystemTitleBar { get; init; }

    /// <summary>The ids of the navigation groups the user collapsed (<c>NavigationGroupViewModel.Id</c>); a group not listed is expanded.</summary>
    public IReadOnlyList<string> CollapsedNavigationGroups { get; init; } = [];

    /// <summary>The user folded the navigation to a rail of group icons (a narrow window shows the rail regardless).</summary>
    public bool CompactNavigation { get; init; }

    /// <summary>The tab of the Settings page that was open last (a name of the settings tab enumeration).</summary>
    public string? SettingsTab { get; init; }

    /// <summary>Name of the audio output device Studio plays through; null uses the system default (also when the device is gone).</summary>
    public string? AudioOutputDevice { get; init; }

    /// <summary>Name of the microphone Studio records; null uses the system default (also when the device is gone).</summary>
    public string? AudioInputDevice { get; init; }

    /// <summary>Playback volume of every audio player in Studio (0 to 1, a position on the volume slider, not a linear gain).</summary>
    public double PlaybackVolume { get; init; } = 1;

    /// <summary>Every audio player in Studio is muted.</summary>
    public bool PlaybackMuted { get; init; }

    /// <summary>Discover lists only repositories and quantizations whose compatibility badge is <c>Supported</c>.</summary>
    public bool ShowOnlySupported { get; init; }

    /// <summary>The filters and sort order of Discover.</summary>
    public DiscoverFilterSettings Discover { get; init; } = new();

    /// <summary>Compile the GPU kernels into a package right after it was downloaded and converted.</summary>
    public bool PrecompileAfterDownload { get; init; } = true;

    /// <summary>
    /// Keep compiled kernels and driver pipeline caches in the per-user compilation cache, so models that are not precompiled load fast
    /// from the second time on. Off: nothing is read from or written to the cache.
    /// </summary>
    public bool UseCompilationCache { get; init; } = true;

    /// <summary>Keep the downloaded source files next to the converted package.</summary>
    public bool KeepSourceFiles { get; init; }

    /// <summary>Local model files and packages added to the library (outside the store).</summary>
    public IReadOnlyList<string> LocalModels { get; init; } = [];

    /// <summary>
    /// The companion files last loaded with a transformer-only model file (FLUX / SD3 / Qwen-Image transformers, the MiniMax H3 video
    /// transformer): model path → auxiliary role → file. The load panel fills them in again when they still exist.
    /// </summary>
    public IReadOnlyDictionary<string, Dictionary<string, string>> ModelCompanions { get; init; } = new Dictionary<string, Dictionary<string, string>>();

    /// <summary>Sampling presets saved by the user (the built-in ones are not stored).</summary>
    public IReadOnlyList<SamplingPreset> Presets { get; init; } = [];

    /// <summary>Memory reserve, resident model limit, idle unloading and on-demand loading.</summary>
    public ResidencySettings Residency { get; init; } = new();

    /// <summary>The models the chat uses for dictation, reading answers aloud and image generation.</summary>
    public VoiceSettings Voice { get; init; } = new();

    /// <summary>Endpoint settings.</summary>
    public ServerSettings Server { get; init; } = new();

    /// <summary>Coding tools (Claude Code, Codex CLI, OpenCode) pointed at the server.</summary>
    public CodingToolsSettings CodingTools { get; init; } = new();

    /// <summary>Downloads not finished when the app closed; running ones resume at the next start, paused ones stay paused.</summary>
    public IReadOnlyList<PendingDownload> Downloads { get; init; } = [];

    /// <summary>The first-run welcome flow was finished or skipped; it is offered on start only while this is false and the library is empty.</summary>
    public bool FirstRunDone { get; init; }

    /// <summary>Check for a new Studio version at startup and every few hours (installed builds only).</summary>
    public bool AutoCheckForUpdates { get; init; } = true;

    /// <summary>When the last update check finished (successfully or not); null when none ran.</summary>
    public DateTimeOffset? LastUpdateCheck { get; init; }

    /// <summary>
    /// Update feed URL that replaces the one baked into the build; null keeps it. The <c>SHARPLIGHT_STUDIO_UPDATE_URL</c>
    /// environment variable still takes precedence.
    /// </summary>
    public string? UpdateUrl { get; init; }

    /// <summary>
    /// The update channel the user chose: <c>stable</c> or <c>unstable</c> (preview builds). Null follows the channel the installed
    /// build came from.
    /// </summary>
    public string? UpdateChannel { get; init; }

    /// <summary>Address of the Sharplight model feed that replaces the official one; null or empty uses <c>https://download.sharplight.dev/models</c>.</summary>
    public string? FeedUrl { get; init; }

    /// <summary>The catalog entries whose licence notice the user dismissed (shown once per model).</summary>
    public IReadOnlyList<string> DismissedLicenseNotices { get; init; } = [];

    /// <summary>The licences the user accepted before a download (asked once per model and version of its terms).</summary>
    public IReadOnlyList<AcceptedLicense> AcceptedLicenses { get; init; } = [];

    /// <summary>The model feed channel, <c>stable</c> or <c>unstable</c>; null is <c>stable</c>.</summary>
    public string? FeedChannel { get; init; }

    /// <summary>Check the model feed for newer versions of installed packages now and then, and show their number on the Models item of the navigation.</summary>
    public bool CheckModelUpdates { get; init; }

    /// <summary>Hours between two checks of <see cref="CheckModelUpdates"/>.</summary>
    public int ModelUpdateIntervalHours { get; init; } = 24;

    /// <summary>When the model feed was last checked for newer versions; null when it never was.</summary>
    public DateTimeOffset? LastModelUpdateCheck { get; init; }
}
