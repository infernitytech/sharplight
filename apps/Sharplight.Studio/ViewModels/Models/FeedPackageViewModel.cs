using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using Sharplight.Hosting.Fit;
using Sharplight.ModelFeed;
using Sharplight.ModelFeed.Index;
using Sharplight.ModelFeed.Resolution;
using Sharplight.ModelFeed.Versioning;
using Sharplight.Runtime;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services.Fit;

namespace Sharplight.Studio.ViewModels.Models;

/// <summary>A package of the model feed in Discover: what it is, whether it fits and installs here, and whether it is installed.</summary>
internal sealed partial class FeedPackageViewModel : ObservableObject
{
    public FeedPackageViewModel(FeedPackageSummary summary, CompatibilityEnvironment environment, bool verified)
    {
        Summary = summary;
        IsVerified = verified;
        KindInfo = ModelKindCatalog.For(summary.Model?.Kind ?? "");
        IncompatibleReasons = PackageCompatibility.Check(summary.Requirements, environment);
        SearchText = string.Join(' ', [Name, Id, summary.Display?.Family ?? "", summary.Display?.Variant ?? "", summary.Model?.Architecture ?? "", summary.Model?.Kind ?? "",
            .. summary.Display?.Tags ?? [], .. summary.Model?.Tasks ?? []]);
    }

    /// <summary>The listing entry.</summary>
    public FeedPackageSummary Summary { get; }

    /// <summary>The package id (<c>qwen3-0.6b.q8-0-gguf</c>).</summary>
    public string Id => Summary.Id;

    /// <summary>The display name, else the id.</summary>
    public string Name => Summary.Display?.Name ?? Summary.Id;

    /// <summary>Variant label, e.g. <c>Q8_0 GGUF</c>, or empty.</summary>
    public string Variant => Summary.Display?.Variant ?? "";

    /// <summary>The name and variant in one line.</summary>
    public string Title => Variant.Length == 0 ? Name : $"{Name} · {Variant}";

    /// <summary>One-sentence description, or empty.</summary>
    public string Description => Summary.Display?.Summary ?? "";

    /// <summary>The latest version listed in the channel.</summary>
    public string Version => Summary.LatestVersion;

    /// <summary>The download size.</summary>
    public string Size => ByteFormat.Format(Summary.Size);

    /// <summary>How the kind is presented.</summary>
    public ModelKindInfo KindInfo { get; }

    /// <summary>The kind's name.</summary>
    public string KindTitle => KindInfo.Title;

    /// <summary>The kind's icon resource key.</summary>
    public string KindIcon => KindInfo.Icon;

    /// <summary>The kind id (for the task filter).</summary>
    public string Kind => Summary.Model?.Kind ?? "";

    /// <summary>The index and key set were verified against the trusted key (every package of a feed listing is signed).</summary>
    public bool IsVerified { get; }

    /// <summary>The license name, or empty.</summary>
    public string License => Summary.License?.Name ?? Summary.License?.Spdx ?? "";

    /// <summary>The model's publisher, or empty.</summary>
    public string Publisher => Summary.Publisher?.Name ?? "";

    /// <summary>
    /// Architecture, quantization, bits per weight, parameter count and the quality against the reference precision, e.g.
    /// <c>qwen3 · Q8_0 · 8.5 bits per weight · 596M parameters · near-lossless vs BF16: Practically identical to BF16.</c>
    /// </summary>
    public string Details => string.Join(" · ", new[]
    {
        Summary.Model?.Architecture,
        Summary.Model?.Quantization,
        Summary.Group?.BitsPerWeight is { } bits ? $"{bits:0.#} bits per weight" : null,
        Summary.Model?.Parameters is { } parameters ? $"{ByteFormat.Count(parameters)} parameters" : null,
        Summary.Group?.Quality is { } quality ? $"{quality}{(Summary.Group.Reference is { } reference ? $" vs {reference}" : "")}{(Summary.Group.QualityNote is { } note ? $": {note}" : "")}" : null,
    }.Where(part => !string.IsNullOrEmpty(part)));

    /// <summary>The feed's informal ratings (docs/model-feed.md "Ratings"), or null when the package is not rated. Hints only: nothing is gated on them.</summary>
    public PackageRatings? Ratings => Summary.Ratings is { IsEmpty: false } ratings ? ratings : null;

    /// <summary>The open-ended quality score (100 = the best open models of their kind at the end of 2026), or null.</summary>
    public double? QualityScore => Ratings?.Quality;

    /// <summary>The package has a quality score.</summary>
    public bool HasQualityScore => QualityScore is not null;

    /// <summary>The quality score as a plain number, e.g. <c>87</c> or <c>112.5</c> (no stars: the scale has no top), or empty.</summary>
    public string QualityScoreText => QualityScore is { } quality ? quality.ToString("0.#", System.Globalization.CultureInfo.InvariantCulture) : "";

    /// <summary>The speed rating on the closed 1-5 scale (5 = fastest), or null.</summary>
    public int? Speed => Ratings?.Speed is { } speed && PackageSpeedRatings.Label(speed) is not null ? speed : null;

    /// <summary>The package has a speed rating.</summary>
    public bool HasSpeed => Speed is not null;

    /// <summary>The speed as a five-segment meter, e.g. <c>●●●●○</c>, or empty.</summary>
    public string SpeedMeter => Speed is { } speed ? new string('●', speed) + new string('○', PackageSpeedRatings.Max - speed) : "";

    /// <summary>The speed's label, e.g. <c>fast</c>, or empty.</summary>
    public string SpeedText => Speed is { } speed ? PackageSpeedRatings.Label(speed)! : "";

    /// <summary>A quality score or a speed rating is shown (the list's badge).</summary>
    public bool HasScores => HasQualityScore || HasSpeed;

    /// <summary>The feed rates the package (scores or only a note; the details' section).</summary>
    public bool HasRatings => Ratings is not null;

    /// <summary>The feed's note on the ratings, or empty.</summary>
    public string RatingsNote => Ratings?.Note ?? "";

    /// <summary>The ratings in one line, e.g. <c>Quality 87 · Speed 4/5 (fast)</c>, or empty.</summary>
    public string RatingsText => string.Join(" · ", new[]
    {
        HasQualityScore ? $"Quality {QualityScoreText}" : null,
        Speed is { } speed ? $"Speed {speed}/{PackageSpeedRatings.Max} ({SpeedText})" : null,
    }.Where(part => part is not null));

    /// <summary>The tooltip of the ratings: the feed's note, then what the numbers mean; empty without ratings.</summary>
    public string RatingsToolTip => !HasRatings ? "" : string.Join("\n", new[]
    {
        Ratings?.Note,
        HasQualityScore ? $"Quality is an informal, open-ended score: {PackageRatings.QualityAnchor:0} is the best open models of their kind at the end of 2026, newer models score higher. Compare it within one task only." : null,
        HasSpeed ? $"Speed {Speed}/{PackageSpeedRatings.Max} is a rough hint of how fast it feels on hardware it fits comfortably." : null,
    }.Where(part => !string.IsNullOrEmpty(part)));

    /// <summary>The model this package is a variant of (the feed's group id, else the package id): variants of one model are listed together.</summary>
    public string ModelId => Summary.Group?.Id ?? Summary.Id;

    /// <summary>Sort key of the variant within its model: bits per weight, else the download size.</summary>
    public double VariantOrder => Summary.Group?.BitsPerWeight ?? Summary.Size / 1e12;

    /// <summary>The feed marks this variant as the one to offer first for its model.</summary>
    public bool IsRecommended => Summary.Group?.Recommended == true;

    /// <summary>Only the architecture or another variant of the model was compared with the reference, not this variant's files.</summary>
    public bool IsPartial => string.Equals(Summary.Verification?.Level, "partial", StringComparison.Ordinal);

    /// <summary>What the partial verification covers, or empty.</summary>
    public string PartialText => IsPartial ? Summary.Verification?.Summary ?? "Partially verified." : "";

    /// <summary>The packages this one installs with (required dependencies), one per line.</summary>
    public IReadOnlyList<string> Dependencies => [.. Summary.Dependencies.Where(dependency => dependency.IsRequired).Select(dependency => dependency.Id)];

    /// <summary>The package has required dependencies.</summary>
    public bool HasDependencies => Dependencies.Count > 0;

    /// <summary>Capability and tag badges.</summary>
    public IReadOnlyList<string> Tags => Summary.Display?.Tags ?? [];

    /// <summary>The text the filter searches.</summary>
    public string SearchText { get; }

    /// <summary>Why this host cannot install it (version or format requirements); empty when it can.</summary>
    public IReadOnlyList<string> IncompatibleReasons { get; }

    /// <summary>The package can be installed here.</summary>
    public bool IsInstallable => IncompatibleReasons.Count == 0 && !IsYanked;

    /// <summary>The listing says why it cannot be installed.</summary>
    public bool IsBlocked => !IsInstallable;

    /// <summary>The reason it cannot be installed.</summary>
    public string BlockedText => IsYanked ? $"Withdrawn by the publisher: {Summary.State?.Yanked?.Reason}".TrimEnd(' ', ':') : "This package " + string.Join("; ", IncompatibleReasons);

    /// <summary>The publisher withdrew the latest version.</summary>
    public bool IsYanked => Summary.State?.Yanked is not null;

    /// <summary>The package is deprecated (still installable).</summary>
    public bool IsDeprecated => Summary.State?.Deprecated is not null;

    /// <summary>The deprecation notice, or empty.</summary>
    public string DeprecationText => Summary.State?.Deprecated?.Reason ?? "Deprecated by the publisher.";

    /// <summary>The version in the model store, or null when it is not installed.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(IsInstalled), nameof(HasUpdate), nameof(InstallText), nameof(InstalledText))]
    public partial string? InstalledVersion { get; set; }

    /// <summary>The package is installed (at any version).</summary>
    public bool IsInstalled => InstalledVersion is not null;

    /// <summary>A newer version than the installed one is listed.</summary>
    public bool HasUpdate => InstalledVersion is { } installed && SemanticVersion.TryParse(installed, out var have) && SemanticVersion.TryParse(Version, out var latest) && latest > have;

    /// <summary>The label of the badge, e.g. <c>Installed 1.0.0</c>.</summary>
    public string InstalledText => InstalledVersion is null ? "" : $"Installed {InstalledVersion}";

    /// <summary>The label of the install button.</summary>
    public string InstallText => HasUpdate ? $"Update to {Version}" : IsInstalled ? "Installed · install again" : "Download and install";

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasFit), nameof(IsGood), nameof(IsWarning), nameof(IsBad))]
    public partial string FitText { get; set; } = "";

    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(IsGood), nameof(IsWarning), nameof(IsBad))]
    public partial CatalogFit Fit { get; set; } = CatalogFit.Unknown;

    /// <summary>What the fit badge assumes and means (its tooltip), or empty.</summary>
    [ObservableProperty]
    public partial string FitToolTip { get; set; } = "";

    public bool HasFit => FitText.Length > 0;

    public bool IsGood => Fit == CatalogFit.Gpu;

    public bool IsWarning => Fit == CatalogFit.Cpu;

    public bool IsBad => Fit == CatalogFit.TooLarge;

    /// <summary>The feed's memory figures for the GPU (else the first device kind listed), or null.</summary>
    private MemoryRequirement? Requirement
    {
        get
        {
            var memory = Summary.Requirements?.Memory ?? [];
            return memory.FirstOrDefault(entry => string.Equals(entry.Device, "gpu", StringComparison.OrdinalIgnoreCase)) ?? memory.FirstOrDefault();
        }
    }

    /// <summary>The device memory the package needs (the feed's figure for one slot, else the file size), 0 when unknown.</summary>
    public long MemoryBytes => Requirement is { } gpu ? gpu.TotalFor(1) : Summary.Size;

    /// <summary>The longest context the feed knows for the model (its maximum context figure), or null.</summary>
    public int? MaxContext => Requirement?.PerSlotContextMax?.Tokens is > 0 and var tokens ? tokens : Summary.Model?.ContextLength;

    /// <summary>
    /// The footprint of one slot at <paramref name="context"/> tokens with a <paramref name="kvCacheType"/> cache, from the feed's figures
    /// (weights, the per-token KV bytes of a 16-bit cache and the fixed state, the activation and runtime overhead); null without figures.
    /// </summary>
    /// <param name="context">Context tokens.</param>
    /// <param name="kvCacheType">The KV cache type of the load settings.</param>
    public ModelFootprint? FootprintFor(int context, string kvCacheType)
    {
        if (Requirement is not { } requirement)
        {
            return Summary.Size > 0 ? new ModelFootprint(Summary.Size, 0, 0) : null;
        }

        int tokens = MaxContext is { } max ? Math.Min(context, max) : context;
        long state = requirement.ContextBytes(tokens);
        long kv = requirement.KvBytesPerToken is { } perToken ? perToken * tokens : 0;
        // The feed's per-token figure is for a 16-bit cache; another type scales that part (recurrent state stays).
        double scale = DownloadEstimate.KvBytesPerElement(kvCacheType) / 2;
        long scaled = (long)(state - kv + (kv * scale));
        return new ModelFootprint(requirement.Weights, Math.Max(0, scaled), requirement.Overhead);
    }

    /// <summary>Shows the plan of the package for the default load settings as its fit badge.</summary>
    /// <param name="badge">The plan as a badge.</param>
    public void ShowFit(FitBadgeViewModel badge)
    {
        Fit = badge.Report.Verdict switch
        {
            FitVerdict.Fits or FitVerdict.FitsAfterUnloading => CatalogFit.Gpu,
            FitVerdict.NeedsOffload => CatalogFit.Cpu,
            _ => CatalogFit.TooLarge,
        };
        // A CPU-only machine fits the model in system memory.
        bool cpu = badge.Report.Devices.Count == 1 && !badge.Report.Devices[0].Device.IsGpu;
        FitText = badge.Report.Verdict == FitVerdict.Fits && cpu ? "Runs on the CPU" : badge.Text;
        FitToolTip = badge.ToolTip;
    }

    /// <summary>Clears the fit badge (no figures for the package or the machine).</summary>
    public void ClearFit()
    {
        Fit = CatalogFit.Unknown;
        FitText = "";
        FitToolTip = "";
    }

    /// <summary>The other packages of the same model (the feed's variant ladder), this one included, smallest first; empty for a single package.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasVariants))]
    public partial IReadOnlyList<FeedPackageViewModel> Variants { get; set; } = [];

    /// <summary>The model has several variants in the feed.</summary>
    public bool HasVariants => Variants.Count > 1;

    /// <summary>The quality tier against the reference precision, e.g. <c>near-lossless</c>, or empty.</summary>
    public string Quality => Summary.Group?.Quality ?? "";

    /// <summary>The variant row's label: the variant (else the name).</summary>
    public string VariantLabel => Variant.Length > 0 ? Variant : Name;

    /// <summary>Chooses this variant (set by the catalog).</summary>
    internal Action<FeedPackageViewModel>? Choose { get; set; }

    /// <summary>This variant is the selected package (the details show it).</summary>
    [ObservableProperty]
    public partial bool IsCurrent { get; set; }

    /// <summary>Shows this variant in the details.</summary>
    [RelayCommand]
    private void ChooseVariant() => Choose?.Invoke(this);
}
