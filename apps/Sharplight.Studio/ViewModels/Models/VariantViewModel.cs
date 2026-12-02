using CommunityToolkit.Mvvm.ComponentModel;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services.Hub;

namespace Sharplight.Studio.ViewModels.Models;

/// <summary>A downloadable variant in the repository details.</summary>
internal sealed partial class VariantViewModel : ObservableObject
{
    public VariantViewModel(VariantInfo info, bool stored)
    {
        Info = info;
        IsStored = stored;
    }

    /// <summary>The variant.</summary>
    public VariantInfo Info { get; }

    /// <summary>Tag, or <c>default</c>.</summary>
    public string Tag => Info.Tag.Length == 0 ? "default" : Info.Tag;

    /// <summary>Download size.</summary>
    public string Size => ByteFormat.Format(Info.Bytes);

    /// <summary>Files.</summary>
    public string Files => Info.FileCount == 1 ? "1 file" : $"{Info.FileCount} files";

    /// <summary>Includes a vision projector.</summary>
    public bool HasProjector => Info.HasProjector;

    /// <summary>Includes a chat audio tower (MiniCPM-o's audio GGUF).</summary>
    public bool HasAudioTower => Info.HasAudioTower;

    /// <summary>Pulled when no tag is given.</summary>
    public bool Recommended => Info.Recommended;

    /// <summary>Already in the library.</summary>
    public bool IsStored { get; }

    /// <summary>The approximate fit on this machine, once estimated.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(HasFit))]
    public partial FitBadgeViewModel? Fit { get; set; }

    /// <summary>The fit is estimated.</summary>
    public bool HasFit => Fit is not null;

    /// <summary>The likely compatibility, once the metadata was read.</summary>
    [ObservableProperty]
    public partial CompatibilityBadgeViewModel? Compatibility { get; set; }
}
