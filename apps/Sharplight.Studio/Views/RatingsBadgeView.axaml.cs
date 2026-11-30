using Avalonia.Controls;

namespace Sharplight.Studio.Views;

/// <summary>The badge with a feed package's informal ratings (quality score and speed meter); hide it where <c>HasScores</c> is false.</summary>
internal sealed partial class RatingsBadgeView : UserControl
{
    public RatingsBadgeView()
    {
        InitializeComponent();
    }
}
