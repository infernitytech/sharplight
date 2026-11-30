using Avalonia.Controls;

namespace Sharplight.Studio.Views;

/// <summary>Studio's audio player over an <c>AudioPlayerViewModel</c>; every page that plays a clip shows one.</summary>
internal sealed partial class AudioPlayerView : UserControl
{
    public AudioPlayerView()
    {
        InitializeComponent();
    }
}
