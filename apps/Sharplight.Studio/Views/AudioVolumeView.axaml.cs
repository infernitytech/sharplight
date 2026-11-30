using Avalonia.Controls;

namespace Sharplight.Studio.Views;

/// <summary>The shared volume of Studio's players: a mute button and a slider over an <c>AudioPlaybackHub</c>.</summary>
internal sealed partial class AudioVolumeView : UserControl
{
    public AudioVolumeView()
    {
        InitializeComponent();
    }
}
