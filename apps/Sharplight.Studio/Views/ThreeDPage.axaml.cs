using Avalonia.Controls;
using Avalonia.Interactivity;

namespace Sharplight.Studio.Views;

/// <summary>The 3D page. Code-behind resets the viewer's camera.</summary>
internal sealed partial class ThreeDPage : UserControl
{
    public ThreeDPage()
    {
        InitializeComponent();
    }

    private void OnResetView(object? sender, RoutedEventArgs e) => Viewer.ResetView();
}
