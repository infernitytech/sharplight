using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Interactivity;
using Sharplight.Studio.Controls;
using Sharplight.Studio.ViewModels.ThreeD;

namespace Sharplight.Studio.Views;

/// <summary>The 3D page. Code-behind resets the viewer's camera and hands clicks on the first view to the track points.</summary>
internal sealed partial class ThreeDPage : UserControl
{
    public ThreeDPage()
    {
        InitializeComponent();
        TrackPicker.ImagePressed += OnTrackPointPressed;
    }

    private void OnResetView(object? sender, RoutedEventArgs e) => Viewer.ResetView();

    private void OnTrackPointPressed(object? sender, ImagePointerEventArgs e)
        => (DataContext as ThreeDPageViewModel)?.PlaceTrackPoint(e.Position.X, e.Position.Y, remove: e.IsSecondary || e.Modifiers.HasFlag(KeyModifiers.Control));
}
