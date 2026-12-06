using Avalonia.Controls;

namespace Sharplight.Studio.Views;

/// <summary>The Robotics page. The camera images take dropped files in their own blocks (<see cref="Inference.ImageInputView"/>).</summary>
internal sealed partial class RoboticsPage : UserControl
{
    public RoboticsPage()
    {
        InitializeComponent();
    }
}
