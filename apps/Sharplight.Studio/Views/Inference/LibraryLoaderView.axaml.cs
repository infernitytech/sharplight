using Avalonia.Controls;

namespace Sharplight.Studio.Views.Inference;

/// <summary>*Load from library* beside a task page's model picker (#1364): the page's library models that are not resident, loaded in one click.</summary>
internal sealed partial class LibraryLoaderView : UserControl
{
    public LibraryLoaderView()
    {
        InitializeComponent();
    }
}
