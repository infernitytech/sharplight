using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Platform.Storage;
using Sharplight.Studio.ViewModels.Video;

namespace Sharplight.Studio.Views;

/// <summary>The Video page. Code-behind takes the files dropped on the reference list.</summary>
internal sealed partial class VideoPage : UserControl
{
    public VideoPage()
    {
        InitializeComponent();
        ReferenceDropArea.AddHandler(DragDrop.DragOverEvent, (_, e) => e.DragEffects = e.DataTransfer.Contains(DataFormat.File) ? DragDropEffects.Copy : DragDropEffects.None);
        ReferenceDropArea.AddHandler(DragDrop.DropEvent, OnDropReferences);
    }

    private async void OnDropReferences(object? sender, DragEventArgs e)
    {
        if (DataContext is VideoPageViewModel page && e.DataTransfer.TryGetFiles() is { Length: > 0 } files)
        {
            await page.References.AddFilesAsync([.. files.Select(file => file.TryGetLocalPath()).OfType<string>()]);
        }
    }
}
