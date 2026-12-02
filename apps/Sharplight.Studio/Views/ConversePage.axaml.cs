using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Platform.Storage;
using Sharplight.Studio.ViewModels.Speech;

namespace Sharplight.Studio.Views;

/// <summary>The Converse page. Code-behind takes audio files dropped on the input card and keeps the running transcript scrolled to its end.</summary>
internal sealed partial class ConversePage : UserControl
{
    public ConversePage()
    {
        InitializeComponent();
        InputCard.AddHandler(DragDrop.DragOverEvent, (_, e) => e.DragEffects = e.DataTransfer.Contains(DataFormat.File) ? DragDropEffects.Copy : DragDropEffects.None);
        InputCard.AddHandler(DragDrop.DropEvent, OnDrop);
        TranscriptScroller.PropertyChanged += (_, e) =>
        {
            if (e.Property == ScrollViewer.ExtentProperty)
            {
                TranscriptScroller.ScrollToEnd();
            }
        };
    }

    private async void OnDrop(object? sender, DragEventArgs e)
    {
        if (DataContext is ConversePageViewModel page && e.DataTransfer.TryGetFiles() is { Length: > 0 } files && files[0].TryGetLocalPath() is { } path)
        {
            await page.SetAudioAsync(path);
        }
    }
}
