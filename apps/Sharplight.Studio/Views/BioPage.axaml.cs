using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Platform.Storage;
using Sharplight.Studio.ViewModels.Bio;

namespace Sharplight.Studio.Views;

/// <summary>The Bio page. Code-behind takes the FASTA file dropped on the input card and keeps the focus in the sequence box after "Insert mask".</summary>
internal sealed partial class BioPage : UserControl
{
    public BioPage()
    {
        InitializeComponent();
        InputCard.AddHandler(DragDrop.DragOverEvent, (_, e) => e.DragEffects = e.DataTransfer.Contains(DataFormat.File) ? DragDropEffects.Copy : DragDropEffects.None);
        InputCard.AddHandler(DragDrop.DropEvent, OnDrop);
        InsertMaskButton.Click += (_, _) => SequenceBox.Focus();
    }

    private async void OnDrop(object? sender, DragEventArgs e)
    {
        if (DataContext is BioPageViewModel page && e.DataTransfer.TryGetFiles() is { Length: > 0 } files && files[0].TryGetLocalPath() is { } path)
        {
            await page.SetFileAsync(path);
        }
    }
}
