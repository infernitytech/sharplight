using Avalonia;
using Avalonia.Controls;
using Avalonia.Input;
using Avalonia.Input.Platform;
using Avalonia.Interactivity;
using Avalonia.Media.Imaging;
using Avalonia.Platform.Storage;
using Sharplight.Studio.ViewModels.Chat;

namespace Sharplight.Studio.Views;

/// <summary>
/// The chat page. Code-behind handles what bindings cannot: Enter to send, pasting images and files, dropping files on the
/// composer, renaming on Enter, keeping the newest message in view while it streams (unless the user scrolled up), and the dictation
/// shortcut (<see cref="DictationShortcut"/>, #2579) anywhere in the window while the page is shown.
/// </summary>
internal sealed partial class ChatPage : UserControl
{
    private const double StickDistance = 80;

    /// <summary>Below this page width the settings panel would leave the conversation about a hundred pixels (list 264 + panel 300).</summary>
    private const double SettingsPanelMinPageWidth = 1000;

    private readonly DictationShortcut _dictation;
    private bool _stickToBottom = true;
    private bool _wasNarrow;
    private TopLevel? _keyboard;

    public ChatPage()
        : this(TimeProvider.System)
    {
    }

    /// <summary>Creates the page with the clock that tells a held dictation shortcut from a tap (tests pass a manual one, #2799).</summary>
    /// <param name="time">Measures how long the shortcut is held.</param>
    internal ChatPage(TimeProvider time)
    {
        _dictation = new DictationShortcut(time);
        InitializeComponent();
        Input.AddHandler(KeyDownEvent, OnInputKeyDown, RoutingStrategies.Tunnel);
        Composer.AddHandler(DragDrop.DragOverEvent, OnDragOver);
        Composer.AddHandler(DragDrop.DragLeaveEvent, (_, _) => Composer.Classes.Remove("drop"));
        Composer.AddHandler(DragDrop.DropEvent, OnDrop);
        MessagesScroll.ScrollChanged += OnScrollChanged;
    }

    private ChatPageViewModel? ViewModel => DataContext as ChatPageViewModel;

    /// <summary>Closes the settings panel once when the page becomes too narrow for it; the toggle in the header opens it again.</summary>
    protected override void OnSizeChanged(SizeChangedEventArgs e)
    {
        base.OnSizeChanged(e);
        bool narrow = e.NewSize.Width < SettingsPanelMinPageWidth;
        if (narrow && !_wasNarrow && ViewModel is { IsSettingsOpen: true } viewModel)
        {
            viewModel.IsSettingsOpen = false;
        }

        _wasNarrow = narrow;
    }

    private void OnScrollChanged(object? sender, ScrollChangedEventArgs e)
    {
        var scroll = MessagesScroll;
        if (e.ExtentDelta.Y != 0 || e.ViewportDelta.Y != 0)
        {
            // Content grew (streaming) or the window resized: follow when the user was at the bottom.
            if (_stickToBottom)
            {
                scroll.ScrollToEnd();
            }

            return;
        }

        _stickToBottom = scroll.Offset.Y + scroll.Viewport.Height >= scroll.Extent.Height - StickDistance;
    }

    private void OnInputKeyDown(object? sender, KeyEventArgs e)
    {
        if (ViewModel?.Current is not { } conversation)
        {
            return;
        }

        if (e.Key == Key.Enter && !e.KeyModifiers.HasFlag(KeyModifiers.Shift))
        {
            e.Handled = true;
            if (conversation.SendCommand.CanExecute(null))
            {
                _stickToBottom = true;
                conversation.SendCommand.Execute(null);
            }
        }
        else if (e.Key == Key.V && (e.KeyModifiers.HasFlag(KeyModifiers.Control) || e.KeyModifiers.HasFlag(KeyModifiers.Meta)))
        {
            e.Handled = true;
            _ = PasteAsync(conversation);
        }
    }

    private async Task PasteAsync(ConversationViewModel conversation)
    {
        if (TopLevel.GetTopLevel(this)?.Clipboard is not { } clipboard)
        {
            return;
        }

        var files = await clipboard.TryGetFilesAsync();
        var paths = files?.Select(file => file.TryGetLocalPath()).OfType<string>().ToList() ?? [];
        if (paths.Count > 0)
        {
            await conversation.AddFilesAsync(paths);
            return;
        }

        if (await clipboard.TryGetBitmapAsync() is { } bitmap)
        {
            using var stream = new MemoryStream();
            bitmap.Save(stream, new PngBitmapEncoderOptions());
            conversation.AddImage(stream.ToArray(), "image/png", $"pasted-{DateTime.Now:HHmmss}.png");
            return;
        }

        if (await clipboard.TryGetTextAsync() is { Length: > 0 } text)
        {
            int start = Math.Min(Input.SelectionStart, Input.SelectionEnd);
            int end = Math.Max(Input.SelectionStart, Input.SelectionEnd);
            var current = Input.Text ?? "";
            start = Math.Clamp(start, 0, current.Length);
            end = Math.Clamp(end, start, current.Length);
            Input.Text = current[..start] + text + current[end..];
            Input.CaretIndex = start + text.Length;
        }
    }

    private void OnDragOver(object? sender, DragEventArgs e)
    {
        e.DragEffects = e.DataTransfer.Contains(DataFormat.File) ? DragDropEffects.Copy : DragDropEffects.None;
        Composer.Classes.Add("drop");
    }

    private async void OnDrop(object? sender, DragEventArgs e)
    {
        Composer.Classes.Remove("drop");
        if (ViewModel?.Current is not { } conversation || e.DataTransfer.TryGetFiles() is not { } files)
        {
            return;
        }

        var paths = files.Select(file => file.TryGetLocalPath()).OfType<string>().ToList();
        if (paths.Count > 0)
        {
            await conversation.AddFilesAsync(paths);
        }
    }

    private void OnRenameKeyDown(object? sender, KeyEventArgs e)
    {
        if (e.Key == Key.Enter && sender is TextBox { DataContext: ConversationItemViewModel item })
        {
            e.Handled = true;
            ViewModel?.CommitRenameCommand.Execute(item);
        }
    }

    private void OnRenameLostFocus(object? sender, RoutedEventArgs e)
    {
        if (sender is TextBox { DataContext: ConversationItemViewModel { IsRenaming: true } item })
        {
            ViewModel?.CommitRenameCommand.Execute(item);
        }
    }

    /// <inheritdoc/>
    protected override void OnAttachedToVisualTree(VisualTreeAttachmentEventArgs e)
    {
        base.OnAttachedToVisualTree(e);
        _stickToBottom = true;
        _keyboard = TopLevel.GetTopLevel(this);
        if (_keyboard is not null)
        {
            // On the window, before the focused control: the shortcut works wherever the focus is while the chat page is shown.
            _keyboard.AddHandler(KeyDownEvent, OnWindowKeyDown, RoutingStrategies.Tunnel);
            _keyboard.AddHandler(KeyUpEvent, OnWindowKeyUp, RoutingStrategies.Tunnel);
            if (_keyboard is Window window)
            {
                window.Deactivated += OnWindowDeactivated;
            }
        }
    }

    /// <inheritdoc/>
    protected override void OnDetachedFromVisualTree(VisualTreeAttachmentEventArgs e)
    {
        base.OnDetachedFromVisualTree(e);
        if (_keyboard is not null)
        {
            _keyboard.RemoveHandler(KeyDownEvent, OnWindowKeyDown);
            _keyboard.RemoveHandler(KeyUpEvent, OnWindowKeyUp);
            if (_keyboard is Window window)
            {
                window.Deactivated -= OnWindowDeactivated;
            }

            _keyboard = null;
        }

        _dictation.Forget();
    }

    private static bool IsDictationKey(KeyEventArgs e)
        => e.Key == Key.Space && e.KeyModifiers.HasFlag(KeyModifiers.Shift) && !e.KeyModifiers.HasFlag(KeyModifiers.Alt)
            && (e.KeyModifiers.HasFlag(KeyModifiers.Control) || e.KeyModifiers.HasFlag(KeyModifiers.Meta));

    private async void OnWindowKeyDown(object? sender, KeyEventArgs e)
    {
        var conversation = ViewModel?.Current;
        if (e.Key == Key.Escape && e.KeyModifiers == KeyModifiers.None)
        {
            if (conversation?.Media is { IsRecording: true })
            {
                e.Handled = true;
                await _dictation.CancelAsync(conversation);
            }

            return;
        }

        if (!IsDictationKey(e) || conversation?.Media is not { CanDictate: true })
        {
            return;
        }

        // Also the repeats of the held key, which must not type spaces or press the focused button.
        e.Handled = true;
        await _dictation.KeyDownAsync(conversation);
    }

    private async void OnWindowKeyUp(object? sender, KeyEventArgs e)
    {
        // The release of the key or of one of its modifiers ends the press (macOS sends no key-up for Space while ⌘ is down).
        if (_dictation.IsDown
            && e.Key is Key.Space or Key.LeftCtrl or Key.RightCtrl or Key.LeftShift or Key.RightShift or Key.LWin or Key.RWin)
        {
            e.Handled = e.Key == Key.Space;
            await _dictation.KeyUpAsync();
        }
    }

    // Another window took the keyboard while the key was down: its release never arrives, so the dictation goes on hands-free.
    private void OnWindowDeactivated(object? sender, EventArgs e) => _dictation.Forget();
}
