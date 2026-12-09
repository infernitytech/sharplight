namespace Sharplight.Studio.ViewModels.Chat;

/// <summary>
/// The chat's dictation shortcut (#2579, as in the server's web chat): Ctrl+Shift+Space, ⌘+Shift+Space too. Held (<see cref="Hold"/> or longer)
/// it is push-to-talk: the press starts recording, the release transcribes. A shorter tap starts a hands-free dictation that the next press
/// finishes; Escape cancels. The view reports the key (without its repeats' meaning anything: a press counts once until it is released) and
/// this class decides what it does, so the behaviour is testable without a window.
/// </summary>
/// <param name="time">Measures how long the key is held.</param>
internal sealed class DictationShortcut(TimeProvider time)
{
    /// <summary>What the tooltips call the shortcut.</summary>
    public const string GestureText = "Ctrl+Shift+Space";

    /// <summary>A key held at least this long is push-to-talk; a shorter press is a tap.</summary>
    public static readonly TimeSpan Hold = TimeSpan.FromMilliseconds(400);

    private ConversationViewModel? _pressed;
    private long _pressedAt;
    private bool _down;
    private bool _starting;
    private bool _finishWhenStarted;

    /// <summary>The shortcut key is down (its release is awaited).</summary>
    public bool IsDown => _down;

    /// <summary>The key went down: finishes the dictation that runs, else starts one. Repeats of a held key do nothing.</summary>
    /// <param name="conversation">The conversation shown, or null.</param>
    /// <returns>The work.</returns>
    public async Task KeyDownAsync(ConversationViewModel? conversation)
    {
        if (_down || conversation?.Media is not { CanDictate: true } media)
        {
            return;
        }

        _down = true;
        _pressed = null;
        if (media.IsTranscribing)
        {
            return;
        }

        if (media.IsRecording)
        {
            // The press that ends a hands-free dictation: its release means nothing.
            await conversation.DictateCommand.ExecuteAsync(null);
            return;
        }

        _pressed = conversation;
        _pressedAt = time.GetTimestamp();
        _finishWhenStarted = false;
        _starting = true;
        try
        {
            await conversation.DictateCommand.ExecuteAsync(null);
        }
        finally
        {
            _starting = false;
        }

        if (_finishWhenStarted)
        {
            // Released (after a hold) while the microphone still opened.
            _finishWhenStarted = false;
            await FinishAsync(conversation);
        }
    }

    /// <summary>The key (or one of its modifiers) was released: finishes the dictation its press started when it was held, a tap leaves it running.</summary>
    /// <returns>The work.</returns>
    public async Task KeyUpAsync()
    {
        if (!_down)
        {
            return;
        }

        _down = false;
        if (_pressed is not { } conversation)
        {
            return;
        }

        _pressed = null;
        if (time.GetElapsedTime(_pressedAt) < Hold)
        {
            return;
        }

        if (_starting)
        {
            _finishWhenStarted = true;
        }
        else
        {
            await FinishAsync(conversation);
        }
    }

    /// <summary>The release will not arrive (the window lost the keyboard): a dictation the press started goes on hands-free.</summary>
    public void Forget()
    {
        _down = false;
        _pressed = null;
    }

    /// <summary>Escape: stops a recording without transcribing it.</summary>
    /// <param name="conversation">The conversation shown, or null.</param>
    /// <returns>Whether a recording was cancelled.</returns>
    public async Task<bool> CancelAsync(ConversationViewModel? conversation)
    {
        if (conversation?.Media is not { IsRecording: true } media)
        {
            return false;
        }

        _pressed = null;
        await media.CancelDictationAsync();
        return true;
    }

    private static Task FinishAsync(ConversationViewModel conversation)
        => conversation.Media is { IsRecording: true } ? conversation.DictateCommand.ExecuteAsync(null) : Task.CompletedTask;
}
