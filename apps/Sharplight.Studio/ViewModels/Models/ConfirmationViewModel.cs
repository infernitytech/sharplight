using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;

namespace Sharplight.Studio.ViewModels.Models;

/// <summary>A question shown above a list before something is deleted or imported: what happens, how much space it frees, and the two answers.</summary>
internal sealed partial class ConfirmationViewModel : ObservableObject
{
    private readonly Func<Task> _action;
    private readonly Action<ConfirmationViewModel> _dismissed;
    private readonly Func<Task>? _secondaryAction;

    /// <param name="message">What will happen, including the space it frees.</param>
    /// <param name="confirmText">The text of the confirming button.</param>
    /// <param name="isDestructive">The action deletes files (the button is drawn as a danger button).</param>
    /// <param name="action">Carried out on confirmation.</param>
    /// <param name="dismissed">Called when the question is answered either way, so its owner can hide it.</param>
    /// <param name="secondaryText">The text of a third answer beside the confirming one (e.g. <c>Unload qwen3</c>), or null for none.</param>
    /// <param name="secondaryAction">Carried out when the third answer is chosen.</param>
    public ConfirmationViewModel(string message, string confirmText, bool isDestructive, Func<Task> action, Action<ConfirmationViewModel> dismissed,
        string? secondaryText = null, Func<Task>? secondaryAction = null)
    {
        Message = message;
        ConfirmText = confirmText;
        IsDestructive = isDestructive;
        _action = action;
        _dismissed = dismissed;
        SecondaryText = secondaryAction is null ? null : secondaryText;
        _secondaryAction = secondaryAction;
    }

    /// <summary>What will happen.</summary>
    public string Message { get; }

    /// <summary>The text of the confirming button.</summary>
    public string ConfirmText { get; }

    /// <summary>The action deletes files.</summary>
    public bool IsDestructive { get; }

    /// <summary>The text of the third answer, or null.</summary>
    public string? SecondaryText { get; }

    /// <summary>A third answer is offered.</summary>
    public bool HasSecondary => SecondaryText is not null;

    /// <summary>Carries the action out.</summary>
    [RelayCommand]
    private async Task ConfirmAsync()
    {
        _dismissed(this);
        await _action();
    }

    /// <summary>Carries the third answer out.</summary>
    [RelayCommand]
    private async Task SecondaryAsync()
    {
        _dismissed(this);
        if (_secondaryAction is not null)
        {
            await _secondaryAction();
        }
    }

    /// <summary>Drops the question.</summary>
    [RelayCommand]
    private void Cancel() => _dismissed(this);
}
