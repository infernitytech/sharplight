using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using Sharplight.Studio.Services.CodingTools;

namespace Sharplight.Studio.ViewModels.Settings;

/// <summary>One coding tool on <i>Settings &gt; Coding tools</i>: installed or not, connected to which model, connect / reset.</summary>
internal sealed partial class CodingToolRowViewModel : ObservableObject
{
    private readonly Func<CodingToolRowViewModel, Task> _connect;
    private readonly Action<CodingToolRowViewModel> _reset;

    public CodingToolRowViewModel(CodingToolInfo info, Func<CodingToolRowViewModel, Task> connect, Action<CodingToolRowViewModel> reset)
    {
        Info = info;
        _connect = connect;
        _reset = reset;
    }

    /// <summary>The tool.</summary>
    public CodingToolInfo Info { get; }

    /// <summary>Its id.</summary>
    public string Id => Info.Id;

    /// <summary>Its name.</summary>
    public string Title => Info.Title;

    /// <summary>The settings file a connection edits.</summary>
    public string ConfigPath => Info.ConfigPath;

    /// <summary>Which API it talks.</summary>
    public string ApiText => Info.UsesAnthropicApi ? "Anthropic Messages API" : "OpenAI chat completions API";

    /// <summary>Installed (command on PATH or settings folder present).</summary>
    public bool IsInstalled => Info.IsInstalled;

    /// <summary>The current connection, if any.</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(IsConnected), nameof(StatusText), nameof(ConnectText))]
    public partial CodingToolConnection? Connection { get; set; }

    /// <summary>Studio changed the tool's settings.</summary>
    public bool IsConnected => Connection is not null;

    /// <summary>The connect button's text (connecting again applies a changed model or server address).</summary>
    public string ConnectText => IsConnected ? "Update" : "Use Studio";

    /// <summary>What the row says about the tool.</summary>
    public string StatusText => Connection is { } connection
        ? $"Uses {connection.Model} at {connection.BaseUrl}"
        : IsInstalled ? "Installed · uses its own settings" : "Not found on this computer";

    [RelayCommand]
    private Task ConnectAsync() => _connect(this);

    [RelayCommand]
    private void Reset() => _reset(this);
}
