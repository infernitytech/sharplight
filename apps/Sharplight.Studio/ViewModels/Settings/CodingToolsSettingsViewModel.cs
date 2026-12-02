using System.Collections.ObjectModel;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using Sharplight.Studio.Services;
using Sharplight.Studio.Services.CodingTools;

namespace Sharplight.Studio.ViewModels.Settings;

/// <summary>
/// <i>Settings &gt; Coding tools</i>: points Claude Code, Codex CLI or OpenCode at Studio's server and a model on it, and puts their own
/// settings back by hand or when Studio closes.
/// </summary>
internal sealed partial class CodingToolsSettingsViewModel : ObservableObject
{
    private readonly StudioServices _services;
    private readonly bool _initializing;

    public CodingToolsSettingsViewModel(StudioServices services)
    {
        _services = services;
        _initializing = true;
        var settings = services.Settings.Current.CodingTools;
        Model = settings.Model;
        ResetOnExit = settings.ResetOnExit;
        _initializing = false;
        foreach (var tool in services.CodingTools.Tools)
        {
            Tools.Add(new CodingToolRowViewModel(tool, ConnectAsync, Reset));
        }

        RefreshModels();
        RefreshConnections();
        services.CodingTools.Changed += (_, _) => services.Dispatcher.Post(RefreshConnections);
        services.Runtime.ModelsChanged += (_, _) => services.Dispatcher.Post(RefreshModels);
        services.Server.StateChanged += (_, _) => services.Dispatcher.Post(() => OnPropertyChanged(nameof(ServerText)));
    }

    /// <summary>The tools.</summary>
    public ObservableCollection<CodingToolRowViewModel> Tools { get; } = [];

    /// <summary>The loaded text generation models (suggestions for <see cref="Model"/>).</summary>
    public ObservableCollection<string> Models { get; } = [];

    /// <summary>The model id the tools send.</summary>
    [ObservableProperty]
    public partial string Model { get; set; }

    /// <summary>Put the tools' own settings back when Studio closes.</summary>
    [ObservableProperty]
    public partial bool ResetOnExit { get; set; }

    /// <summary>The outcome of the last connect or reset.</summary>
    [ObservableProperty]
    public partial string? Message { get; set; }

    /// <summary>Some tool is connected.</summary>
    public bool AnyConnected => Tools.Any(tool => tool.IsConnected);

    /// <summary>Where the server is, or that connecting starts it.</summary>
    public string ServerText => _services.Server.IsRunning
        ? $"Studio's server is running at {_services.Server.BaseUrl}."
        : $"Studio's server is stopped. Connecting a tool starts it at {CodingToolEndpoint.ClientBaseUrl(_services.Settings.Current.Server)}.";

    partial void OnModelChanged(string value)
    {
        if (!_initializing)
        {
            _services.Settings.Update(current => current with { CodingTools = current.CodingTools with { Model = value.Trim() } });
        }
    }

    partial void OnResetOnExitChanged(bool value)
    {
        if (!_initializing)
        {
            _services.Settings.Update(current => current with { CodingTools = current.CodingTools with { ResetOnExit = value } });
        }
    }

    /// <summary>Points <paramref name="row"/>'s tool at the server and <see cref="Model"/>, starting the server when it is stopped.</summary>
    internal async Task ConnectAsync(CodingToolRowViewModel row)
    {
        var model = (Model ?? "").Trim();
        if (model.Length == 0)
        {
            Message = "Choose the model the coding tools should use first (load one on the Models page).";
            return;
        }

        var server = _services.Settings.Current.Server;
        if (row.Info.UsesAnthropicApi ? !server.Anthropic : !server.OpenAi)
        {
            Message = $"{row.Title} needs the {(row.Info.UsesAnthropicApi ? "Anthropic" : "OpenAI")} API: switch it on on the Server page.";
            return;
        }

        try
        {
            if (!_services.Server.IsRunning)
            {
                await _services.Server.StartAsync(server, CancellationToken.None);
            }

            _services.CodingTools.Connect(row.Id, new CodingToolEndpoint(CodingToolEndpoint.ClientBaseUrl(server), server.ApiKey, model));
            Message = $"{row.Title} now uses {model} through Studio's server. Start a new {row.Title} session to pick it up."
                + (ResetOnExit ? " Its own settings come back when Studio closes." : "");
        }
        catch (Exception error) when (error is CodingToolException or InvalidOperationException or IOException)
        {
            Message = error.Message;
        }

        RefreshConnections();
    }

    private void Reset(CodingToolRowViewModel row)
    {
        try
        {
            _services.CodingTools.Reset(row.Id);
            Message = $"{row.Title} uses its own settings again.";
        }
        catch (CodingToolException error)
        {
            Message = error.Message;
        }

        RefreshConnections();
    }

    [RelayCommand]
    private void ResetAll()
    {
        var errors = _services.CodingTools.ResetAll();
        Message = errors.Count == 0 ? "Every coding tool uses its own settings again." : string.Join(Environment.NewLine, errors);
        RefreshConnections();
    }

    private void RefreshConnections()
    {
        foreach (var tool in Tools)
        {
            tool.Connection = _services.CodingTools.ConnectionOf(tool.Id);
        }

        OnPropertyChanged(nameof(AnyConnected));
        ResetAllCommand.NotifyCanExecuteChanged();
    }

    private void RefreshModels()
    {
        var ids = _services.Runtime.LoadedModels.Where(model => model.Kind == Sharplight.Models.ModelKinds.TextGeneration).Select(model => model.Id).ToList();
        if (!ids.SequenceEqual(Models))
        {
            Models.Clear();
            foreach (var id in ids)
            {
                Models.Add(id);
            }
        }

        if (string.IsNullOrWhiteSpace(Model) && ids.Count > 0)
        {
            Model = ids[0];
        }
    }
}
