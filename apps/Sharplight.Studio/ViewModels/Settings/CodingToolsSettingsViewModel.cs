using System.Collections.ObjectModel;
using System.Globalization;
using CommunityToolkit.Mvvm.ComponentModel;
using CommunityToolkit.Mvvm.Input;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services;
using Sharplight.Studio.Services.CodingTools;
using Sharplight.Studio.Services.Runtime;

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

    /// <summary>
    /// The resident models the tools can use (<see cref="SelectedModel"/>'s dropdown): text generation models whose chat template renders
    /// tools, loaded with at least the context the tools need (<see cref="MinimumContextLength"/>).
    /// </summary>
    public ObservableCollection<CodingModelChoice> Models { get; } = [];

    /// <summary>The model id the tools send (the saved setting; it may name a model that is not resident right now).</summary>
    [ObservableProperty]
    [NotifyPropertyChangedFor(nameof(SelectedModel), nameof(ModelsText))]
    public partial string Model { get; set; }

    /// <summary>The dropdown's choice: the entry of <see cref="Models"/> that is <see cref="Model"/>, null when it is not offered.</summary>
    public CodingModelChoice? SelectedModel
    {
        get => Models.FirstOrDefault(choice => choice.Id == Model);
        set
        {
            if (value is not null)
            {
                Model = value.Id;
            }
        }
    }

    /// <summary>The context in tokens a model needs to be offered: the smallest any tool needs (each tool checks its own when connecting).</summary>
    public int MinimumContextLength => Tools.Count == 0 ? CodingTool.DefaultMinimumContextLength : Tools.Min(tool => tool.Info.MinimumContextLength);

    /// <summary>Why resident text generation models are missing from the dropdown, and what happened to <see cref="Model"/>; null when nothing is missing.</summary>
    public string? ModelsText
    {
        get
        {
            var lines = new List<string>();
            var minimum = MinimumContextLength;
            if (Models.Count == 0)
            {
                lines.Add(string.Create(CultureInfo.CurrentCulture,
                    $"No loaded model fits: load a text generation model that supports tool calls with a context of at least {minimum:N0} tokens on the Models page."));
            }
            else if (!string.IsNullOrWhiteSpace(Model) && SelectedModel is null)
            {
                lines.Add($"{Model} is not loaded or does not fit the coding tools any more: choose another model.");
            }

            foreach (var model in TextModels())
            {
                if (Rejection(model, minimum) is { } reason)
                {
                    lines.Add($"Not offered: {model.Id} ({reason}).");
                }
            }

            return lines.Count == 0 ? null : string.Join(Environment.NewLine, lines);
        }
    }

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
        if (SelectedModel is not { } choice)
        {
            Message = "Choose the model the coding tools should use first (load one on the Models page).";
            return;
        }

        var model = choice.Id;
        if (choice.ContextLength < row.Info.MinimumContextLength)
        {
            Message = string.Create(CultureInfo.CurrentCulture,
                $"{row.Title} needs a context of at least {row.Info.MinimumContextLength:N0} tokens; {model} is loaded with {choice.ContextLength:N0}: reload it with a longer context on the Models page.");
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

            _services.CodingTools.Connect(row.Id, new CodingToolEndpoint(CodingToolEndpoint.ClientBaseUrl(server), server.ApiKey, model, choice.ContextLength));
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
        var minimum = MinimumContextLength;
        var choices = TextModels().Where(model => Rejection(model, minimum) is null).Select(model => new CodingModelChoice(model.Id, model.ContextLength)).ToList();
        if (!choices.SequenceEqual(Models))
        {
            Models.Clear();
            foreach (var choice in choices)
            {
                Models.Add(choice);
            }
        }

        // An empty setting takes the first fitting model; a saved one that is not offered right now (not loaded yet after a start, unloaded,
        // reloaded with a shorter context) is kept and reported, so a late restore of the models does not lose the choice.
        if (string.IsNullOrWhiteSpace(Model) && choices.Count > 0)
        {
            Model = choices[0].Id;
        }

        OnPropertyChanged(nameof(SelectedModel));
        OnPropertyChanged(nameof(ModelsText));
    }

    /// <summary>The resident text generation models (sleeping ones reload on their next request; failed loads serve nothing).</summary>
    private IEnumerable<ILoadedModel> TextModels()
        => _services.Runtime.LoadedModels.Where(model => model.Kind == Sharplight.Models.ModelKinds.TextGeneration && model.State != ResidentState.Failed);

    /// <summary>Why <paramref name="model"/> cannot serve the coding tools, or null when it can.</summary>
    internal static string? Rejection(ILoadedModel model, int minimumContextLength)
    {
        if (!model.Capabilities.HasFlag(ModelCapabilities.Tools))
        {
            return "its chat template has no tool calls";
        }

        return model.ContextLength < minimumContextLength
            ? string.Create(CultureInfo.CurrentCulture, $"context {model.ContextLength:N0} tokens, the coding tools need {minimumContextLength:N0}: reload it with a longer context")
            : null;
    }
}
