namespace Sharplight.Studio.Services.CodingTools;

/// <summary>A coding tool Studio knows, as the settings page lists it.</summary>
/// <param name="Id">Stable id.</param>
/// <param name="Title">Display name.</param>
/// <param name="ConfigPath">The settings file a connection edits.</param>
/// <param name="IsInstalled">Its command is on <c>PATH</c> or its settings folder exists.</param>
/// <param name="UsesAnthropicApi">It talks the Anthropic Messages API (else OpenAI chat completions).</param>
internal sealed record CodingToolInfo(string Id, string Title, string ConfigPath, bool IsInstalled, bool UsesAnthropicApi);

/// <summary>
/// Points installed command-line coding agents (Claude Code, Codex CLI, OpenCode) at Studio's server by editing their settings files,
/// and puts the original values back on reset (by hand, when Studio closes, or at the next start after a crash).
/// </summary>
internal interface ICodingToolsService
{
    /// <summary>The tools, in display order.</summary>
    public IReadOnlyList<CodingToolInfo> Tools { get; }

    /// <summary>Raised after a connection or reset.</summary>
    public event EventHandler? Changed;

    /// <summary>The tool's current connection, or null when Studio has not changed its settings.</summary>
    public CodingToolConnection? ConnectionOf(string tool);

    /// <summary>Any tool is connected.</summary>
    public bool HasConnections { get; }

    /// <summary>Points <paramref name="tool"/> at <paramref name="endpoint"/>; connecting again keeps the values recorded by the first connection.</summary>
    /// <exception cref="CodingToolException">The settings file cannot be read, parsed or written.</exception>
    public void Connect(string tool, CodingToolEndpoint endpoint);

    /// <summary>Puts <paramref name="tool"/>'s original values back (keys changed since by someone else stay).</summary>
    /// <exception cref="CodingToolException">The settings file cannot be read, parsed or written (the connection is kept).</exception>
    public void Reset(string tool);

    /// <summary>Resets every connected tool; returns the errors of the ones that failed (they stay connected).</summary>
    public IReadOnlyList<string> ResetAll();
}
