namespace Sharplight.Studio.Services.CodingTools;

/// <summary>A coding tool Studio knows, as the settings page lists it.</summary>
/// <param name="Id">Stable id.</param>
/// <param name="Title">Display name.</param>
/// <param name="ConfigPath">The settings file a connection edits.</param>
/// <param name="IsInstalled">Its command is on <c>PATH</c> or its settings folder exists.</param>
/// <param name="UsesAnthropicApi">It talks the Anthropic Messages API (else OpenAI chat completions).</param>
/// <param name="MinimumContextLength">The context in tokens a model must be loaded with to serve it (<see cref="CodingTool.MinimumContextLength"/>).</param>
internal sealed record CodingToolInfo(string Id, string Title, string ConfigPath, bool IsInstalled, bool UsesAnthropicApi,
    int MinimumContextLength = CodingTool.DefaultMinimumContextLength);
