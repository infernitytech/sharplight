namespace Sharplight.Studio.Services.CodingTools;

/// <summary>The state file: every tool Studio points at its server, with what to put back.</summary>
internal sealed record CodingToolsStateFile
{
    /// <summary>The connected tools.</summary>
    public List<CodingToolConnection> Connections { get; init; } = [];
}
