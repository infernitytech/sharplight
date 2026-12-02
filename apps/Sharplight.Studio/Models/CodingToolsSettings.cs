namespace Sharplight.Studio.Models;

/// <summary>Settings of <i>Settings &gt; Coding tools</i>: pointing command-line coding agents at Studio's server.</summary>
internal sealed record CodingToolsSettings
{
    /// <summary>The model the coding tools are pointed at (its id on the server).</summary>
    public string Model { get; init; } = "";

    /// <summary>Put the tools' original settings back when Studio closes (and at the next start after a crash).</summary>
    public bool ResetOnExit { get; init; } = true;
}
