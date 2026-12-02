namespace Sharplight.Studio.Services.CodingTools;

/// <summary>The state file: every tool Studio points at its server, with what to put back.</summary>
internal sealed record CodingToolsStateFile
{
    /// <summary>The connected tools.</summary>
    public List<CodingToolConnection> Connections { get; init; } = [];
}

/// <summary>One connected tool: the file Studio edited, the values it found there and the values it wrote.</summary>
internal sealed record CodingToolConnection
{
    /// <summary>The tool (<see cref="CodingTool.Id"/>).</summary>
    public string Tool { get; init; } = "";

    /// <summary>The settings file that was edited.</summary>
    public string ConfigPath { get; init; } = "";

    /// <summary>The file existed before; when it did not and nothing else was added, reset deletes it again.</summary>
    public bool FileExisted { get; init; }

    /// <summary>The model the tool was pointed at.</summary>
    public string Model { get; init; } = "";

    /// <summary>The server address the tool was pointed at.</summary>
    public string BaseUrl { get; init; } = "";

    /// <summary>When it was connected.</summary>
    public DateTimeOffset ConnectedAt { get; init; }

    /// <summary>Raw values of the edited keys before the first connection (null: the key was absent).</summary>
    public Dictionary<string, string?> Original { get; init; } = [];

    /// <summary>Raw values Studio wrote (null: removed). A key whose value differs at reset was changed since and is left alone.</summary>
    public Dictionary<string, string?> Written { get; init; } = [];
}
