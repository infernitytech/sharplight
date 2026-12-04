namespace Sharplight.Studio.Services.CodingTools;

/// <summary>
/// A command-line coding agent whose model API Studio can point at its own server: which file holds its settings, how that file is
/// edited and which keys a connection sets.
/// </summary>
internal abstract class CodingTool
{
    /// <summary>Stable id (stored in the state file).</summary>
    public abstract string Id { get; }

    /// <summary>Display name.</summary>
    public abstract string Title { get; }

    /// <summary>The executable looked up on <c>PATH</c> to tell whether the tool is installed.</summary>
    public abstract string Command { get; }

    /// <summary>The tool talks the Anthropic Messages API (else the OpenAI chat completions API).</summary>
    public abstract bool UsesAnthropicApi { get; }

    /// <summary>
    /// The context (tokens per sequence) a model needs to serve the tool: its system prompt and tool definitions alone take many thousand
    /// tokens (Claude Code about 20,000), so <i>Settings &gt; Coding tools</i> offers only models loaded with at least this much.
    /// </summary>
    public virtual int MinimumContextLength => DefaultMinimumContextLength;

    /// <summary>The <see cref="MinimumContextLength"/> of the tools Studio knows (32,768 tokens).</summary>
    public const int DefaultMinimumContextLength = 32768;

    /// <summary>The settings file the connection edits.</summary>
    /// <param name="home">The user's home folder.</param>
    /// <param name="variable">Reads an environment variable.</param>
    public abstract string ConfigPath(string home, Func<string, string?> variable);

    /// <summary>Opens the settings file's text (null when it does not exist).</summary>
    public abstract IConfigDocument Open(string? text, string path);

    /// <summary>The keys a connection to <paramref name="endpoint"/> sets, in order, with their raw values (null removes the key).</summary>
    public abstract IReadOnlyList<KeyValuePair<string, string?>> Values(CodingToolEndpoint endpoint);

    /// <summary>A token for tools that need one even when the server requires no key.</summary>
    protected static string Token(CodingToolEndpoint endpoint) => endpoint.ApiKey.Length > 0 ? endpoint.ApiKey : "sharplight";

    /// <summary>A number as the settings files write it.</summary>
    protected static string Invariant(int value) => value.ToString(System.Globalization.CultureInfo.InvariantCulture);
}
