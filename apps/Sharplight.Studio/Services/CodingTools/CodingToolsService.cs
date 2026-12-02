using System.Text.Json;

namespace Sharplight.Studio.Services.CodingTools;

/// <summary>
/// <see cref="ICodingToolsService"/> over the tools' real settings files. Connections are recorded in a JSON state file before a tool's
/// file is changed, so a reset after a crash still knows what to put back; a copy of each file as it was before the first change is kept
/// beside the state file.
/// </summary>
internal sealed class CodingToolsService : ICodingToolsService
{
    private readonly string _stateFile;
    private readonly string _home;
    private readonly Func<string, string?> _variable;
    private readonly Func<string, bool> _onPath;
    private readonly IReadOnlyList<CodingTool> _tools;
    private readonly Lock _gate = new();
    private CodingToolsStateFile _state;

    /// <summary>Creates the service.</summary>
    /// <param name="stateFile">Where the connections are recorded.</param>
    /// <param name="home">The user's home folder (the tools' settings live under it).</param>
    /// <param name="variable">Reads an environment variable (<c>CLAUDE_CONFIG_DIR</c>, <c>CODEX_HOME</c>, <c>XDG_CONFIG_HOME</c>).</param>
    /// <param name="onPath">Tells whether a command is on <c>PATH</c>; null searches the process's <c>PATH</c>.</param>
    public CodingToolsService(string stateFile, string home, Func<string, string?> variable, Func<string, bool>? onPath = null)
    {
        _stateFile = stateFile;
        _home = home;
        _variable = variable;
        _onPath = onPath ?? (command => IsOnPath(command, variable("PATH")));
        _tools = [new ClaudeCodeTool(), new CodexTool(), new OpenCodeTool()];
        _state = Read(stateFile);
    }

    /// <summary>The service for the current user and process environment.</summary>
    public static CodingToolsService ForCurrentUser(string stateFile)
        => new(stateFile, Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), Environment.GetEnvironmentVariable);

    /// <inheritdoc/>
    public event EventHandler? Changed;

    /// <inheritdoc/>
    public IReadOnlyList<CodingToolInfo> Tools => _tools.Select(tool =>
    {
        var path = tool.ConfigPath(_home, _variable);
        var installed = Directory.Exists(Path.GetDirectoryName(path)) || _onPath(tool.Command);
        return new CodingToolInfo(tool.Id, tool.Title, path, installed, tool.UsesAnthropicApi, tool.MinimumContextLength);
    }).ToList();

    /// <inheritdoc/>
    public bool HasConnections
    {
        get
        {
            lock (_gate)
            {
                return _state.Connections.Count > 0;
            }
        }
    }

    /// <inheritdoc/>
    public CodingToolConnection? ConnectionOf(string tool)
    {
        lock (_gate)
        {
            return _state.Connections.FirstOrDefault(connection => connection.Tool == tool);
        }
    }

    /// <inheritdoc/>
    public void Connect(string tool, CodingToolEndpoint endpoint)
    {
        var definition = Find(tool);
        lock (_gate)
        {
            var path = definition.ConfigPath(_home, _variable);
            var previous = _state.Connections.FirstOrDefault(connection => connection.Tool == tool);
            var text = ReadText(path);
            var document = definition.Open(text, path);
            var values = definition.Values(endpoint);
            var original = new Dictionary<string, string?>(StringComparer.Ordinal);
            if (previous is not null && previous.ConfigPath == path)
            {
                // Connected already: the values found now are Studio's own; keep the first connection's originals (and add any new key).
                foreach (var (key, value) in previous.Original)
                {
                    original[key] = value;
                }
            }
            else if (text is not null)
            {
                KeepCopy(definition, text);
            }

            foreach (var (key, _) in values)
            {
                if (!original.ContainsKey(key))
                {
                    original[key] = document.Get(key);
                }
            }

            foreach (var (key, value) in values)
            {
                document.Set(key, value);
            }

            var connection = new CodingToolConnection
            {
                Tool = tool,
                ConfigPath = path,
                FileExisted = previous is not null && previous.ConfigPath == path ? previous.FileExisted : text is not null,
                Model = endpoint.Model,
                BaseUrl = endpoint.BaseUrl,
                ConnectedAt = DateTimeOffset.Now,
                Original = original,
                Written = values.ToDictionary(pair => pair.Key, pair => pair.Value is null ? null : document.Get(pair.Key), StringComparer.Ordinal),
            };

            // Record first: should writing the tool's file be interrupted, a reset still finds what to put back.
            Save(_state with { Connections = [.. _state.Connections.Where(other => other.Tool != tool), connection] });
            WriteText(path, document.Text);
        }

        Changed?.Invoke(this, EventArgs.Empty);
    }

    /// <inheritdoc/>
    public void Reset(string tool)
    {
        lock (_gate)
        {
            if (_state.Connections.FirstOrDefault(connection => connection.Tool == tool) is not { } connection)
            {
                return;
            }

            Restore(connection);
            Save(_state with { Connections = [.. _state.Connections.Where(other => other.Tool != tool)] });
        }

        Changed?.Invoke(this, EventArgs.Empty);
    }

    /// <inheritdoc/>
    public IReadOnlyList<string> ResetAll()
    {
        var errors = new List<string>();
        List<CodingToolConnection> connections;
        lock (_gate)
        {
            connections = [.. _state.Connections];
        }

        foreach (var connection in connections)
        {
            try
            {
                Reset(connection.Tool);
            }
            catch (CodingToolException error)
            {
                errors.Add(error.Message);
            }
        }

        return errors;
    }

    private void Restore(CodingToolConnection connection)
    {
        var text = ReadText(connection.ConfigPath);
        if (text is null)
        {
            // The file is gone: there is nothing of Studio's left to take out.
            return;
        }

        var definition = _tools.FirstOrDefault(tool => tool.Id == connection.Tool);
        if (definition is null)
        {
            return;
        }

        var document = definition.Open(text, connection.ConfigPath);
        foreach (var (key, written) in connection.Written)
        {
            if (document.Get(key) == written && connection.Original.TryGetValue(key, out var original))
            {
                document.Set(key, original);
            }
        }

        if (!connection.FileExisted && document.IsEmpty)
        {
            Delete(connection.ConfigPath);
        }
        else
        {
            WriteText(connection.ConfigPath, document.Text);
        }
    }

    private CodingTool Find(string tool) => _tools.FirstOrDefault(definition => definition.Id == tool)
        ?? throw new ArgumentException($"Unknown coding tool '{tool}'.", nameof(tool));

    /// <summary>Keeps the file as it was before Studio first changed it, beside the state file (<c>coding-tools/&lt;tool&gt;-&lt;time&gt;</c>).</summary>
    private void KeepCopy(CodingTool tool, string text)
    {
        try
        {
            var directory = Path.Combine(Path.GetDirectoryName(Path.GetFullPath(_stateFile))!, "coding-tools");
            Directory.CreateDirectory(directory);
            File.WriteAllText(Path.Combine(directory, $"{tool.Id}-{DateTime.Now:yyyyMMdd-HHmmss}{Path.GetExtension(tool.ConfigPath(_home, _variable))}"), text);
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            // Only a convenience copy; the state file holds what reset needs.
        }
    }

    private static string? ReadText(string path)
    {
        try
        {
            return File.Exists(path) ? File.ReadAllText(path) : null;
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            throw new CodingToolException($"Cannot read {path}: {error.Message}", error);
        }
    }

    private static void WriteText(string path, string text)
    {
        try
        {
            Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path))!);
            var temporary = path + ".sharplight-tmp";
            File.WriteAllText(temporary, text);
            File.Move(temporary, path, overwrite: true);
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            throw new CodingToolException($"Cannot write {path}: {error.Message}", error);
        }
    }

    private static void Delete(string path)
    {
        try
        {
            File.Delete(path);
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            throw new CodingToolException($"Cannot delete {path}: {error.Message}", error);
        }
    }

    private static CodingToolsStateFile Read(string file)
    {
        try
        {
            return File.Exists(file)
                ? JsonSerializer.Deserialize(File.ReadAllText(file), StudioJsonContext.Default.CodingToolsStateFile) ?? new CodingToolsStateFile()
                : new CodingToolsStateFile();
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException or JsonException)
        {
            return new CodingToolsStateFile();
        }
    }

    private void Save(CodingToolsStateFile state)
    {
        try
        {
            if (state.Connections.Count == 0)
            {
                if (File.Exists(_stateFile))
                {
                    File.Delete(_stateFile);
                }
            }
            else
            {
                WriteText(_stateFile, JsonSerializer.Serialize(state, StudioJsonContext.Default.CodingToolsStateFile));
            }
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            throw new CodingToolException($"Cannot write {_stateFile}: {error.Message}", error);
        }

        _state = state;
    }

    private static bool IsOnPath(string command, string? path)
    {
        if (string.IsNullOrEmpty(path))
        {
            return false;
        }

        string[] names = OperatingSystem.IsWindows() ? [command + ".exe", command + ".cmd", command + ".bat", command] : [command];
        foreach (var directory in path.Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries))
        {
            try
            {
                if (names.Any(name => File.Exists(Path.Combine(directory, name))))
                {
                    return true;
                }
            }
            catch (ArgumentException)
            {
                // A malformed PATH entry.
            }
        }

        return false;
    }
}
