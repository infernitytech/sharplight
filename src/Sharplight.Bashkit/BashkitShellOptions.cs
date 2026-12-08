using System.Text.Json;

namespace Sharplight.Bashkit;

/// <summary>
/// The configuration of a <see cref="BashkitShell"/>: bashkit's v1 configuration as typed properties. Unset values keep bashkit's
/// defaults (the <see cref="BashkitProfile.Standard"/> profile, working directory <c>/home/user</c>, user <c>sandbox</c>, no network).
/// The options are read once, when the shell is created.
/// </summary>
public sealed class BashkitShellOptions
{
    /// <summary>The baseline of the resource limits.</summary>
    public BashkitProfile Profile { get; set; } = BashkitProfile.Standard;

    /// <summary>The initial working directory inside the sandbox.</summary>
    public string? WorkingDirectory { get; set; }

    /// <summary>Environment variables of the shell.</summary>
    public IDictionary<string, string> Environment { get; } = new Dictionary<string, string>(StringComparer.Ordinal);

    /// <summary>Text files the virtual filesystem starts with, by absolute path (parent directories are created). Use
    /// <see cref="BashkitShell.WriteFile(string, ReadOnlySpan{byte})"/> for arbitrary bytes.</summary>
    public IDictionary<string, string> Files { get; } = new Dictionary<string, string>(StringComparer.Ordinal);

    /// <summary>Overrides of the profile's resource limits.</summary>
    public BashkitLimits Limits { get; set; } = new();

    /// <summary>The user name scripts see (<c>whoami</c>, <c>$USER</c>).</summary>
    public string? UserName { get; set; }

    /// <summary>The host name scripts see.</summary>
    public string? HostName { get; set; }

    /// <summary>Makes the virtual filesystem read-only for scripts and for the shell's file methods (it then holds only <see cref="Files"/>).</summary>
    public bool ReadOnlyFileSystem { get; set; }

    /// <summary>Returns the shell's variables after every run (<see cref="BashkitExecution.FinalEnvironment"/>).</summary>
    public bool CaptureFinalEnvironment { get; set; }

    /// <summary>Host directories inside the sandbox. Each must lie under one of <see cref="AllowedMountPaths"/>.</summary>
    public IList<BashkitMount> Mounts { get; } = [];

    /// <summary>The host directories mounts may come from (prefixes). bashkit refuses sensitive ones (home directories, <c>/etc</c>,
    /// <c>.ssh</c>, ...) unless a mount's directory is listed here exactly. Without entries no host directory can be mounted.</summary>
    public IList<string> AllowedMountPaths { get; } = [];

    /// <summary>Enables <c>python3</c> inside the sandbox: bashkit's embedded interpreter of a Python subset (not CPython).</summary>
    public bool Python { get; set; }

    /// <summary>Enables TypeScript inside the sandbox (bashkit's embedded interpreter).</summary>
    public bool TypeScript { get; set; }

    /// <summary>
    /// Whether the shell renews its bashkit session before one of the session limits of bashkit's C ABI v1 would stop it (1,000 runs
    /// and 100,000 commands per instance, not configurable): it creates a new instance from these options and carries the files, the
    /// working directory, variables, functions, aliases, shell options and traps over (see <see cref="BashkitShell"/> for what a
    /// renewal keeps). Default <see langword="true"/>. When off, the run after the limit fails with a <see cref="BashkitException"/>.
    /// </summary>
    public bool RenewSession { get; set; } = true;

    /// <summary>The most commands one run can execute under these options, or <see langword="null"/> when the profile sets no count.</summary>
    internal int? CommandsPerRun => Limits?.MaxCommands ?? Profile switch
    {
        BashkitProfile.Standard => 10_000,
        BashkitProfile.Hardened => 2_500,
        _ => null,
    };

    /// <summary>Writes bashkit's v1 JSON configuration.</summary>
    internal byte[] ToJson()
    {
        using var stream = new MemoryStream();
        using (var json = new Utf8JsonWriter(stream))
        {
            json.WriteStartObject();
            json.WriteNumber("schema_version", 1);
            json.WriteString("profile", Profile switch
            {
                BashkitProfile.Standard => "standard",
                BashkitProfile.Hardened => "hardened",
                BashkitProfile.Interactive => "interactive",
                _ => throw new ArgumentOutOfRangeException(nameof(Profile), Profile, "unknown bashkit profile"),
            });
            WriteString(json, "cwd", WorkingDirectory);
            WriteMap(json, "env", Environment);
            WriteMap(json, "files", Files);
            var limits = Limits ?? new BashkitLimits();
            if (limits.Timeout is not null || limits.ParserTimeout is not null || limits.MaxCommands is not null
                || limits.MaxInputBytes is not null || limits.MaxOutputBytes is not null)
            {
                json.WriteStartObject("limits");
                WriteNumber(json, "timeout_ms", Milliseconds(limits.Timeout, nameof(BashkitLimits.Timeout)));
                WriteNumber(json, "parser_timeout_ms", Milliseconds(limits.ParserTimeout, nameof(BashkitLimits.ParserTimeout)));
                WriteNumber(json, "max_commands", limits.MaxCommands);
                WriteNumber(json, "max_input_bytes", limits.MaxInputBytes);
                WriteNumber(json, "max_output_bytes", limits.MaxOutputBytes);
                json.WriteEndObject();
            }

            WriteString(json, "username", UserName);
            WriteString(json, "hostname", HostName);
            WriteFlag(json, "readonly_filesystem", ReadOnlyFileSystem);
            WriteFlag(json, "capture_final_env", CaptureFinalEnvironment);
            WriteFlag(json, "python", Python);
            WriteFlag(json, "typescript", TypeScript);
            if (Mounts.Count > 0)
            {
                json.WriteStartArray("mounts");
                foreach (var mount in Mounts)
                {
                    json.WriteStartObject();
                    json.WriteString("path", mount.Path);
                    json.WriteString("root", mount.HostDirectory);
                    json.WriteBoolean("writable", mount.Writable);
                    json.WriteEndObject();
                }

                json.WriteEndArray();
            }

            if (AllowedMountPaths.Count > 0)
            {
                json.WriteStartArray("allowed_mount_paths");
                foreach (string path in AllowedMountPaths)
                {
                    json.WriteStringValue(path);
                }

                json.WriteEndArray();
            }

            json.WriteEndObject();
        }

        return stream.ToArray();
    }

    private static long? Milliseconds(TimeSpan? value, string name)
    {
        if (value is not { } time)
        {
            return null;
        }

        if (time <= TimeSpan.Zero)
        {
            throw new ArgumentOutOfRangeException(name, time, "a bashkit time limit must be positive");
        }

        return Math.Max(1, (long)time.TotalMilliseconds);
    }

    private static void WriteString(Utf8JsonWriter json, string name, string? value)
    {
        if (value is not null)
        {
            json.WriteString(name, value);
        }
    }

    private static void WriteNumber(Utf8JsonWriter json, string name, long? value)
    {
        if (value is { } number)
        {
            if (number < 0)
            {
                throw new ArgumentOutOfRangeException(name, number, "a bashkit limit must not be negative");
            }

            json.WriteNumber(name, number);
        }
    }

    private static void WriteFlag(Utf8JsonWriter json, string name, bool value)
    {
        if (value)
        {
            json.WriteBoolean(name, true);
        }
    }

    private static void WriteMap(Utf8JsonWriter json, string name, IDictionary<string, string> values)
    {
        if (values.Count == 0)
        {
            return;
        }

        json.WriteStartObject(name);
        foreach (var (key, value) in values)
        {
            json.WriteString(key, value);
        }

        json.WriteEndObject();
    }
}
