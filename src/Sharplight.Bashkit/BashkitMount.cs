namespace Sharplight.Bashkit;

/// <summary>A host directory that appears inside the sandbox (needs the library's <c>realfs-mounts</c> capability). The directory must
/// lie under one of the shell's <see cref="BashkitShellOptions.AllowedMountPaths"/>.</summary>
public sealed class BashkitMount
{
    /// <summary>Creates a mount.</summary>
    /// <param name="path">The path inside the sandbox, e.g. <c>/mnt/data</c>.</param>
    /// <param name="hostDirectory">The directory of the host.</param>
    /// <param name="writable">Whether scripts may change the host directory (default: read-only).</param>
    public BashkitMount(string path, string hostDirectory, bool writable = false)
    {
        ArgumentException.ThrowIfNullOrEmpty(path);
        ArgumentException.ThrowIfNullOrEmpty(hostDirectory);
        Path = path;
        HostDirectory = hostDirectory;
        Writable = writable;
    }

    /// <summary>The path inside the sandbox.</summary>
    public string Path { get; }

    /// <summary>The directory of the host.</summary>
    public string HostDirectory { get; }

    /// <summary>Whether scripts may change the host directory.</summary>
    public bool Writable { get; }
}
