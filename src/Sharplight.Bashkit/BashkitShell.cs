using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using Sharplight.Bashkit.Interop;

namespace Sharplight.Bashkit;

/// <summary>
/// One sandboxed bash shell in this process (bashkit over its C ABI v1): a virtual in-memory filesystem, about 230 commands
/// (coreutils, grep, sed, awk, jq, find, tar, ...), resource limits, no host processes and no network. Files, variables, functions
/// and the working directory persist between runs. Thread-safe: calls on one shell run one after the other, separate shells run in
/// parallel. Dispose when done.
/// </summary>
/// <remarks>
/// <para><b>Session renewal.</b> A bashkit instance stops after 1,000 runs or 100,000 commands (fixed in C ABI v1). Unless
/// <see cref="BashkitShellOptions.RenewSession"/> is off, the shell replaces its instance before a run could hit either limit: before
/// the 1,000th run, and when the commands of the runs so far, each counted as the most one run may execute
/// (<see cref="BashkitLimits.MaxCommands"/>, else the profile's 10,000 / 2,500), leave less than one more run of the budget. bashkit
/// does not report the commands a run really used, so this is a worst case: with the standard profile the shell renews about every
/// 9 runs, with <c>MaxCommands = 500</c> about every 190. A renewal takes a few extra runs and copies the files that differ from a
/// fresh shell.</para>
/// <para>A renewal keeps what bashkit itself keeps between runs: files, directories, symbolic links and permission bits of the
/// virtual filesystem; the working directory; variables (with their attributes), functions, aliases, <c>shopt</c> options, the umask
/// and the positional parameters; host mounts. (<c>set</c> options, traps and <c>$?</c> end with every run in bashkit.) It does not
/// keep file modification times, <c>OLDPWD</c>, and state of the embedded python / typescript interpreters. While it renews, the
/// shell writes its state into a file <c>/.bashkit-session-*</c> of the sandbox for a moment.</para>
/// </remarks>
public sealed unsafe partial class BashkitShell : IDisposable
{
    private readonly Lock _gate = new();
    private readonly byte[] _config;
    private readonly bool _renew;
    private readonly bool _readOnly;
    private readonly int _commandsPerRun;
    private readonly List<string> _mountPaths;
    private readonly Dictionary<string, BashkitMount> _addedMounts = new(StringComparer.Ordinal);
    private readonly List<string> _removedMounts = [];
    private volatile BashkitHandle _handle;
    private volatile bool _disposed;
    private int _runs;
    private long _commands;
    private int _runsSinceRenewal;
    private int _renewals;

    private BashkitShell(BashkitShellOptions options)
    {
        _config = options.ToJson();
        _renew = options.RenewSession;
        _readOnly = options.ReadOnlyFileSystem;
        _commandsPerRun = Math.Min(options.CommandsPerRun ?? SessionCommands, SessionCommands);
        _mountPaths = [.. options.Mounts.Select(m => m.Path)];
        _handle = CreateHandle(_config);
    }

    /// <summary>How often this shell has renewed its bashkit session so far (see the remarks of <see cref="BashkitShell"/>).</summary>
    public int SessionRenewals
    {
        get
        {
            lock (_gate)
            {
                return _renewals;
            }
        }
    }

    /// <summary>Creates a shell.</summary>
    /// <param name="options">The configuration; <see langword="null"/> for bashkit's defaults.</param>
    /// <exception cref="BashkitException">bashkit rejected the configuration, or the loaded library has another ABI version.</exception>
    /// <exception cref="DllNotFoundException">The native library was not found (see <see cref="BashkitLibrary"/>).</exception>
    public static BashkitShell Create(BashkitShellOptions? options = null)
    {
        uint abi = BashkitNative.AbiVersion();
        if (abi != BashkitNative.AbiVersion1)
        {
            throw new BashkitException(BashkitStatus.Unsupported, $"library ABI {abi}, this binding needs ABI {BashkitNative.AbiVersion1}");
        }

        return new BashkitShell(options ?? new BashkitShellOptions());
    }

    /// <summary>Runs <paramref name="script"/> and returns its buffered output. A nonzero exit code is a normal result.</summary>
    /// <param name="script">The bash script.</param>
    /// <param name="cancellationToken">Stops the script at its next command boundary (a long builtin such as <c>sleep</c> runs to
    /// its end; <see cref="BashkitLimits.Timeout"/> is the hard stop) and makes the task throw <see cref="OperationCanceledException"/>.
    /// The shell stays usable.</param>
    /// <exception cref="BashkitException">bashkit stopped the script (a resource limit) or could not run it.</exception>
    public Task<BashkitExecution> ExecuteAsync(string script, CancellationToken cancellationToken = default) =>
        RunAsync(script, null, 0, cancellationToken);

    /// <summary>Runs <paramref name="script"/> and hands every stdout / stderr chunk to <paramref name="output"/> as it is produced.</summary>
    /// <param name="script">The bash script.</param>
    /// <param name="output">Called on the executing thread for each chunk; the span is valid only during the call. An exception it
    /// throws fails the run (it is the inner exception of the <see cref="BashkitException"/>).</param>
    /// <param name="captureLimit">The bytes per stream that are also kept in the returned result (0: none).</param>
    /// <param name="cancellationToken">As for <see cref="ExecuteAsync"/>.</param>
    /// <exception cref="BashkitException">bashkit stopped the script, could not run it, or <paramref name="output"/> threw.</exception>
    public Task<BashkitExecution> ExecuteStreamingAsync(string script, BashkitOutput output, int captureLimit = 0,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(output);
        ArgumentOutOfRangeException.ThrowIfNegative(captureLimit);
        return RunAsync(script, output, captureLimit, cancellationToken);
    }

    /// <summary>Asks the running script to stop at its next command boundary. Without a running script the next run clears the request.</summary>
    public void Cancel()
    {
        try
        {
            using var lease = new HandleLease(_handle);
            _ = BashkitNative.Cancel(lease.Handle);
        }
        catch (ObjectDisposedException)
        {
            // Disposed, or the session was renewed between reading the handle and using it: nothing is running on it any more.
        }
    }

    /// <summary>Writes a file of the virtual filesystem (arbitrary bytes), replacing an existing one.</summary>
    /// <param name="path">The absolute path inside the sandbox.</param>
    /// <param name="content">The file's bytes; read during the call.</param>
    /// <exception cref="BashkitException">The write failed (read-only filesystem, a filesystem limit, a missing parent directory).</exception>
    public void WriteFile(string path, ReadOnlySpan<byte> content)
    {
        ArgumentNullException.ThrowIfNull(path);
        lock (_gate)
        {
            WriteFile(Current(), path, content);
        }
    }

    /// <summary>Writes a text file of the virtual filesystem as UTF-8, replacing an existing one.</summary>
    /// <param name="path">The absolute path inside the sandbox.</param>
    /// <param name="text">The file's text.</param>
    /// <exception cref="BashkitException">The write failed.</exception>
    public void WriteFile(string path, string text)
    {
        ArgumentNullException.ThrowIfNull(text);
        WriteFile(path, Encoding.UTF8.GetBytes(text));
    }

    /// <summary>Reads a file of the virtual filesystem into a new array (for files of unknown or large size prefer
    /// <see cref="ReadFile(string, IBufferWriter{byte})"/>).</summary>
    /// <param name="path">The absolute path inside the sandbox.</param>
    /// <exception cref="BashkitException">The file does not exist or is a directory.</exception>
    public byte[] ReadFile(string path)
    {
        ArgumentNullException.ThrowIfNull(path);
        lock (_gate)
        {
            return ReadFile(Current(), path);
        }
    }

    /// <summary>Reads a file of the virtual filesystem into <paramref name="destination"/>.</summary>
    /// <param name="path">The absolute path inside the sandbox.</param>
    /// <param name="destination">Receives the file's bytes.</param>
    /// <exception cref="BashkitException">The file does not exist or is a directory.</exception>
    public void ReadFile(string path, IBufferWriter<byte> destination)
    {
        ArgumentNullException.ThrowIfNull(path);
        ArgumentNullException.ThrowIfNull(destination);
        lock (_gate)
        {
            IntPtr buffer = ReadFileBuffer(Current(), path);
            try
            {
                destination.Write(BashkitNative.BufferBytes(buffer).AsSpan());
            }
            finally
            {
                BashkitNative.BufferFree(buffer);
            }
        }
    }

    /// <summary>Creates a directory of the virtual filesystem.</summary>
    /// <param name="path">The absolute path inside the sandbox.</param>
    /// <param name="recursive">Whether missing parent directories are created too.</param>
    /// <exception cref="BashkitException">The directory could not be created.</exception>
    public void CreateDirectory(string path, bool recursive = true)
    {
        ArgumentNullException.ThrowIfNull(path);
        lock (_gate)
        {
            PathCall(Current(), path, recursive, &BashkitNative.Mkdir);
        }
    }

    /// <summary>Removes a file or directory of the virtual filesystem.</summary>
    /// <param name="path">The absolute path inside the sandbox.</param>
    /// <param name="recursive">Whether a directory is removed with its content.</param>
    /// <exception cref="BashkitException">The path does not exist, or is a directory with content and <paramref name="recursive"/> is off.</exception>
    public void Remove(string path, bool recursive = false)
    {
        ArgumentNullException.ThrowIfNull(path);
        lock (_gate)
        {
            PathCall(Current(), path, recursive, &BashkitNative.Remove);
        }
    }

    /// <summary>Mounts a host directory into the running sandbox. Its directory must lie under one of the
    /// <see cref="BashkitShellOptions.AllowedMountPaths"/> the shell was created with.</summary>
    /// <param name="mount">The mount.</param>
    /// <exception cref="BashkitException">bashkit refused the mount.</exception>
    public void Mount(BashkitMount mount)
    {
        ArgumentNullException.ThrowIfNull(mount);
        lock (_gate)
        {
            Mount(Current(), mount);
            _addedMounts[mount.Path] = mount;
            _removedMounts.Remove(mount.Path);
        }
    }

    /// <summary>Removes a mount.</summary>
    /// <param name="path">The mount's path inside the sandbox.</param>
    /// <exception cref="BashkitException">Nothing is mounted there.</exception>
    public void Unmount(string path)
    {
        ArgumentNullException.ThrowIfNull(path);
        lock (_gate)
        {
            Unmount(Current(), path);
            if (!_addedMounts.Remove(path) && _mountPaths.Remove(path))
            {
                // A mount of the options: a renewed instance gets it again from the configuration and has to drop it.
                _removedMounts.Add(path);
            }
        }
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        _disposed = true;
        _handle.Dispose();
    }

    private static BashkitHandle CreateHandle(byte[] config)
    {
        BashkitStatus status;
        IntPtr bash;
        IntPtr error;
        fixed (byte* p = config)
        {
            status = BashkitNative.CreateJson(new BashkitBytes(p, config.Length), out bash, out error);
        }

        ThrowIfFailed(status, error);
        return new BashkitHandle(bash);
    }

    private static void WriteFile(BashkitHandle owner, string path, ReadOnlySpan<byte> content)
    {
        using var lease = new HandleLease(owner);
        byte[] p = Encoding.UTF8.GetBytes(path);
        IntPtr error;
        BashkitStatus status;
        fixed (byte* pp = p)
        fixed (byte* pc = content)
        {
            status = BashkitNative.WriteFile(lease.Handle, new BashkitBytes(pp, p.Length), new BashkitBytes(pc, content.Length), out error);
        }

        ThrowIfFailed(status, error);
    }

    private static byte[] ReadFile(BashkitHandle owner, string path)
    {
        IntPtr buffer = ReadFileBuffer(owner, path);
        try
        {
            return BashkitNative.BufferBytes(buffer).AsSpan().ToArray();
        }
        finally
        {
            BashkitNative.BufferFree(buffer);
        }
    }

    private static IntPtr ReadFileBuffer(BashkitHandle owner, string path)
    {
        using var lease = new HandleLease(owner);
        byte[] p = Encoding.UTF8.GetBytes(path);
        IntPtr buffer;
        IntPtr error;
        BashkitStatus status;
        fixed (byte* pp = p)
        {
            status = BashkitNative.ReadFile(lease.Handle, new BashkitBytes(pp, p.Length), out buffer, out error);
        }

        ThrowIfFailed(status, error);
        return buffer;
    }

    private static void Mount(BashkitHandle owner, BashkitMount mount)
    {
        using var lease = new HandleLease(owner);
        byte[] p = Encoding.UTF8.GetBytes(mount.Path);
        byte[] h = Encoding.UTF8.GetBytes(mount.HostDirectory);
        IntPtr error;
        BashkitStatus status;
        fixed (byte* pp = p)
        fixed (byte* ph = h)
        {
            status = BashkitNative.Mount(lease.Handle, new BashkitBytes(pp, p.Length), new BashkitBytes(ph, h.Length), mount.Writable ? 1u : 0u, out error);
        }

        ThrowIfFailed(status, error);
    }

    private static void Unmount(BashkitHandle owner, string path)
    {
        using var lease = new HandleLease(owner);
        byte[] p = Encoding.UTF8.GetBytes(path);
        IntPtr error;
        BashkitStatus status;
        fixed (byte* pp = p)
        {
            status = BashkitNative.Unmount(lease.Handle, new BashkitBytes(pp, p.Length), out error);
        }

        ThrowIfFailed(status, error);
    }

    private static void PathCall(BashkitHandle owner, string path, bool recursive, delegate*<IntPtr, BashkitBytes, uint, out IntPtr, BashkitStatus> call)
    {
        using var lease = new HandleLease(owner);
        byte[] p = Encoding.UTF8.GetBytes(path);
        IntPtr error;
        BashkitStatus status;
        fixed (byte* pp = p)
        {
            status = call(lease.Handle, new BashkitBytes(pp, p.Length), recursive ? 1u : 0u, out error);
        }

        ThrowIfFailed(status, error);
    }

    private BashkitHandle Current()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return _handle;
    }

    private Task<BashkitExecution> RunAsync(string script, BashkitOutput? output, int captureLimit, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(script);
        ObjectDisposedException.ThrowIf(_disposed, this);
        cancellationToken.ThrowIfCancellationRequested();
        // bashkit_execute blocks its thread for the whole run (its own current-thread tokio runtime), so it gets a pool thread.
        return Task.Run(() =>
        {
            lock (_gate)
            {
                var owner = Current();
                if (_renew && SessionEnds())
                {
                    owner = Renew(owner);
                }

                _runs++;
                _runsSinceRenewal++;
                _commands += _commandsPerRun;
                return Run(owner, script, output, captureLimit, cancellationToken);
            }
        }, CancellationToken.None);
    }

    /// <summary>One blocking run on <paramref name="owner"/>.</summary>
    private static BashkitExecution Run(BashkitHandle owner, string script, BashkitOutput? output, int captureLimit, CancellationToken cancellationToken)
    {
        using var lease = new HandleLease(owner);
        IntPtr handle = lease.Handle;
        _ = BashkitNative.ClearCancel(handle);
        using var registration = cancellationToken.Register(() => BashkitNative.Cancel(handle));
        byte[] s = Encoding.UTF8.GetBytes(script);
        BashkitStatus status;
        IntPtr result;
        IntPtr error;
        var relay = output is null ? null : new OutputRelay(output);
        var context = relay is null ? default : GCHandle.Alloc(relay);
        try
        {
            fixed (byte* ps = s)
            {
                var bytes = new BashkitBytes(ps, s.Length);
                status = relay is null
                    ? BashkitNative.Execute(handle, bytes, out result, out error)
                    : BashkitNative.ExecuteStreaming(handle, bytes, (nuint)captureLimit, &OnOutput, GCHandle.ToIntPtr(context), out result, out error);
            }
        }
        finally
        {
            if (context.IsAllocated)
            {
                context.Free();
            }
        }

        if (status == BashkitStatus.Cancelled && cancellationToken.IsCancellationRequested)
        {
            FreeError(error);
            throw new OperationCanceledException(cancellationToken);
        }

        if (status != BashkitStatus.Ok && relay?.Error is { } thrown)
        {
            FreeError(error);
            throw new BashkitException(status, $"the output callback failed: {thrown.Message}", thrown);
        }

        ThrowIfFailed(status, error);
        return ReadResult(result);
    }

    [UnmanagedCallersOnly(CallConvs = [typeof(CallConvCdecl)])]
    private static uint OnOutput(IntPtr context, uint stream, BashkitBytes bytes)
    {
        var relay = (OutputRelay)GCHandle.FromIntPtr(context).Target!;
        try
        {
            relay.Output((BashkitStream)stream, bytes.AsSpan());
            return 0;
        }
        catch (Exception e)
        {
            // An exception must not unwind into Rust; a nonzero return makes bashkit fail the run instead.
            relay.Error = e;
            return 1;
        }
    }

    private static BashkitExecution ReadResult(IntPtr result)
    {
        try
        {
            uint flags = BashkitNative.ResultFlags(result);
            return new BashkitExecution(
                BashkitNative.ResultExitCode(result),
                BashkitNative.ResultStdout(result).AsSpan().ToArray(),
                Encoding.UTF8.GetString(BashkitNative.ResultStderr(result).AsSpan()),
                (flags & BashkitNative.ResultStdoutTruncated) != 0,
                (flags & BashkitNative.ResultStderrTruncated) != 0,
                ReadEnvironment(BashkitNative.ResultFinalEnvJson(result).AsSpan()));
        }
        finally
        {
            BashkitNative.ResultFree(result);
        }
    }

    private static Dictionary<string, string>? ReadEnvironment(ReadOnlySpan<byte> json)
    {
        if (json.IsEmpty)
        {
            return null;
        }

        var values = new Dictionary<string, string>(StringComparer.Ordinal);
        var reader = new Utf8JsonReader(json);
        string? name = null;
        while (reader.Read())
        {
            if (reader.CurrentDepth != 1)
            {
                continue;
            }

            if (reader.TokenType == JsonTokenType.PropertyName)
            {
                name = reader.GetString();
            }
            else if (reader.TokenType == JsonTokenType.String && name is not null)
            {
                values[name] = reader.GetString() ?? "";
            }
        }

        return values;
    }

    private static void ThrowIfFailed(BashkitStatus status, IntPtr error)
    {
        if (status == BashkitStatus.Ok)
        {
            FreeError(error);
            return;
        }

        string message = "(no message)";
        if (error != IntPtr.Zero)
        {
            message = Encoding.UTF8.GetString(BashkitNative.ErrorMessage(error).AsSpan());
            BashkitNative.ErrorFree(error);
        }

        throw new BashkitException(status, message);
    }

    private static void FreeError(IntPtr error)
    {
        if (error != IntPtr.Zero)
        {
            BashkitNative.ErrorFree(error);
        }
    }
}
