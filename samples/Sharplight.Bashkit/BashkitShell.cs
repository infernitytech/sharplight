using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using Sharplight.Bashkit.Interop;

namespace Sharplight.Bashkit;

/// <summary>
/// One sandboxed bashkit shell (virtual filesystem, environment and limits persist between runs) over the C ABI v1.
/// Runs on one instance serialize inside bashkit; separate instances run in parallel. Thread-safe; dispose when done.
/// </summary>
internal sealed unsafe class BashkitShell : IDisposable
{
    private readonly BashkitHandle _handle;

    private BashkitShell(BashkitHandle handle)
    {
        _handle = handle;
    }

    /// <summary>The bashkit package version of the loaded library (e.g. <c>0.23.0</c>).</summary>
    public static string LibraryVersion => Encoding.UTF8.GetString(BashkitNative.Version().AsSpan());

    /// <summary>The compiled capabilities of the loaded library as JSON.</summary>
    public static string CapabilitiesJson => Encoding.UTF8.GetString(BashkitNative.CapabilitiesJson().AsSpan());

    /// <summary>Creates a shell; <paramref name="configJson"/> is bashkit's v1 JSON configuration, <see langword="null"/> for the defaults.</summary>
    public static BashkitShell Create(string? configJson = null)
    {
        uint abi = BashkitNative.AbiVersion();
        if (abi != BashkitNative.AbiVersion1)
        {
            throw new BashkitException(BashkitStatus.Unsupported, $"library ABI {abi}, this binding needs ABI {BashkitNative.AbiVersion1}");
        }

        BashkitStatus status;
        IntPtr bash;
        IntPtr error;
        if (configJson is null)
        {
            status = BashkitNative.CreateDefault(out bash, out error);
        }
        else
        {
            byte[] config = Encoding.UTF8.GetBytes(configJson);
            fixed (byte* p = config)
            {
                status = BashkitNative.CreateJson(new BashkitBytes(p, config.Length), out bash, out error);
            }
        }

        ThrowIfFailed(status, error);
        return new BashkitShell(new BashkitHandle(bash));
    }

    /// <summary>Runs <paramref name="script"/> and returns its buffered output. Cancelling <paramref name="cancellationToken"/> stops
    /// the script at its next command boundary and throws <see cref="OperationCanceledException"/>.</summary>
    public Task<BashkitExecution> ExecuteAsync(string script, CancellationToken cancellationToken = default) =>
        RunAsync(script, null, 0, cancellationToken);

    /// <summary>Runs <paramref name="script"/> and hands every stdout / stderr chunk to <paramref name="output"/> as it is produced
    /// (on the executing thread; the span is valid only during the call). <paramref name="captureLimit"/> bounds the bytes per stream
    /// kept in the returned result (0: none).</summary>
    public Task<BashkitExecution> ExecuteStreamingAsync(string script, BashkitOutput output, int captureLimit = 0,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(output);
        return RunAsync(script, output, captureLimit, cancellationToken);
    }

    /// <summary>Asks a running script to stop at its next command boundary (sticky until the next run starts).</summary>
    public void Cancel()
    {
        using var lease = Lease();
        _ = BashkitNative.Cancel(lease.Handle);
    }

    /// <summary>Writes a file of the virtual filesystem (arbitrary bytes).</summary>
    public void WriteFile(string path, ReadOnlySpan<byte> content)
    {
        using var lease = Lease();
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

    /// <summary>Reads a file of the virtual filesystem.</summary>
    public byte[] ReadFile(string path)
    {
        using var lease = Lease();
        byte[] p = Encoding.UTF8.GetBytes(path);
        IntPtr buffer;
        IntPtr error;
        BashkitStatus status;
        fixed (byte* pp = p)
        {
            status = BashkitNative.ReadFile(lease.Handle, new BashkitBytes(pp, p.Length), out buffer, out error);
        }

        ThrowIfFailed(status, error);
        try
        {
            return BashkitNative.BufferBytes(buffer).AsSpan().ToArray();
        }
        finally
        {
            BashkitNative.BufferFree(buffer);
        }
    }

    /// <summary>Creates a directory of the virtual filesystem.</summary>
    public void CreateDirectory(string path, bool recursive = true) => PathCall(path, recursive, &BashkitNative.Mkdir);

    /// <summary>Removes a file or directory of the virtual filesystem.</summary>
    public void Remove(string path, bool recursive = false) => PathCall(path, recursive, &BashkitNative.Remove);

    /// <inheritdoc/>
    public void Dispose() => _handle.Dispose();

    private void PathCall(string path, bool recursive, delegate*<IntPtr, BashkitBytes, uint, out IntPtr, BashkitStatus> call)
    {
        using var lease = Lease();
        byte[] p = Encoding.UTF8.GetBytes(path);
        IntPtr error;
        BashkitStatus status;
        fixed (byte* pp = p)
        {
            status = call(lease.Handle, new BashkitBytes(pp, p.Length), recursive ? 1u : 0u, out error);
        }

        ThrowIfFailed(status, error);
    }

    private Task<BashkitExecution> RunAsync(string script, BashkitOutput? output, int captureLimit, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(script);
        cancellationToken.ThrowIfCancellationRequested();
        // bashkit_execute blocks its thread for the whole run (its own current-thread tokio runtime), so it gets a pool thread.
        return Task.Run(() =>
        {
            using var lease = Lease();
            _ = BashkitNative.ClearCancel(lease.Handle);
            IntPtr handle = lease.Handle;
            using var registration = cancellationToken.Register(() => BashkitNative.Cancel(handle));
            byte[] s = Encoding.UTF8.GetBytes(script);
            BashkitStatus status;
            IntPtr result;
            IntPtr error;
            var context = output is null ? default : GCHandle.Alloc(output);
            try
            {
                fixed (byte* ps = s)
                {
                    var bytes = new BashkitBytes(ps, s.Length);
                    status = output is null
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

            ThrowIfFailed(status, error);
            return ReadResult(result);
        }, CancellationToken.None);
    }

    [UnmanagedCallersOnly(CallConvs = [typeof(CallConvCdecl)])]
    private static uint OnOutput(IntPtr context, uint stream, BashkitBytes bytes)
    {
        try
        {
            var output = (BashkitOutput)GCHandle.FromIntPtr(context).Target!;
            output((BashkitStream)stream, bytes.AsSpan());
            return 0;
        }
        catch (Exception)
        {
            // An exception must not unwind into Rust; a nonzero return makes bashkit fail the run instead.
            return 1;
        }
    }

    private static BashkitExecution ReadResult(IntPtr result)
    {
        try
        {
            uint flags = BashkitNative.ResultFlags(result);
            var env = BashkitNative.ResultFinalEnvJson(result).AsSpan();
            return new BashkitExecution(
                BashkitNative.ResultExitCode(result),
                BashkitNative.ResultStdout(result).AsSpan().ToArray(),
                Encoding.UTF8.GetString(BashkitNative.ResultStderr(result).AsSpan()),
                (flags & BashkitNative.ResultStdoutTruncated) != 0,
                (flags & BashkitNative.ResultStderrTruncated) != 0,
                env.IsEmpty ? null : Encoding.UTF8.GetString(env));
        }
        finally
        {
            BashkitNative.ResultFree(result);
        }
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

    private HandleLease Lease() => new(_handle);
}
