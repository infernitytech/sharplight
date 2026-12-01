using System.Diagnostics;
using Sharplight.Metal.Interop;

namespace Sharplight.Metal;

/// <summary>
/// The command buffers of one compiled graph (<see cref="Runtime.CompileOptions.StateScope"/>) on a Metal device that were committed
/// and not waited for yet: an execution returns once its work is committed, and the next access of the graph's shared-storage buffers
/// by the CPU (inputs, outputs, state copies, the next execution) waits here first. Thread-safe.
/// </summary>
internal sealed class MetalPendingWork
{
    private readonly Lock _lock = new();
    /// <summary>The first and last command buffer of the pending execution (retained), or 0.</summary>
    private nint _first;
    private nint _last;
    private MetalSegment? _owner;

    /// <summary>Takes over the committed command buffers of an execution of <paramref name="owner"/> (retains them).</summary>
    /// <param name="owner">The segment the work belongs to (gets its GPU time when it completes).</param>
    /// <param name="first">The execution's first command buffer.</param>
    /// <param name="last">Its last command buffer (the same as <paramref name="first"/> for a single one); completes after the others.</param>
    internal void Submit(MetalSegment owner, nint first, nint last)
    {
        lock (_lock)
        {
            Debug.Assert(_last == 0, "The previous execution was not waited for.");
            _first = ObjCRuntime.Send(first, Selectors.Retain);
            _last = last == first ? 0 : ObjCRuntime.Send(last, Selectors.Retain);
            _owner = owner;
        }
    }

    /// <summary>Waits for the pending execution, if any, reports its times to its segment and throws when a command buffer failed.</summary>
    /// <exception cref="InvalidOperationException">A command buffer of the execution failed.</exception>
    internal void Wait()
    {
        lock (_lock)
        {
            if (_first == 0)
            {
                return;
            }

            nint first = _first;
            nint last = _last == 0 ? _first : _last;
            var owner = _owner!;
            _first = 0;
            _last = 0;
            _owner = null;
            using var pool = AutoreleasePool.Push();
            try
            {
                long started = Stopwatch.GetTimestamp();
                ObjCRuntime.SendVoid(last, Selectors.WaitUntilCompleted);
                double waitMs = Stopwatch.GetElapsedTime(started).TotalMilliseconds;
                CheckCompleted(last);
                CheckCompleted(first);
                double gpuMs = (ObjCRuntime.SendDouble(last, Selectors.GpuEndTime) - ObjCRuntime.SendDouble(first, Selectors.GpuStartTime)) * 1000;
                owner.Completed(gpuMs, waitMs);
            }
            finally
            {
                Foundation.Release(first);
                if (last != first)
                {
                    Foundation.Release(last);
                }
            }
        }
    }

    private static void CheckCompleted(nint commandBuffer)
    {
        ulong status = ObjCRuntime.SendUInt64(commandBuffer, Selectors.Status);
        if (status == MetalConstants.CommandBufferError)
        {
            throw new InvalidOperationException("Metal command buffer failed: " + Foundation.ErrorText(ObjCRuntime.Send(commandBuffer, Selectors.Error), "unknown error"));
        }
    }
}
