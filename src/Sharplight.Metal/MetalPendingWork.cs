using System.Diagnostics;
using Sharplight.Metal.Interop;
using Sharplight.Runtime;

namespace Sharplight.Metal;

/// <summary>
/// The command buffers of one compiled graph (<see cref="CompileOptions.StateScope"/>) on a Metal device that were committed
/// and not waited for yet: an execution returns once its work is committed, and the next access of the graph's shared-storage buffers
/// by the CPU (inputs, outputs, state copies, the next execution) waits here first. Thread-safe.
/// </summary>
internal sealed class MetalPendingWork
{
    private readonly Lock _lock = new();
    /// <summary>The pending execution's command buffers (retained) in commit order; each completes after those before it.</summary>
    private readonly List<nint> _committed = [];
    private MetalSegment? _owner;

    /// <summary>
    /// Takes over a command buffer of an execution of <paramref name="owner"/> that was just committed (retains it). Called right after each
    /// commit, so that the buffers before a failing encode are waited for too.
    /// </summary>
    /// <param name="owner">The segment the work belongs to (gets its GPU time when it completes).</param>
    /// <param name="commandBuffer">The command buffer.</param>
    internal void Add(MetalSegment owner, nint commandBuffer)
    {
        lock (_lock)
        {
            _committed.Add(ObjCRuntime.Send(commandBuffer, Selectors.Retain));
            _owner = owner;
        }
    }

    /// <summary>Waits for the pending execution, if any, reports its times to its segment and throws when a command buffer failed.</summary>
    /// <exception cref="DeviceExecutionException">A command buffer of the execution did not complete: its results are undefined.</exception>
    /// <exception cref="DeviceLostException">The process lost access to the GPU.</exception>
    internal void Wait()
    {
        lock (_lock)
        {
            if (_committed.Count == 0)
            {
                return;
            }

            var owner = _owner!;
            _owner = null;
            using var pool = AutoreleasePool.Push();
            try
            {
                long started = Stopwatch.GetTimestamp();
                foreach (nint commandBuffer in _committed)
                {
                    ObjCRuntime.SendVoid(commandBuffer, Selectors.WaitUntilCompleted);
                }

                double waitMs = Stopwatch.GetElapsedTime(started).TotalMilliseconds;
                foreach (nint commandBuffer in _committed)
                {
                    CheckCompleted(owner.Device, commandBuffer);
                }

                double gpuMs = (ObjCRuntime.SendDouble(_committed[^1], Selectors.GpuEndTime) - ObjCRuntime.SendDouble(_committed[0], Selectors.GpuStartTime)) * 1000;
                owner.Completed(gpuMs, waitMs);
            }
            finally
            {
                foreach (nint commandBuffer in _committed)
                {
                    Foundation.Release(commandBuffer);
                }

                _committed.Clear();
            }
        }
    }

    /// <summary>Throws unless the command buffer completed: any other status (failed, never scheduled) leaves its results undefined.</summary>
    private static void CheckCompleted(IComputeDevice device, nint commandBuffer)
    {
        ulong status = ObjCRuntime.SendUInt64(commandBuffer, Selectors.Status);
        if ((device as MetalDevice)?.CommandBufferFailure?.Invoke() is { } injected)
        {
            throw Failure(device.Info, injected.Status, injected.Code, "injected failure (test hook)", device);
        }

        if (status == MetalConstants.CommandBufferCompleted)
        {
            return;
        }

        nint error = ObjCRuntime.Send(commandBuffer, Selectors.Error);
        ulong code = error == 0 ? 0 : ObjCRuntime.SendUInt64(error, Selectors.Code);
        throw Failure(device.Info, status, code, Foundation.ErrorText(error, "unknown error"), device);
    }

    /// <summary>The provider-neutral exception of a command buffer that did not complete.</summary>
    /// <param name="device">The device.</param>
    /// <param name="status">Its <c>MTLCommandBufferStatus</c>.</param>
    /// <param name="code">Its <c>MTLCommandBufferError</c> (0: none).</param>
    /// <param name="text">The error's description.</param>
    /// <param name="opened">The opened device, so that its owner can retire it after a loss (null in tests).</param>
    internal static Exception Failure(DeviceInfo device, ulong status, ulong code, string text, IComputeDevice? opened = null)
    {
        string details = $"Metal command buffer failed (status {status}, error {code}): {text}";
        return code is MetalConstants.CommandBufferErrorAccessRevoked or MetalConstants.CommandBufferErrorDeviceRemoved
            ? opened is null ? new DeviceLostException(device, details) : new DeviceLostException(opened, details)
            : new DeviceExecutionException(device.Name, details);
    }
}
