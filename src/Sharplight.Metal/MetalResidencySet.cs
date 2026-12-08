using System.Diagnostics;
using Sharplight.Metal.Interop;

namespace Sharplight.Metal;

/// <summary>
/// One <c>MTLResidencySet</c> per device (macOS 15+), attached to each of the device's command queues (the default one and the models' own,
/// <see cref="MetalDevice.AcquireQueue"/>): every buffer the device allocates or
/// wraps is added once, so command buffers need no per-encoder <c>useResources</c> over all of a segment's buffers (whose cost grows
/// with the buffer count of large models), and Metal can make the set resident ahead of the first dispatch
/// (<c>requestResidency</c>). Additions are committed before the next execution (<see cref="CommitPending"/>); a removal is committed
/// at once, before the caller releases the buffer. <c>SHARPLIGHT_MTL_RESIDENCY_SET=0</c> keeps <c>useResources</c>.
/// </summary>
internal sealed unsafe class MetalResidencySet : IDisposable
{
    /// <summary>Initial capacity of the set (allocations; it grows as needed).</summary>
    private const nuint InitialCapacity = 256;

    /// <summary><c>SHARPLIGHT_LOAD_TIMING</c> reports commits of at least this many bytes ...</summary>
    private const long MinReportedBytes = 16 << 20;

    /// <summary>... or that took at least this long.</summary>
    private const double MinReportedMs = 5;

    /// <summary>Period of the requests that keep the set resident during an upload (<see cref="BeginKeepResident"/>).</summary>
    private const int KeepResidentPeriodMs = 250;

    private readonly Lock _lock = new();
    /// <summary>Uploads in progress (<see cref="BeginKeepResident"/>), their timer and the end of the last one's linger (guarded by <see cref="_lock"/>).</summary>
    private int _keepers;
    private Timer? _keepTimer;
    private long _keepUntil;
    /// <summary>The queues the set is attached to (guarded by <see cref="_lock"/>).</summary>
    private readonly List<nint> _queues = [];
    private bool _pending;
    private bool _disposed;
    private int _pendingCount;
    private long _pendingBytes;
    private int _count;
    private long _bytes;

    private MetalResidencySet(nint handle, nint queue)
    {
        Handle = handle;
        _queues.Add(queue);
    }

    /// <summary>The retained <c>MTLResidencySet</c>.</summary>
    internal nint Handle { get; }

    /// <summary>
    /// Creates the set on <paramref name="device"/> and attaches it to <paramref name="queue"/>; null before macOS 15, when the device
    /// has no residency sets, when Metal refuses one, or with <c>SHARPLIGHT_MTL_RESIDENCY_SET=0</c> (<paramref name="reason"/> says
    /// which).
    /// </summary>
    internal static MetalResidencySet? TryCreate(nint device, nint queue, out string? reason)
    {
        reason = !DiagnosticSwitches.ResidencySet ? "SHARPLIGHT_MTL_RESIDENCY_SET=0"
            : !OperatingSystem.IsMacOSVersionAtLeast(15) ? "needs macOS 15"
            : ObjCRuntime.SendBool(device, Selectors.RespondsToSelector, Selectors.NewResidencySetWithDescriptor) == 0
                ? "the MTLDevice does not respond to newResidencySetWithDescriptor:error:"
            : ObjCRuntime.SendBool(queue, Selectors.RespondsToSelector, Selectors.AddResidencySet) == 0
                ? "the MTLCommandQueue does not respond to addResidencySet:"
            : null;
        if (reason is not null)
        {
            return null;
        }

        using var pool = AutoreleasePool.Push();
        nint descriptor = Foundation.New("MTLResidencySetDescriptor");
        if (descriptor == 0)
        {
            reason = "no MTLResidencySetDescriptor class";
            return null;
        }

        try
        {
            ObjCRuntime.SendVoid(descriptor, Selectors.SetLabel, Foundation.String("sharplight"));
            ObjCRuntime.SendVoidIndex(descriptor, Selectors.SetInitialCapacity, InitialCapacity);
            nint error = 0;
            nint set = ObjCRuntime.Send(device, Selectors.NewResidencySetWithDescriptor, descriptor, &error);
            if (set == 0)
            {
                reason = "newResidencySetWithDescriptor failed: " + Foundation.ErrorText(error, "unknown error");
                if (DiagnosticSwitches.Trace)
                {
                    Console.Error.WriteLine("[mtl] no residency set: " + reason);
                }

                return null;
            }

            ObjCRuntime.SendVoid(queue, Selectors.AddResidencySet, set);
            return new MetalResidencySet(set, queue);
        }
        finally
        {
            Foundation.Release(descriptor);
        }
    }

    /// <summary>Attaches the set to another queue of the device (a model's own, <see cref="MetalDevice.AcquireQueue"/>).</summary>
    internal void Attach(nint queue)
    {
        lock (_lock)
        {
            if (_disposed)
            {
                return;
            }

            ObjCRuntime.SendVoid(queue, Selectors.AddResidencySet, Handle);
            _queues.Add(queue);
        }
    }

    /// <summary>Detaches the set from a queue <see cref="Attach"/> attached it to, before the queue is released.</summary>
    internal void Detach(nint queue)
    {
        lock (_lock)
        {
            if (_disposed || !_queues.Remove(queue))
            {
                return;
            }

            ObjCRuntime.SendVoid(queue, Selectors.RemoveResidencySet, Handle);
        }
    }

    /// <summary>Adds a buffer of <paramref name="bytes"/> (committed by the next <see cref="CommitPending"/>).</summary>
    internal void Add(nint buffer, long bytes)
    {
        lock (_lock)
        {
            ObjCRuntime.SendVoid(Handle, Selectors.AddAllocation, buffer);
            _pending = true;
            _pendingCount++;
            _pendingBytes += bytes;
            _count++;
            _bytes += bytes;
        }
    }

    /// <summary>Removes a buffer of <paramref name="bytes"/> and commits, so the set no longer refers to it when the caller releases it.</summary>
    internal void Remove(nint buffer, long bytes)
    {
        lock (_lock)
        {
            if (_disposed)
            {
                return;
            }

            ObjCRuntime.SendVoid(Handle, Selectors.RemoveAllocation, buffer);
            ObjCRuntime.SendVoid(Handle, Selectors.Commit);
            _pending = false;
            _pendingCount = 0;
            _pendingBytes = 0;
            _count--;
            _bytes -= bytes;
        }
    }

    /// <summary>
    /// Commits the buffers added since the last commit and asks Metal to make them resident; called before every command buffer of an
    /// execution is encoded (a command buffer sees the set as committed when it is committed itself), and by a segment once its buffers
    /// exist. <c>SHARPLIGHT_LOAD_TIMING</c> reports large or slow commits (#1052): <c>requestResidency</c> wires the pages of wrapped
    /// model files, which costs seconds when they have to be read again.
    /// </summary>
    internal void CommitPending()
    {
        lock (_lock)
        {
            if (!_pending || _disposed)
            {
                return;
            }

            long start = Stopwatch.GetTimestamp();
            ObjCRuntime.SendVoid(Handle, Selectors.Commit);
            long committed = Stopwatch.GetTimestamp();
            ObjCRuntime.SendVoid(Handle, Selectors.RequestResidency);
            if (DiagnosticSwitches.LoadTiming)
            {
                double commitMs = Stopwatch.GetElapsedTime(start, committed).TotalMilliseconds;
                double residencyMs = Stopwatch.GetElapsedTime(committed).TotalMilliseconds;
                if (_pendingBytes >= MinReportedBytes || commitMs + residencyMs >= MinReportedMs)
                {
                    Console.Error.WriteLine($"[load] residency set: {_pendingCount} buffers, {_pendingBytes / 1e9:F2} GB committed in "
                        + $"{commitMs:F1} ms, requestResidency {residencyMs:F0} ms; set {_count} buffers, {_bytes / 1e9:F2} GB");
                }
            }

            _pending = false;
            _pendingCount = 0;
            _pendingBytes = 0;
        }
    }

    /// <summary>
    /// Keeps the committed set resident until the matching <see cref="EndKeepResident"/> (#2283): Metal ends the residency of a set no
    /// command buffer uses a few seconds after <c>requestResidency</c> (Mac mini M6, macOS 27: 2.5-4.5 s), which unwires its buffers
    /// in the middle of a weight upload; the system then compresses what the upload wrote. While a segment uploads, a timer asks for
    /// the residency again every <see cref="KeepResidentPeriodMs"/> ms (0.1 ms when the set is resident).
    /// </summary>
    internal void BeginKeepResident()
    {
        lock (_lock)
        {
            if (_disposed)
            {
                return;
            }

            _keepers++;
            _keepTimer ??= new Timer(_ => KeepResident(), null, KeepResidentPeriodMs, KeepResidentPeriodMs);
        }
    }

    /// <summary>
    /// Ends one <see cref="BeginKeepResident"/>; the set is kept resident for <paramref name="lingerMs"/> more (the time until the
    /// first execution, whose command buffers keep it resident themselves). After that an unused set is Metal's to unwire again.
    /// </summary>
    internal void EndKeepResident(int lingerMs)
    {
        lock (_lock)
        {
            _keepers = Math.Max(0, _keepers - 1);
            _keepUntil = Math.Max(_keepUntil, Environment.TickCount64 + lingerMs);
        }
    }

    /// <summary>Whether the timer of <see cref="BeginKeepResident"/> runs (an upload in progress, or the linger after one).</summary>
    internal bool KeepsResident
    {
        get
        {
            lock (_lock)
            {
                return _keepTimer is not null;
            }
        }
    }

    private void KeepResident()
    {
        // A commit in progress holds the lock for as long as its requestResidency wires: skip the tick.
        if (!_lock.TryEnter())
        {
            return;
        }

        try
        {
            if (_disposed)
            {
                return;
            }

            if (_keepers == 0 && Environment.TickCount64 >= _keepUntil)
            {
                _keepTimer?.Dispose();
                _keepTimer = null;
                return;
            }

            using var pool = AutoreleasePool.Push();
            ObjCRuntime.SendVoid(Handle, Selectors.RequestResidency);
        }
        finally
        {
            _lock.Exit();
        }
    }

    /// <summary>Detaches the set from its queues, ends its residency and releases it.</summary>
    public void Dispose()
    {
        lock (_lock)
        {
            if (_disposed)
            {
                return;
            }

            _disposed = true;
            _keepTimer?.Dispose();
            _keepTimer = null;
            foreach (nint queue in _queues)
            {
                ObjCRuntime.SendVoid(queue, Selectors.RemoveResidencySet, Handle);
            }

            _queues.Clear();
            ObjCRuntime.SendVoid(Handle, Selectors.EndResidency);
            Foundation.Release(Handle);
        }
    }
}
