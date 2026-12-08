using System.Text;
using Sharplight.Cuda.Interop;

namespace Sharplight.Cuda;

/// <summary>
/// The queued profile of a segment (#1721). The stream first waits on a host-mapped word (<see cref="CudaApi.cuStreamWaitValue32"/>), the
/// launches of a chunk are queued behind it, each followed by a one-thread stamp kernel that writes the device's <c>%globaltimer</c>, and
/// writing the word releases them all at once: the device runs them back to back, without the host's launch gap. Stamps instead of events
/// between the launches because an event record stops the device's front end from preparing the next launch while one runs (~1-3 µs per
/// launch on the RTX 4090, the same as timing every launch alone); a stamp is a launch like the others. A launch's time is the interval
/// between the stamps around it minus the stamp's own time (<see cref="CalibrationStamps"/> stamps back to back at each chunk's start), so
/// it is the launch's time back to back, transition from the previous launch included, as in Vulkan's profile. A chunk holds at most
/// <see cref="MaxLaunches"/> launches, so the driver's queue never fills while the stream is held (a launch call would then block on
/// work that cannot start); should it fill anyway, a timer releases the stream after <see cref="HoldLimit"/> (that chunk's times then
/// include the host's gaps).
/// </summary>
internal sealed unsafe class CudaQueuedProfile : IDisposable
{
    /// <summary>Launches per gated chunk (each takes a launch and a stamp launch in the stream's queue).</summary>
    public const int MaxLaunches = 120;

    /// <summary>Stamps back to back at the start of each chunk: their mean interval is the stamp's own time (the timer counts in ~1 µs steps).</summary>
    private const int CalibrationStamps = 17;

    private const int Stamps = CalibrationStamps + MaxLaunches;

    /// <summary>The stamp kernel: <c>stamps[index] = %globaltimer</c> (ns), one thread.</summary>
    private const string StampPtx = """
        .version 6.0
        .target sm_50
        .address_size 64
        .visible .entry sharplight_profile_stamp(.param .u64 stamps, .param .u32 index)
        {
            .reg .b32 %r<2>;
            .reg .b64 %rd<5>;
            mov.u64 %rd1, %globaltimer;
            ld.param.u64 %rd2, [stamps];
            ld.param.u32 %r1, [index];
            cvta.to.global.u64 %rd3, %rd2;
            mul.wide.u32 %rd4, %r1, 8;
            add.s64 %rd3, %rd3, %rd4;
            st.global.u64 [%rd3], %rd1;
            ret;
        }
        """;

    private readonly CudaDevice _dev;
    private readonly uint* _gate;
    private readonly ulong _gateDevice;
    private readonly nint _module;
    private readonly nint _stamp;
    private readonly CudaBuffer _stamps;
    private readonly ulong* _stampsHost;
    /// <summary>The longest a chunk holds the stream before <see cref="_watchdog"/> releases it.</summary>
    private static readonly TimeSpan HoldLimit = TimeSpan.FromSeconds(2);

    /// <summary>Releases a held stream after <see cref="HoldLimit"/> (a launch call blocked on the full queue would otherwise never return).</summary>
    private readonly Timer _watchdog;
    /// <summary>Orders <see cref="Release"/> and the watchdog's write (a late watchdog must not release the next chunk's hold).</summary>
    private readonly Lock _gateLock = new();
    private uint _released;
    private bool _held;
    private int _stampCount;

    private CudaQueuedProfile(CudaDevice dev, uint* gate, ulong gateDevice, nint module, nint stamp, CudaBuffer stamps, ulong* stampsHost)
    {
        _dev = dev;
        _gate = gate;
        _gateDevice = gateDevice;
        _module = module;
        _stamp = stamp;
        _stamps = stamps;
        _stampsHost = stampsHost;
        _watchdog = new Timer(_ => ReleaseGate(), null, Timeout.InfiniteTimeSpan, Timeout.InfiniteTimeSpan);
    }

    /// <summary>
    /// The profile's gate and stamps on <paramref name="dev"/>, or null where the device cannot hold a stream on host memory (no page-locked
    /// mapped word, or a driver without stream memory operations) or load the stamp kernel; the segment then times each launch alone.
    /// </summary>
    public static CudaQueuedProfile? TryCreate(CudaDevice dev, nint stream)
    {
        long hostBytes = sizeof(uint) + 4 + Stamps * sizeof(ulong);
        byte* host = dev.TryAllocatePinned(hostBytes);
        if (host == null)
        {
            return null;
        }

        uint* gate = (uint*)host;
        *gate = 0;
        ulong device;
        nint module = 0;
        nint stamp = 0;
        bool usable = CudaApi.cuMemHostGetDevicePointer(&device, gate, 0) == 0;
        if (usable)
        {
            // A wait for the value already there checks that the driver takes stream memory operations on this word.
            try
            {
                usable = CudaApi.cuStreamWaitValue32(stream, device, 0, CudaApi.StreamWaitValueGeq) == 0;
            }
            catch (EntryPointNotFoundException)
            {
                usable = false;
            }
        }

        if (usable)
        {
            byte[] ptx = Encoding.ASCII.GetBytes(StampPtx + "\0");
            fixed (byte* image = ptx)
            {
                usable = CudaApi.cuModuleLoadData(&module, image) == 0;
            }

            fixed (byte* name = "sharplight_profile_stamp\0"u8)
            {
                usable = usable && CudaApi.cuModuleGetFunction(&stamp, module, name) == 0;
            }
        }

        if (!usable)
        {
            if (module != 0)
            {
                CudaApi.cuModuleUnload(module);
            }

            dev.FreeHost(host, hostBytes, pinned: true);
            return null;
        }

        CudaBuffer stamps;
        try
        {
            stamps = dev.Allocate(Stamps * sizeof(ulong), "profile stamps");
        }
        catch
        {
            CudaApi.cuModuleUnload(module);
            dev.FreeHost(host, hostBytes, pinned: true);
            throw;
        }

        return new CudaQueuedProfile(dev, gate, device, module, stamp, stamps, (ulong*)(host + 8));
    }

    /// <summary>Holds <paramref name="stream"/> and queues the calibration stamps before the chunk's first launch.</summary>
    /// <param name="stream">The segment's stream.</param>
    public void Hold(nint stream)
    {
        CudaApi.Check(CudaApi.cuStreamWaitValue32(stream, _gateDevice, _released + 1, CudaApi.StreamWaitValueGeq), "cuStreamWaitValue32");
        lock (_gateLock)
        {
            _held = true;
        }

        _watchdog.Change(HoldLimit, Timeout.InfiniteTimeSpan);
        _stampCount = 0;
        for (int i = 0; i < CalibrationStamps; i++)
        {
            Stamp(stream);
        }
    }

    /// <summary>Queues the stamp after the chunk's latest launch.</summary>
    public void Stamp(nint stream)
    {
        ulong pointer = _stamps.Pointer;
        uint index = (uint)_stampCount++;
        void** parameters = stackalloc void*[] { &pointer, &index };
        int result = CudaApi.cuLaunchKernel(_stamp, 1, 1, 1, 1, 1, 1, 0, stream, parameters, null);
        if (result != 0)
        {
            throw CudaApi.Failure(result, $"CUDA launch of the profile stamp failed: {CudaApi.ErrorText(result)}", _dev);
        }
    }

    /// <summary>Releases the held stream (also after a failed launch, so the stream is never left waiting).</summary>
    public void Release()
    {
        lock (_gateLock)
        {
            if (!_held)
            {
                return;
            }

            _held = false;
            _watchdog.Change(Timeout.InfiniteTimeSpan, Timeout.InfiniteTimeSpan);
            Volatile.Write(ref *_gate, ++_released);
        }
    }

    /// <summary>The watchdog's release: the value the held stream waits for, written while still held (<see cref="Release"/> writes it again).</summary>
    private void ReleaseGate()
    {
        lock (_gateLock)
        {
            if (_held)
            {
                Volatile.Write(ref *_gate, _released + 1);
            }
        }
    }

    /// <summary>Queues the copy of the chunk's stamps to the host (read them with <see cref="Elapsed"/> after the stream completed it).</summary>
    public void Download(nint stream)
        => CudaApi.Check(CudaApi.cuMemcpyDtoHAsync(_stampsHost, _stamps.Pointer, (nuint)(_stampCount * sizeof(ulong)), stream), "cuMemcpyDtoHAsync");

    /// <summary>The GPU times in ms of the chunk's launches, from the downloaded stamps.</summary>
    /// <param name="times">One entry per launch of the chunk.</param>
    public void Elapsed(Span<double> times)
    {
        double stamp = (double)(_stampsHost[CalibrationStamps - 1] - _stampsHost[0]) / (CalibrationStamps - 1);
        for (int i = 0; i < times.Length; i++)
        {
            double ns = _stampsHost[CalibrationStamps + i] - _stampsHost[CalibrationStamps + i - 1] - stamp;
            times[i] = Math.Max(0, ns) / 1e6;
        }
    }

    /// <inheritdoc />
    public void Dispose()
    {
        Release();
        _watchdog.Dispose();
        if (!_dev.IsDisposed)
        {
            CudaApi.cuModuleUnload(_module);
        }

        _dev.Free(_stamps);
        _dev.FreeHost((byte*)_gate, sizeof(uint) + 4 + Stamps * sizeof(ulong), pinned: true);
    }
}
