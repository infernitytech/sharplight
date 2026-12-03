using System.Runtime.InteropServices;

namespace Sharplight.Runtime.Experts;

/// <summary>
/// A sleep on macOS that the kernel does not coalesce: a one-shot kqueue timer with <c>NOTE_CRITICAL</c> (issue #1142). Plain sleeps
/// (<c>nanosleep</c>, <c>Thread.Sleep</c>) of a process at utility or background QoS — an agent runner, a launchd job — get a timer leeway of
/// up to ~150 ms: a 20 ms sleep took 45-165 ms on the Mac mini, a critical timer 20.0 ms.
/// </summary>
internal static unsafe partial class MacTimerNative
{
    private const string Libc = "libc";
    private const short FilterTimer = -7;       // EVFILT_TIMER
    private const ushort Add = 0x1;             // EV_ADD
    private const ushort OneShot = 0x10;        // EV_ONESHOT
    private const uint Nanoseconds = 0x4;       // NOTE_NSECONDS
    private const uint Critical = 0x20;         // NOTE_CRITICAL

    /// <summary>A new kqueue, or -1.</summary>
    [LibraryImport(Libc, EntryPoint = "kqueue")]
    public static partial int KQueue();

    [LibraryImport(Libc, EntryPoint = "close")]
    public static partial int Close(int fd);

    [LibraryImport(Libc, EntryPoint = "kevent64")]
    private static partial int KEvent64(int kq, KEvent64S* changes, int changeCount, KEvent64S* events, int eventCount, uint flags, nint timeout);

    /// <summary>Sleeps <paramref name="nanoseconds"/> on the kqueue <paramref name="kq"/>; false when the timer could not be armed.</summary>
    public static bool Sleep(int kq, long nanoseconds)
    {
        var change = new KEvent64S { Ident = 1, Filter = FilterTimer, Flags = Add | OneShot, FilterFlags = Nanoseconds | Critical, Data = Math.Max(1, nanoseconds) };
        KEvent64S fired;
        return KEvent64(kq, &change, 1, &fired, 1, 0, 0) >= 0;
    }

    /// <summary><c>struct kevent64_s</c>.</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct KEvent64S
    {
        public ulong Ident;
        public short Filter;
        public ushort Flags;
        public uint FilterFlags;
        public long Data;
        public ulong UserData;
        public ulong Ext0;
        public ulong Ext1;
    }
}
