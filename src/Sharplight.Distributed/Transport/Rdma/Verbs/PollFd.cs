using System.Runtime.InteropServices;

namespace Sharplight.Distributed.Transport;

/// <summary><c>struct pollfd</c>.</summary>
[StructLayout(LayoutKind.Sequential)]
internal struct PollFd
{
    /// <summary><c>POLLIN</c>.</summary>
    public const short In = 1;

    /// <summary>The descriptor.</summary>
    public int Fd;

    /// <summary>Requested events.</summary>
    public short Events;

    /// <summary>Returned events.</summary>
    public short ReturnedEvents;
}
