using System.Collections.Concurrent;
using System.Net;
using System.Net.Sockets;
using System.Runtime.InteropServices;

namespace Sharplight.Distributed.Transport;

/// <summary>
/// The verbs device of <see cref="RdmaSegmentTransport"/>: an opened device context, its protection domain and the port's attributes and GID
/// table, shared by every connection of the process (opened once per device and port, never closed).
/// </summary>
internal sealed unsafe class VerbsRdmaProvider : IRdmaProvider
{
    private static readonly ConcurrentDictionary<(string?, int, int?), VerbsRdmaProvider> Opened = new();

    private readonly (int Index, byte[] Gid, bool RoceV2)[] _gids = [];

    private VerbsRdmaProvider(string reason)
    {
        UnavailableReason = reason;
    }

    private VerbsRdmaProvider(string name, nint context, nint pd, int port, int? gidIndex, byte mtu, ushort lid, bool ethernet, (int, byte[], bool)[] gids)
    {
        DeviceName = name;
        Context = context;
        ProtectionDomain = pd;
        Port = port;
        GidIndex = gidIndex;
        Mtu = mtu;
        Lid = lid;
        Ethernet = ethernet;
        _gids = gids;
    }

    public bool Available => Context != 0;

    public string? UnavailableReason { get; }

    /// <summary>The device name (<c>mlx5_0</c>).</summary>
    public string? DeviceName { get; }

    /// <summary>The <c>ibv_context</c>.</summary>
    public nint Context { get; }

    /// <summary>The <c>ibv_pd</c>.</summary>
    public nint ProtectionDomain { get; }

    /// <summary>The port number.</summary>
    public int Port { get; }

    /// <summary>The configured GID index, or null for automatic.</summary>
    public int? GidIndex { get; }

    /// <summary>The port's active MTU (verbs enum).</summary>
    public byte Mtu { get; }

    /// <summary>The port's LID.</summary>
    public ushort Lid { get; }

    /// <summary>Whether the port is Ethernet (RoCE: global routing always).</summary>
    public bool Ethernet { get; }

    /// <summary>Opens (once per process) a device with an active port, or describes why there is none.</summary>
    /// <param name="device">The device name, or null for the first with an active port.</param>
    /// <param name="port">The port number.</param>
    /// <param name="gidIndex">The GID index, or null for automatic.</param>
    public static VerbsRdmaProvider Open(string? device, int port, int? gidIndex)
        => Opened.GetOrAdd((device, port, gidIndex), key => Create(key.Item1, key.Item2, key.Item3));

    public IRdmaQueuePair CreateQueuePair(RdmaQueueShape shape, IPAddress? localAddress)
    {
        if (!Available)
        {
            throw new IOException($"No RDMA device: {UnavailableReason}");
        }

        var (index, gid) = PickGid(localAddress);
        bool global = Ethernet || GidIndex.HasValue;
        return new VerbsQueuePair(this, shape, index, global ? gid : new byte[16], global);
    }

    private (int Index, byte[] Gid) PickGid(IPAddress? localAddress)
    {
        if (GidIndex is { } configured)
        {
            var entry = _gids.FirstOrDefault(g => g.Index == configured);
            return (configured, entry.Gid ?? new byte[16]);
        }

        if (!Ethernet || _gids.Length == 0)
        {
            return (0, _gids.Length > 0 ? _gids[0].Gid : new byte[16]);
        }

        bool IsIpv4(byte[] gid) => gid.AsSpan(0, 10).IndexOfAnyExcept((byte)0) < 0 && gid[10] == 0xff && gid[11] == 0xff;
        var v4 = _gids.Where(g => g.RoceV2 && IsIpv4(g.Gid)).ToArray();
        if (localAddress is { AddressFamily: AddressFamily.InterNetwork })
        {
            var bytes = localAddress.GetAddressBytes();
            foreach (var entry in v4)
            {
                if (entry.Gid.AsSpan(12).SequenceEqual(bytes))
                {
                    return (entry.Index, entry.Gid);
                }
            }
        }

        var chosen = v4.Length > 0 ? v4[0] : _gids[0];
        return (chosen.Index, chosen.Gid);
    }

    private static VerbsRdmaProvider Create(string? wanted, int port, int? gidIndex)
    {
        nint list;
        int count;
        try
        {
            list = VerbsNative.GetDeviceList(out count);
        }
        catch (Exception e) when (e is DllNotFoundException or EntryPointNotFoundException)
        {
            return new VerbsRdmaProvider($"libibverbs.so.1 cannot be loaded (install rdma-core): {e.Message}");
        }

        if (list == 0 || count == 0)
        {
            if (list != 0)
            {
                VerbsNative.FreeDeviceList(list);
            }

            return new VerbsRdmaProvider("no RDMA device (no InfiniBand / RoCE adapter, or its driver is not loaded)");
        }

        var seen = new List<string>();
        try
        {
            for (int i = 0; i < count; i++)
            {
                nint device = ((nint*)list)[i];
                string name = Marshal.PtrToStringUTF8(VerbsNative.GetDeviceName(device)) ?? $"device{i}";
                if (wanted is not null && name != wanted)
                {
                    continue;
                }

                nint context = VerbsNative.OpenDevice(device);
                if (context == 0)
                {
                    seen.Add($"{name}: cannot be opened (errno {Marshal.GetLastPInvokeError()})");
                    continue;
                }

                byte* attributes = stackalloc byte[VerbsNative.PortAttrBufferSize];
                new Span<byte>(attributes, VerbsNative.PortAttrBufferSize).Clear();
                if (VerbsNative.QueryPort(context, (byte)port, attributes) != 0 || *(int*)attributes != VerbsNative.PortActive)
                {
                    seen.Add($"{name}: port {port} is not active");
                    VerbsNative.CloseDevice(context);
                    continue;
                }

                nint pd = VerbsNative.AllocPd(context);
                if (pd == 0)
                {
                    seen.Add($"{name}: no protection domain (errno {Marshal.GetLastPInvokeError()})");
                    VerbsNative.CloseDevice(context);
                    continue;
                }

                byte mtu = (byte)*(int*)(attributes + 8);
                ushort lid = *(ushort*)(attributes + 34);
                bool ethernet = attributes[46] == VerbsNative.LinkLayerEthernet;
                return new VerbsRdmaProvider(name, context, pd, port, gidIndex, mtu, lid, ethernet, ReadGids(context, name, port));
            }
        }
        finally
        {
            VerbsNative.FreeDeviceList(list);
        }

        return new VerbsRdmaProvider(seen.Count > 0 ? string.Join("; ", seen)
            : $"no RDMA device named {wanted}");
    }

    private static (int, byte[], bool)[] ReadGids(nint context, string device, int port)
    {
        var gids = new List<(int, byte[], bool)>();
        byte* gid = stackalloc byte[16];
        for (int index = 0; index < 256; index++)
        {
            if (VerbsNative.QueryGid(context, (byte)port, index, gid) != 0)
            {
                break;
            }

            var bytes = new Span<byte>(gid, 16).ToArray();
            if (bytes.AsSpan().IndexOfAnyExcept((byte)0) < 0)
            {
                continue;
            }

            string typePath = $"/sys/class/infiniband/{device}/ports/{port}/gid_attrs/types/{index}";
            bool roceV2 = false;
            try
            {
                roceV2 = File.Exists(typePath) && File.ReadAllText(typePath).Contains("v2", StringComparison.OrdinalIgnoreCase);
            }
            catch (IOException)
            {
                // Unreadable: not preferred.
            }

            gids.Add((index, bytes, roceV2));
        }

        return [.. gids];
    }
}
