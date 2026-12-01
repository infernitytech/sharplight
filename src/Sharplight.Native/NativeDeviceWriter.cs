using System.Runtime.InteropServices;
using Sharplight.Hosting;
using Sharplight.Runtime;

namespace Sharplight.Native;

/// <summary>Writes devices into one native allocation: the header, the device structs, their feature arrays, then the strings.</summary>
internal static unsafe class NativeDeviceWriter
{
    /// <summary>A <c>sharplight_device_list</c>.</summary>
    public static NativeDeviceList* WriteList(IReadOnlyList<(HostDevice Device, DeviceStatus? Status)> devices)
    {
        var block = Allocate(devices, sizeof(NativeDeviceList), out var first);
        var list = (NativeDeviceList*)block;
        *list = new NativeDeviceList
        {
            StructSize = (uint)sizeof(NativeDeviceList),
            DeviceSize = (uint)sizeof(NativeDevice),
            Count = (nuint)devices.Count,
            Devices = first,
        };
        return list;
    }

    /// <summary>A single <c>sharplight_device</c>.</summary>
    public static NativeDevice* Write(HostDevice device, DeviceStatus? status) => (NativeDevice*)Allocate([(device, status)], 0, out _);

    private static byte* Allocate(IReadOnlyList<(HostDevice Device, DeviceStatus? Status)> devices, int headerSize, out NativeDevice* first)
    {
        var features = devices.Select(entry => entry.Device.Info.Features.Order(StringComparer.Ordinal).ToArray()).ToArray();
        int size = headerSize;
        for (int i = 0; i < devices.Count; i++)
        {
            size += sizeof(NativeDevice) + features[i].Length * sizeof(byte*) + features[i].Sum(Utf8.SizeOf) + Strings(devices[i].Device).Sum(text => text is null ? 0 : Utf8.SizeOf(text));
        }

        var block = (byte*)NativeMemory.Alloc((nuint)size);
        first = (NativeDevice*)(block + headerSize);
        var arrays = (byte**)(first + devices.Count);
        byte* text = (byte*)(arrays + features.Sum(f => f.Length));
        for (int i = 0; i < devices.Count; i++)
        {
            var (device, status) = devices[i];
            var strings = Strings(device);
            first[i] = new NativeDevice
            {
                StructSize = (uint)sizeof(NativeDevice),
                Kind = KindOf(device.Info.Kind),
                Id = Put(strings[0], ref text),
                Provider = Put(strings[1], ref text),
                Name = Put(strings[2], ref text),
                Vendor = Put(strings[3], ref text),
                Driver = Put(strings[4], ref text),
                Uuid = Put(strings[5], ref text),
                TotalMemory = (ulong)(status?.TotalBytes ?? device.TotalBytes),
                FreeMemory = (ulong)Math.Max(0, status?.FreeBytes ?? device.TotalBytes),
                FreeMemoryIsExact = status is { IsExact: true } ? 1 : 0,
                FeatureCount = (uint)features[i].Length,
                Features = arrays,
            };
            foreach (var feature in features[i])
            {
                *arrays++ = Put(feature, ref text);
            }
        }

        return block;
    }

    private static string?[] Strings(HostDevice device)
        => [device.Id, device.Info.Provider, device.Name, device.Info.Vendor, device.Info.Driver, device.Info.Uuid];

    private static byte* Put(string? text, ref byte* next)
    {
        if (text is null)
        {
            return null;
        }

        var start = next;
        next += Utf8.Write(text, start);
        return start;
    }

    private static int KindOf(DeviceKind kind) => kind switch
    {
        DeviceKind.Cpu => 1,
        DeviceKind.IntegratedGpu => 2,
        DeviceKind.DiscreteGpu => 3,
        DeviceKind.VirtualGpu => 4,
        _ => 0,
    };
}
