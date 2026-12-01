using System.IO.MemoryMappedFiles;
using Sharplight.Runtime;

namespace Sharplight.Vulkan.Tests;

/// <summary>Imports of host memory (<see cref="HostMemoryImports"/>).</summary>
public sealed unsafe class HostMemoryImportTests
{
    private const long MappedBytes = 256L << 20;

    /// <summary>
    /// Allocations work right after an import of a file mapping, also where the driver refuses it: NVIDIA's driver failed the next large
    /// allocation with the device's memory free (#488).
    /// </summary>
    [Fact]
    public void AllocationsWorkAfterAnImportOfAFileMapping()
    {
        Gpu.Require();
        // A device of its own: after a refusal a device tries no further imports.
        using var opened = Gpu.Open(new DeviceOptions());
        Assert.SkipUnless(opened is VulkanDevice { HostImports: not null }, "The device does not import host memory.");
        var device = (VulkanDevice)opened;
        string path = Path.Combine(AppContext.BaseDirectory, $"import-{Guid.NewGuid():N}.bin");
        try
        {
            File.WriteAllBytes(path, new byte[1]);
            using var mapping = MemoryMappedFile.CreateFromFile(path, FileMode.Open, null, MappedBytes);
            using var view = mapping.CreateViewAccessor(0, MappedBytes, MemoryMappedFileAccess.Read);
            byte* start = null;
            view.SafeMemoryMappedViewHandle.AcquirePointer(ref start);
            try
            {
                bool imported = device.HostImports!.TryImport(start, MappedBytes);
                device.Memory.Free(device.Memory.Allocate((ulong)MappedBytes + (1 << 20), MemoryUsage.Device, "test"));
                if (imported)
                {
                    device.HostImports.Release(start);
                }
            }
            finally
            {
                view.SafeMemoryMappedViewHandle.ReleasePointer();
            }
        }
        finally
        {
            File.Delete(path);
        }
    }
}
