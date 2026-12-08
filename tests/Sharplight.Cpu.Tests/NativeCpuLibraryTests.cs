namespace Sharplight.Cpu.Tests;

/// <summary>
/// How <see cref="NativeCpuLibrary"/> finds <c>libsharplight_cpu</c> beside the image holding the engine (#2390: inside a C host the C API
/// library's own folder, read from <c>/proc/self/maps</c>), and the CPU device's <c>native_cpu_library</c> capability that reports it.
/// </summary>
public class NativeCpuLibraryTests
{
    private static readonly string[] Maps =
    [
        "55d0c0000000-55d0c0001000 r--p 00000000 00:21 123 /tmp/host dir/host",
        "7f0000000000-7f0000100000 rw-p 00000000 00:00 0 ",
        "7f1000000000-7f1000800000 r-xp 00100000 00:21 456 /opt/my lib/libSharplight.Native.so",
        "7f2000000000-7f2000001000 r-xp 00000000 00:21 789 /opt/old/libSharplight.Native.so (deleted)",
        "7f3000000000-7f3000010000 r-xs 00000000 00:01 42 /memfd:doublemapper (deleted)",
        "7ffc00000000-7ffc00021000 rw-p 00000000 00:00 0                          [stack]",
    ];

    /// <summary>The folder of the file mapping that holds the address, with spaces in the path and replaced files.</summary>
    [Theory]
    [InlineData(0x7f1000000000UL, "/opt/my lib")]
    [InlineData(0x7f10007fffffUL, "/opt/my lib")]
    [InlineData(0x55d0c0000800UL, "/tmp/host dir")]
    [InlineData(0x7f2000000010UL, "/opt/old")]
    public void The_image_folder_is_that_of_the_mapping_holding_the_address(ulong address, string folder)
    {
        Assert.Equal(folder, NativeCpuLibrary.ImageFolderOf(address, Maps));
    }

    /// <summary>Anonymous mappings (JIT code, the stack) and unmapped addresses have no image folder.</summary>
    [Theory]
    [InlineData(0x7f0000000010UL)]
    [InlineData(0x7f1000800000UL)]
    [InlineData(0x7f3000000010UL)]
    [InlineData(0x7ffc00000010UL)]
    [InlineData(0x10UL)]
    public void Anonymous_or_unmapped_addresses_have_no_image_folder(ulong address)
    {
        Assert.Null(NativeCpuLibrary.ImageFolderOf(address, Maps));
    }

    /// <summary>Under the JIT the anchor is JIT-generated code, which no file mapping holds.</summary>
    [Fact]
    public void Under_the_jit_there_is_no_own_image_folder()
    {
        Assert.Null(NativeCpuLibrary.OwnImageFolder());
    }

    /// <summary>The CPU device says whether the library loaded, or why not, where one is built (osx-arm64, linux-x64).</summary>
    [Fact]
    public void The_cpu_device_reports_the_native_library()
    {
        var capabilities = new CpuProvider().GetDevices()[0].Capabilities;
        if (NativeCpuLibrary.FileName is null)
        {
            Assert.False(capabilities.ContainsKey("native_cpu_library"));
            return;
        }

        string expected = NativeCpuLibrary.TryOpen(out _) ?? "loaded";
        Assert.Equal(expected, capabilities["native_cpu_library"]);
    }
}
