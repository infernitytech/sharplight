using System.Buffers.Binary;
using System.Text;

namespace Sharplight.Hip.Tests;

/// <summary>Test helpers: whether hiprtc is installed (ROCm, the HIP SDK, or <c>SHARPLIGHT_HIP_RUNTIME_DIR</c>), and the code object checks.</summary>
internal static class HipTestEnvironment
{
    /// <summary>ELF machine number of AMD GPU code objects (<c>EM_AMDGPU</c>).</summary>
    public const int AmdGpuMachine = 224;

    /// <summary>Skips the test when hiprtc cannot be loaded.</summary>
    public static void RequireHiprtc()
        => Assert.SkipWhen(HiprtcTranslator.HiprtcVersion is null, "hiprtc not installed (ROCm / HIP SDK; or point SHARPLIGHT_HIP_RUNTIME_DIR at a directory with libhiprtc).");

    /// <summary>The code object of a translated kernel: the bytes after its <c>// sharplight-</c> header lines.</summary>
    public static ReadOnlySpan<byte> CodeObject(ReadOnlySpan<byte> code)
    {
        while (code.StartsWith("// sharplight-"u8))
        {
            code = code[(code.IndexOf((byte)'\n') + 1)..];
        }

        return code;
    }

    /// <summary>
    /// Whether two code objects hold the same machine code: equal <c>.text</c> and <c>.rodata</c> (kernel descriptors) sections. The
    /// objects differ elsewhere when their sources differ (symbol hashes).
    /// </summary>
    public static bool SameMachineCode(byte[] a, byte[] b)
    {
        var x = Sections(a);
        var y = Sections(b);
        return x.ContainsKey(".text") && x[".text"].SequenceEqual(y.GetValueOrDefault(".text") ?? [])
            && (x.GetValueOrDefault(".rodata") ?? []).SequenceEqual(y.GetValueOrDefault(".rodata") ?? []);
    }

    /// <summary>The sections of a 64-bit little-endian ELF file by name (without SHT_NOBITS sections).</summary>
    public static Dictionary<string, byte[]> Sections(byte[] elf)
    {
        long sectionHeaders = BinaryPrimitives.ReadInt64LittleEndian(elf.AsSpan(0x28));
        int entrySize = BinaryPrimitives.ReadUInt16LittleEndian(elf.AsSpan(0x3A));
        int count = BinaryPrimitives.ReadUInt16LittleEndian(elf.AsSpan(0x3C));
        int namesIndex = BinaryPrimitives.ReadUInt16LittleEndian(elf.AsSpan(0x3E));
        (int Name, int Type, long Offset, long Size) Header(int i)
        {
            var h = elf.AsSpan((int)(sectionHeaders + (i * entrySize)));
            return (BinaryPrimitives.ReadInt32LittleEndian(h), BinaryPrimitives.ReadInt32LittleEndian(h[4..]),
                BinaryPrimitives.ReadInt64LittleEndian(h[0x18..]), BinaryPrimitives.ReadInt64LittleEndian(h[0x20..]));
        }

        long names = Header(namesIndex).Offset;
        var sections = new Dictionary<string, byte[]>(StringComparer.Ordinal);
        for (int i = 0; i < count; i++)
        {
            var (name, type, offset, size) = Header(i);
            if (type == 8)
            {
                continue;
            }

            var tail = elf.AsSpan((int)(names + name));
            sections[Encoding.ASCII.GetString(tail[..tail.IndexOf((byte)0)])] = elf.AsSpan((int)offset, (int)size).ToArray();
        }

        return sections;
    }

    /// <summary>Asserts that <paramref name="code"/> is an AMD GPU ELF code object.</summary>
    public static void AssertAmdGpuElf(ReadOnlySpan<byte> code)
    {
        Assert.True(code.Length > 64, $"code object of {code.Length} bytes");
        Assert.Equal("\u007fELF"u8.ToArray(), code[..4].ToArray());
        Assert.Equal(AmdGpuMachine, code[18] | (code[19] << 8));
    }
}
