using System.IO.MemoryMappedFiles;
using Sharplight.Cuda.Interop;
using Sharplight.Runtime;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// <see cref="CudaHostGather"/> (#1432): on a device that reads pageable memory (HMM), copies the GPU reads straight out of a read-only file
/// mapping reach the device intact: aligned and unaligned pieces, pieces longer than one stride of the kernel's blocks, more pieces than
/// one launch takes, from pages mapped for the device beforehand and from pages it faults on.
/// </summary>
public sealed unsafe class CudaHostGatherTests
{
    [Fact]
    public void CopiesFromAReadOnlyMapping()
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        using var dev = (CudaDevice)provider.OpenDevice(provider.GetDevices()[0], new DeviceOptions { UseCompilationCache = false });
        Assert.SkipUnless(dev.PageableMemoryAccess, "The device does not read pageable memory (PAGEABLE_MEMORY_ACCESS = 0).");

        const int Bytes = 9 << 20;
        var data = new byte[Bytes];
        new Random(1432).NextBytes(data);
        string path = Path.Combine(Path.GetTempPath(), $"host-gather-{Environment.ProcessId}.bin");
        File.WriteAllBytes(path, data);
        try
        {
            using var file = MemoryMappedFile.CreateFromFile(path, FileMode.Open, null, 0, MemoryMappedFileAccess.Read);
            using var view = file.CreateViewAccessor(0, Bytes, MemoryMappedFileAccess.Read);
            byte* source = null;
            view.SafeMemoryMappedViewHandle.AcquirePointer(ref source);
            try
            {
                var target = dev.Allocate(Bytes);
                try
                {
                    var gather = dev.HostGather();
                    Assert.NotNull(gather);
                    // The first 6 MiB are mapped for the device; the rest is read through page faults.
                    lock (dev.StreamLock)
                    {
                        Assert.True(dev.MapForDevice((nint)source, 6 << 20));
                        dev.Synchronize();
                    }

                    // Large aligned and unaligned pieces in another order than in the source (one 5 MiB piece spans several strides,
                    // one crosses into the unmapped part), then 300 small pieces: three launches of at most 128 copies.
                    var pieces = new List<(long From, long To, long Bytes)>
                    {
                        (3, 0, 1000), (5_000_000, 1008, 123_457), (16, 124_480, 5_242_880), (8_000_000, 5_367_360, 1_000_000), (6_400_003, 6_367_360, 17),
                    };
                    long to = 6_400_000;
                    var random = new Random(14320);
                    for (int i = 0; i < 300; i++)
                    {
                        long bytes = random.Next(1, 8000);
                        pieces.Add((random.Next(0, Bytes - 8000), to, bytes));
                        to += bytes;
                    }

                    var expected = new byte[Bytes];
                    lock (dev.StreamLock)
                    {
                        foreach (var (from, at, bytes) in pieces)
                        {
                            gather.Add(target.Pointer + (ulong)at, (nint)(source + from), bytes);
                            data.AsSpan((int)from, (int)bytes).CopyTo(expected.AsSpan((int)at));
                        }

                        gather.Flush();
                    }

                    var result = new byte[to];
                    fixed (byte* r = result)
                    {
                        CudaApi.Check(CudaApi.cuMemcpyDtoHAsync(r, target.Pointer, (nuint)to, dev.Stream), "cuMemcpyDtoHAsync");
                        CudaApi.Check(CudaApi.cuStreamSynchronize(dev.Stream), "cuStreamSynchronize");
                    }

                    // The gaps between the pieces are never written; compare the pieces only.
                    foreach (var (_, at, bytes) in pieces)
                    {
                        Assert.True(expected.AsSpan((int)at, (int)bytes).SequenceEqual(result.AsSpan((int)at, (int)bytes)), $"the piece at {at} ({bytes} B) differs");
                    }
                }
                finally
                {
                    dev.Free(target);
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
