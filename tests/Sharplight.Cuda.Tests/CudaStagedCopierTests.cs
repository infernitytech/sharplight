using System.IO.MemoryMappedFiles;
using Sharplight.Cuda.Interop;
using Sharplight.Runtime;

namespace Sharplight.Cuda.Tests;

/// <summary>
/// <see cref="CudaStagedCopier"/> (#1427): copies from a read-only file mapping (which drivers without read-only registration cannot
/// page-lock) reach the device intact across many slot refills, in pieces that straddle the slots, without waiting on the calling thread.
/// </summary>
public sealed unsafe class CudaStagedCopierTests
{
    [Fact]
    public void CopiesFromAReadOnlyMappingAcrossSlots()
    {
        var provider = new CudaProvider();
        Assert.SkipUnless(provider.CheckAvailability().IsAvailable, "No CUDA device.");
        // Two 1 MiB slots fit the cap, so the 7 MiB below take several refills of each slot.
        var options = new DeviceOptions { UseCompilationCache = false };
        options.MemoryLimits.PinnedHostMemory = (5L << 20) / 2;
        using var dev = (CudaDevice)provider.OpenDevice(provider.GetDevices()[0], options);

        const int Bytes = 7 << 20;
        var data = new byte[Bytes];
        new Random(1427).NextBytes(data);
        string path = Path.Combine(Path.GetTempPath(), $"staged-copier-{Environment.ProcessId}.bin");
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
                    var copier = dev.StagedCopier();
                    Assert.NotNull(copier);
                    Assert.Equal(1L << 20, copier.SlotBytes);
                    // Pieces of odd sizes and places, in a different order than in the source, the last one larger than a slot.
                    (long From, long To, long Bytes)[] pieces = [(3, 0, 1000), (5_000_000, 1000, 123_457), (1_500_000, 124_457, 3_000_001), (0, 3_124_458, 3), (3_124_458, 3_124_461, Bytes - 3_124_461)];
                    var expected = new byte[Bytes];
                    lock (dev.StreamLock)
                    {
                        foreach (var (from, to, bytes) in pieces)
                        {
                            copier.Add(target.Pointer + (ulong)to, (nint)(source + from), bytes);
                            data.AsSpan((int)from, (int)bytes).CopyTo(expected.AsSpan((int)to));
                        }

                        copier.Flush();
                    }

                    var result = new byte[Bytes];
                    fixed (byte* r = result)
                    {
                        CudaApi.Check(CudaApi.cuMemcpyDtoHAsync(r, target.Pointer, Bytes, dev.Stream), "cuMemcpyDtoHAsync");
                        CudaApi.Check(CudaApi.cuStreamSynchronize(dev.Stream), "cuStreamSynchronize");
                    }

                    Assert.True(expected.AsSpan().SequenceEqual(result), "the device holds other bytes than the pieces copied");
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
