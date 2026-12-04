using System.IO.MemoryMappedFiles;
using System.Runtime.InteropServices;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Shaders.Lowering;
using Sharplight.Tensors;
using Sharplight.Tests;
using Sharplight.Vulkan.Tests;

namespace Sharplight.Metal.Tests;

/// <summary>
/// Metal reads the weights stored as its kernels read them in place from the mapped model file, and wraps only those parts of the file
/// (#940): a wrapped range is wired while resident, so wrapping the whole file kept every repacked weight twice (its file pages and its
/// copy).
/// </summary>
public sealed unsafe class MappedWeightTests
{
    /// <summary>A weight at an address inside a mapping (only the addresses matter to the planning).</summary>
    private sealed class AddressSource(nint pointer, long bytes, nint mappingBase, long mappingLength) : IWeightSource
    {
        public long ByteLength => bytes;
        public void Read(long offset, Span<byte> destination) => throw new NotSupportedException();
        public nint TryGetPointer() => pointer;

        public bool TryGetMapping(out nint start, out long length)
        {
            start = mappingBase;
            length = mappingLength;
            return true;
        }
    }

    /// <summary>A weight in a memory-mapped temporary file.</summary>
    private sealed class MappedSource(byte* mapping, long mappingLength, long offset, long bytes) : IWeightSource
    {
        public long ByteLength => bytes;
        public void Read(long start, Span<byte> destination) => new ReadOnlySpan<byte>(mapping + offset + start, destination.Length).CopyTo(destination);
        public nint TryGetPointer() => (nint)(mapping + offset);

        public bool TryGetMapping(out nint start, out long length)
        {
            start = (nint)mapping;
            length = mappingLength;
            return true;
        }
    }

    private static int s_ids;

    private static BufferDecl Weight(string name, long offset, long bytes, WeightRepack repack = WeightRepack.None, nint mappingBase = 1 << 30, long mappingLength = 1 << 30) => new()
    {
        Id = Interlocked.Increment(ref s_ids),
        Kind = BufferKind.Weight,
        Name = name,
        Bytes = bytes,
        Repack = repack,
        Weight = new WeightInfo
        {
            Name = name,
            Type = DataType.U8,
            Shape = new Shape(bytes),
            Source = new AddressSource(mappingBase + (nint)offset, bytes, mappingBase, mappingLength),
        },
    };

    [Fact]
    public void RunsJoinNearbyInPlaceWeightsAndLeaveRepackedOnesOut()
    {
        const long MiB = 1 << 20;
        var norm0 = Weight("norm0", 0, 4096);
        var dense0 = Weight("dense0", 4096 + 64, 4 * MiB);
        var quant = Weight("quant", 4096 + 64 + (4 * MiB), 2 * MiB, WeightRepack.Q8_0Split);
        var norm1 = Weight("norm1", 4096 + 64 + (6 * MiB), 4096);
        var dense1 = Weight("dense1", 8192 + 64 + (6 * MiB), 4 * MiB);
        // A lone small in-place weight between repacked ones is copied rather than wrapped.
        var quant2 = Weight("quant2", 8192 + 64 + (10 * MiB), 2 * MiB, WeightRepack.Q8_0Split);
        var lonely = Weight("lonely", 8192 + 64 + (12 * MiB), 4096);
        var quant3 = Weight("quant3", 12288 + 64 + (12 * MiB), 2 * MiB, WeightRepack.Q8_0Split);
        // Another file: its own run.
        var other = Weight("other", 0, 2 * MiB, mappingBase: unchecked((nint)(1L << 32)));
        var constant = new BufferDecl { Id = Interlocked.Increment(ref s_ids), Kind = BufferKind.Weight, Name = "const", Bytes = 64, InitialData = new byte[64] };

        var runs = MappedWeightRuns.Plan([dense1, norm0, quant, dense0, norm1, quant2, lonely, quant3, other, constant]);

        Assert.Equal([norm0, dense0, norm1, dense1, other], runs.Keys.OrderBy(b => b.Id));
        nint file = 1 << 30;
        Assert.Equal((file, 4096 + 64 + (4 * MiB)), runs[norm0]);
        Assert.Equal(runs[norm0], runs[dense0]);
        Assert.Equal((file + (nint)(4096 + 64 + (6 * MiB)), 4096 + (4 * MiB)), runs[norm1]);
        Assert.Equal(runs[norm1], runs[dense1]);
        Assert.Equal((unchecked((nint)(1L << 32)), 2 * MiB), runs[other]);
    }

    /// <summary>A wrapped run is one buffer: runs end before the device's largest buffer (#766), and a weight too large for one alone is copied.</summary>
    [Fact]
    public void RunsStayWithinTheLargestBuffer()
    {
        const long MiB = 1 << 20;
        long page = Environment.SystemPageSize;
        var a = Weight("a", 0, 3 * MiB);
        var b = Weight("b", 3 * MiB, 3 * MiB);
        var c = Weight("c", 6 * MiB, 3 * MiB);
        var d = Weight("d", 9 * MiB, 8 * MiB);   // above 8 MiB less two pages: copied

        var runs = MappedWeightRuns.Plan([a, b, c, d], 8 * MiB);

        Assert.Equal([a, b, c], runs.Keys.OrderBy(x => x.Id));
        nint file = 1 << 30;
        Assert.Equal((file, 6 * MiB), runs[a]);
        Assert.Equal(runs[a], runs[b]);
        Assert.Equal((file + (nint)(6 * MiB), 3 * MiB), runs[c]);
        Assert.All(runs.Values, r => Assert.True(r.Bytes + (2 * page) <= 8 * MiB));
        Assert.Single(MappedWeightRuns.Plan([a, b, c, d]).Values.Distinct());
    }

    /// <summary>
    /// Weights whose first byte is not 16-byte aligned (safetensors files align nothing: a 2-byte bf16 scalar shifts every tensor behind
    /// it) are copied, not wrapped (#1344): the kernels' vector loads read them wrong in place.
    /// </summary>
    [Fact]
    public void MisalignedWeightsAreNotPlannedInPlace()
    {
        const long MiB = 1 << 20;
        var aligned = Weight("aligned", 0, 4 * MiB);
        var twoBytes = Weight("twoBytes", (4 * MiB) + 16 + 2, 4 * MiB);
        var eightBytes = Weight("eightBytes", (8 * MiB) + 64 + 8, 4 * MiB);
        var sixteenBytes = Weight("sixteenBytes", (12 * MiB) + 128 + 16, 4 * MiB);

        var runs = MappedWeightRuns.Plan([aligned, twoBytes, eightBytes, sixteenBytes]);

        Assert.Equal([aligned, sixteenBytes], runs.Keys.OrderBy(b => b.Id));
        Assert.Null(MappedWeightRuns.InPlace(twoBytes));
        Assert.Null(MappedWeightRuns.InPlace(eightBytes));
    }

    /// <summary>
    /// A mapped file laid out like an unaligned safetensors checkpoint (#1344, unsloth/gemma-4-E4B-it-NVFP4 gave garbage on Metal): bf16 and
    /// f32 matrices at offsets 2, 4 and 6 bytes past a 16-byte boundary give the results of copies of the same bytes, bit for bit, at a
    /// matvec and a prompt-sized row count; only the aligned matrix is wrapped.
    /// </summary>
    [Theory]
    [InlineData(1)]
    [InlineData(64)]
    public void MisalignedWeightsOfAMappedFileGiveTheCopiesResults(int rows)
    {
        Assert.SkipUnless(OperatingSystem.IsMacOS(), "Needs macOS.");
        var metal = new MetalProvider();
        Assert.SkipUnless(metal.CheckAvailability().IsAvailable, "No usable Metal device.");

        const int K = 1024;
        (string Name, DataType Type, int Seed)[] specs =
            [("aligned", DataType.F32, 11), ("bf16_2", DataType.BF16, 12), ("f32_4", DataType.F32, 13), ("bf16_6", DataType.BF16, 14)];
        var data = specs.Select(w => Rnd.WeightBytes(w.Type, (long)K * K, w.Seed, 0.05f)).ToArray();
        var offsets = new long[specs.Length];
        long end = 0;
        for (int i = 0; i < specs.Length; i++)
        {
            long misalign = i * 2;
            offsets[i] = ((end + 4095) / 4096 * 4096) + 32 + misalign;
            end = offsets[i] + data[i].Length;
        }

        Assert.Equal([0L, 2L, 4L, 6L], offsets.Select(o => o % 16));
        long fileBytes = end;
        string path = Path.Combine(Path.GetTempPath(), $"sharplight-misaligned-weights-{Environment.ProcessId}-{Guid.NewGuid():N}.bin");
        try
        {
            using (var stream = File.Create(path))
            {
                for (int i = 0; i < specs.Length; i++)
                {
                    stream.Position = offsets[i];
                    stream.Write(data[i]);
                }
            }

            using var file = MemoryMappedFile.CreateFromFile(path, FileMode.Open, null, 0, MemoryMappedFileAccess.Read);
            using var view = file.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);
            byte* mapping = null;
            view.SafeMemoryMappedViewHandle.AcquirePointer(ref mapping);
            try
            {
                mapping += view.PointerOffset;
                Assert.Equal(0, (long)mapping % 4096);
                using var device = metal.OpenDevice(metal.GetDevices()[0]);
                var mapped = Run(device, (offset, bytes) => new MappedSource(mapping, fileBytes, offset, bytes), out long wrapped);
                var copied = Run(device, (offset, bytes) => new MemSource(new ReadOnlySpan<byte>(mapping + offset, (int)bytes).ToArray(), zeroCopy: false), out long none);

                for (int i = 0; i < specs.Length; i++)
                {
                    Assert.True(copied[i].SequenceEqual(mapped[i]), $"{specs[i].Name} (offset {offsets[i]}): mapped results differ from the copy's.");
                }

                long page = Environment.SystemPageSize;
                Assert.Equal(0, none);
                Assert.InRange(wrapped, data[0].Length, data[0].Length + (2 * page));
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

        float[][] Run(IComputeDevice device, Func<long, long, IWeightSource> source, out long wrappedBytes)
        {
            var tg = new TG("misaligned");
            for (int i = 0; i < specs.Length; i++)
            {
                tg.Weights[specs[i].Name] = new() { Name = specs[i].Name, Type = specs[i].Type, Shape = new Shape(K, K), Source = source(offsets[i], data[i].Length) };
            }

            var x = tg.InF("x", TG.T, K);
            foreach (var w in specs)
            {
                tg.B.Output(w.Name, tg.B.MatMul(x, tg.B.Weight(w.Name)));
            }

            var graph = tg.B.Build();
            using var model = CompiledModel.Compile(graph, new PlacementOptions
            {
                Devices = [new DeviceSlot { Device = device }],
                Compile = new CompileOptions { MaxTokens = 64, ContextLength = 64 },
                DeviceReserveBytes = 0,
            });
            wrappedBytes = ((MetalDevice)device).WrappedMappingBytes;
            float[] input = [.. Enumerable.Range(0, rows * K).Select(i => MathF.Sin(i * 0.37f))];
            model.SetInput(graph.Inputs[0], MemoryMarshal.AsBytes(input.AsSpan()));
            var parameters = new RunParameters();
            parameters.Symbols["T"] = rows;
            model.Run(parameters);
            return [.. specs.Select(w =>
            {
                var y = new float[rows * K];
                model.GetOutput<float>(w.Name, y);
                return y;
            })];
        }
    }

    [Fact]
    public void RepackedWeightsOfAMappedFileAreNotWrapped()
    {
        Assert.SkipUnless(OperatingSystem.IsMacOS(), "Needs macOS.");
        var metal = new MetalProvider();
        Assert.SkipUnless(metal.CheckAvailability().IsAvailable, "No usable Metal device.");

        // A file like a Q8_0 GGUF: f32 weights read in place around a Q8_0 matrix the lowering repacks (Q8_0Split, K % 128 == 0).
        const int K = 1024;
        byte[] dense0 = Rnd.WeightBytes(DataType.F32, (long)K * K, 1, 0.05f);
        byte[] quant = Rnd.WeightBytes(DataType.Q8_0, (long)K * K, 2, 0.05f);
        byte[] dense1 = Rnd.WeightBytes(DataType.F32, (long)K * K, 3, 0.05f);
        byte[] tail = Rnd.WeightBytes(DataType.F32, (long)K * K, 4, 0.05f);
        long quantOffset = (dense0.Length + 4095) / 4096 * 4096 + 32;
        long dense1Offset = (quantOffset + quant.Length + 31) / 32 * 32;
        long tailOffset = dense1Offset + dense1.Length;
        long fileBytes = tailOffset + tail.Length;
        var timingLog = new System.Collections.Concurrent.ConcurrentQueue<string>();
        string path = Path.Combine(Path.GetTempPath(), $"sharplight-mapped-weights-{Environment.ProcessId}-{Guid.NewGuid():N}.bin");
        try
        {
            using (var stream = File.Create(path))
            {
                stream.Write(dense0);
                stream.Position = quantOffset;
                stream.Write(quant);
                stream.Position = dense1Offset;
                stream.Write(dense1);
                stream.Write(tail);
            }

            using var file = MemoryMappedFile.CreateFromFile(path, FileMode.Open, null, 0, MemoryMappedFileAccess.Read);
            using var view = file.CreateViewAccessor(0, 0, MemoryMappedFileAccess.Read);
            byte* mapping = null;
            view.SafeMemoryMappedViewHandle.AcquirePointer(ref mapping);
            try
            {
                mapping += view.PointerOffset;
                using var device = metal.OpenDevice(metal.GetDevices()[0]);
                IWeightSource Mapped(long offset, long bytes) => new MappedSource(mapping, fileBytes, offset, bytes);
                timingLog.Clear();
                var mapped = Run(device, Mapped, out long wrapped);
                // The prefault locks the Q8_0 matrix's file pages too (it is a weight of the mapping); they are unlocked before the residency
                // set with its repacked copy is committed, so they are not wired twice (#1307).
                long page0 = Environment.SystemPageSize;
                if (((MetalDevice)device).Residency is not null && Sharplight.Metal.DiagnosticSwitches.PrefaultLock
                    && Sharplight.Metal.DiagnosticSwitches.PrefaultEarly && !timingLog.Any(l => l.Contains("early prefault skipped")))
                {
                    var unlocked = timingLog.Select(l => System.Text.RegularExpressions.Regex.Match(l, @"unlocked ([0-9.]+) MB of copied weights' sources"))
                        .Where(m => m.Success).Select(m => double.Parse(m.Groups[1].Value, System.Globalization.CultureInfo.InvariantCulture)).ToList();
                    Assert.Single(unlocked);
                    Assert.InRange(unlocked[0], (quant.Length - (2 * page0)) / 1e6 - 0.1, fileBytes / 1e6);
                }

                var copied = Run(device, (offset, bytes) => new MemSource(new ReadOnlySpan<byte>(mapping + offset, (int)bytes).ToArray(), zeroCopy: false), out long none);

                // The f32 weights are wrapped (dense0, and dense1 with tail after it: a run each, page-rounded), the Q8_0 matrix between
                // them is not; and reading in place gives the copies' results bit for bit.
                long page = Environment.SystemPageSize;
                long inPlace = dense0.Length + dense1.Length + tail.Length;
                Assert.Equal(0, none);
                Assert.InRange(wrapped, inPlace, inPlace + (4 * page));
                Assert.True(wrapped < fileBytes - quant.Length + (4 * page), $"{wrapped} bytes of the {fileBytes}-byte file are wrapped.");
                Assert.Equal(copied, mapped);

                // Another compiled model holding a range of dense1 alone: the run of dense1 and tail is not inside it, so it gets a range
                // of its own over the same pages, which reads the same bytes.
                var tg = new TG("dense1");
                tg.Weights["dense1"] = new() { Name = "dense1", Type = DataType.F32, Shape = new Shape(K, K), Source = Mapped(dense1Offset, dense1.Length) };
                tg.B.Output("y", tg.B.MatMul(tg.InF("x", TG.T, K), tg.B.Weight("dense1")));
                using var other = Compile(device, tg.B.Build());
                long otherRange = ((MetalDevice)device).WrappedMappingBytes;
                Assert.InRange(otherRange, dense1.Length, dense1.Length + (2 * page));
                Assert.Equal(copied, Run(device, Mapped, out long overlapping));
                Assert.InRange(overlapping, otherRange + inPlace, otherRange + inPlace + (4 * page));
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

        CompiledModel Compile(IComputeDevice device, ComputeGraph graph) => CompiledModel.Compile(graph, new PlacementOptions
        {
            Devices = [new DeviceSlot { Device = device }],
            Compile = new CompileOptions { MaxTokens = 8, ContextLength = 64, TimingLog = timingLog.Enqueue },
            DeviceReserveBytes = 0,
        });

        float[] Run(IComputeDevice device, Func<long, long, IWeightSource> source, out long wrappedBytes)
        {
            var tg = new TG("mapped");
            tg.Weights["dense0"] = new() { Name = "dense0", Type = DataType.F32, Shape = new Shape(K, K), Source = source(0, dense0.Length) };
            tg.Weights["quant"] = new() { Name = "quant", Type = DataType.Q8_0, Shape = new Shape(K, K), Source = source(quantOffset, quant.Length) };
            tg.Weights["dense1"] = new() { Name = "dense1", Type = DataType.F32, Shape = new Shape(K, K), Source = source(dense1Offset, dense1.Length) };
            tg.Weights["tail"] = new() { Name = "tail", Type = DataType.F32, Shape = new Shape(K, K), Source = source(tailOffset, tail.Length) };
            var b = tg.B;
            var x = tg.InF("x", TG.T, K);
            var h = b.MatMul(b.MatMul(x, b.Weight("dense0")), b.Weight("quant"));
            b.Output("y", b.Add(b.MatMul(h, b.Weight("dense1")), b.MatMul(h, b.Weight("tail"))));
            var graph = b.Build();
            using var model = Compile(device, graph);
            wrappedBytes = ((MetalDevice)device).WrappedMappingBytes;
            float[] input = [.. Enumerable.Range(0, 4 * K).Select(i => MathF.Sin(i * 0.37f))];
            model.SetInput(graph.Inputs[0], MemoryMarshal.AsBytes(input.AsSpan()));
            var parameters = new RunParameters();
            parameters.Symbols["T"] = 4;
            model.Run(parameters);
            var y = new float[4 * K];
            model.GetOutput<float>("y", y);
            return y;
        }
    }
}
