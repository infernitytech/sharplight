using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using Sharplight.Cuda.Interop;

namespace Sharplight.Cuda;

/// <summary>
/// Copies pageable host memory to the device with a kernel that reads the host addresses directly (#1432): on a driver with HMM
/// (<c>CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS</c> = 1) but without read-only registration (driver 610, #1427), the mapped expert banks of
/// sparse expert compilations can't be page-locked, yet the GPU can read them over PCIe itself. Each copy is a run of selected experts; a
/// launch copies up to <see cref="MaxCopies"/> of them on the upload stream and takes no CPU time (the staged copier's fills read every byte
/// on the CPU, docs/benchmarks/1427.md). The banks' pages must have device mappings already (<see cref="CudaDevice.MapForDevice"/> at load):
/// a GPU page fault on pageable memory is serviced by the CPU, ~0.3 GB/s and every core busy on the RTX 4090 (docs/benchmarks/1432.md).
/// </summary>
/// <remarks>Not thread-safe: callers hold <see cref="CudaDevice.StreamLock"/>.</remarks>
internal sealed unsafe class CudaHostGather : IDisposable
{
    /// <summary>Copies one launch takes (its parameter: three arrays of this many 64-bit values, 3 KiB).</summary>
    internal const int MaxCopies = 128;

    /// <summary>Bytes one block copies per stride.</summary>
    private const long ChunkBytes = 64 << 10;

    /// <summary>Most blocks per copy (2 MiB of a copy in one stride).</summary>
    private const uint MaxChunksPerCopy = 32;

    /// <summary>
    /// <c>host_gather</c>: blockIdx.y picks the copy, blockIdx.x strides over its 64 KiB chunks; 16-byte streaming loads where the source,
    /// destination and length allow, bytes otherwise. Written as CUDA C++ (below), compiled by NVRTC 13.2 for compute_75 and lowered to
    /// PTX ISA 7.0 / sm_70, so that every driver of CUDA 11 and later JIT-compiles it without NVRTC at run time.
    /// <code>
    /// struct Table { unsigned long long source[128], destination[128], bytes[128]; };
    /// extern "C" __global__ void __launch_bounds__(256) host_gather(const __grid_constant__ Table table)
    /// {
    ///     const unsigned long long s = table.source[blockIdx.y], d = table.destination[blockIdx.y], n = table.bytes[blockIdx.y];
    ///     for (unsigned long long begin = blockIdx.x * 65536ull; begin &lt; n; begin += gridDim.x * 65536ull)
    ///     {
    ///         const unsigned long long end = begin + 65536ull &lt; n ? begin + 65536ull : n;
    ///         if (((s | d | begin | end) &amp; 15) == 0)
    ///             for (unsigned long long i = begin + threadIdx.x * 16; i &lt; end; i += 4096)
    ///                 *(uint4*)(d + i) = __ldcs((const uint4*)(s + i));
    ///         else
    ///             for (unsigned long long i = begin + threadIdx.x; i &lt; end; i += 256)
    ///                 *(unsigned char*)(d + i) = *(const unsigned char*)(s + i);
    ///     }
    /// }
    /// </code>
    /// </summary>
    private const string Ptx = """
        .version 7.0
        .target sm_70
        .address_size 64

        	// .globl	host_gather

        .visible .entry host_gather(
        	.param .align 8 .b8 host_gather_param_0[3072]
        )
        .maxntid 256, 1, 1
        {
        	.reg .pred 	%p<8>;
        	.reg .b16 	%rs<2>;
        	.reg .b32 	%r<11>;
        	.reg .b64 	%rd<32>;


        	mov.b64 	%rd15, host_gather_param_0;
        	mov.u32 	%r1, %ctaid.y;
        	mul.wide.u32 	%rd17, %r1, 8;
        	add.s64 	%rd18, %rd15, %rd17;
        	ld.param.u64 	%rd1, [%rd18];
        	ld.param.u64 	%rd2, [%rd18+1024];
        	mov.u32 	%r2, %ctaid.x;
        	mul.wide.u32 	%rd29, %r2, 65536;
        	ld.param.u64 	%rd4, [%rd18+2048];
        	setp.ge.u64 	%p1, %rd29, %rd4;
        	@%p1 bra 	$L__BB0_8;

        	mov.u32 	%r3, %nctaid.x;
        	mul.wide.u32 	%rd5, %r3, 65536;
        	mov.u32 	%r4, %tid.x;
        	shl.b32 	%r6, %r4, 4;

        $L__BB0_2:
        	add.s64 	%rd19, %rd29, 65536;
        	min.u64 	%rd7, %rd19, %rd4;
        	or.b64  	%rd20, %rd2, %rd1;
        	or.b64  	%rd21, %rd20, %rd7;
        	and.b64  	%rd22, %rd21, 15;
        	setp.eq.s64 	%p2, %rd22, 0;
        	@%p2 bra 	$L__BB0_5;

        	cvt.u64.u32 	%rd23, %r4;
        	add.s64 	%rd30, %rd29, %rd23;
        	setp.ge.u64 	%p3, %rd30, %rd7;
        	@%p3 bra 	$L__BB0_7;

        $L__BB0_4:
        	add.s64 	%rd24, %rd1, %rd30;
        	ld.u8 	%rs1, [%rd24];
        	add.s64 	%rd25, %rd2, %rd30;
        	st.u8 	[%rd25], %rs1;
        	add.s64 	%rd30, %rd30, 256;
        	setp.lt.u64 	%p4, %rd30, %rd7;
        	@%p4 bra 	$L__BB0_4;
        	bra.uni 	$L__BB0_7;

        $L__BB0_5:
        	cvt.u64.u32 	%rd26, %r6;
        	add.s64 	%rd31, %rd29, %rd26;
        	setp.ge.u64 	%p5, %rd31, %rd7;
        	@%p5 bra 	$L__BB0_7;

        $L__BB0_6:
        	add.s64 	%rd27, %rd31, %rd1;
        	// begin inline asm
        	ld.global.cs.v4.u32 {%r7,%r8,%r9,%r10}, [%rd27];
        	// end inline asm
        	add.s64 	%rd28, %rd31, %rd2;
        	st.v4.u32 	[%rd28], {%r7, %r8, %r9, %r10};
        	add.s64 	%rd31, %rd31, 4096;
        	setp.lt.u64 	%p6, %rd31, %rd7;
        	@%p6 bra 	$L__BB0_6;

        $L__BB0_7:
        	add.s64 	%rd29, %rd29, %rd5;
        	setp.lt.u64 	%p7, %rd29, %rd4;
        	@%p7 bra 	$L__BB0_2;

        $L__BB0_8:
        	ret;

        }

        """;

    private const uint Threads = 256;

    private readonly CudaDevice _dev;
    private readonly nint _module;
    private readonly nint _function;
    private Table _table;
    private int _count;
    private long _longest;

    private CudaHostGather(CudaDevice dev, nint module, nint function)
    {
        _dev = dev;
        _module = module;
        _function = function;
    }

    /// <summary>Loads the kernel; null when the driver refuses the module. The context must be current.</summary>
    internal static CudaHostGather? TryCreate(CudaDevice dev)
    {
        byte[] image = Encoding.ASCII.GetBytes(Ptx + "\0");
        nint module;
        fixed (byte* data = image)
        {
            if (CudaApi.cuModuleLoadData(&module, data) != 0)
            {
                return null;
            }
        }

        nint function;
        fixed (byte* name = "host_gather\0"u8)
        {
            if (CudaApi.cuModuleGetFunction(&function, module, name) != 0)
            {
                CudaApi.cuModuleUnload(module);
                return null;
            }
        }

        return new CudaHostGather(dev, module, function);
    }

    /// <summary>Adds a copy of <paramref name="bytes"/> at host address <paramref name="source"/> to <paramref name="destination"/>; launched when <see cref="MaxCopies"/> are pending or at <see cref="Flush"/>.</summary>
    internal void Add(ulong destination, nint source, long bytes)
    {
        if (_count == MaxCopies)
        {
            Flush();
        }

        _table.Sources[_count] = (ulong)source;
        _table.Destinations[_count] = destination;
        _table.Bytes[_count] = (ulong)bytes;
        _longest = Math.Max(_longest, bytes);
        _count++;
    }

    /// <summary>Launches the pending copies on the upload stream (<see cref="CudaDevice.Stream"/>).</summary>
    internal void Flush()
    {
        if (_count == 0)
        {
            return;
        }

        uint chunks = (uint)Math.Clamp((_longest + ChunkBytes - 1) / ChunkBytes, 1, MaxChunksPerCopy);
        fixed (Table* table = &_table)
        {
            void* parameter = table;
            CudaApi.Check(CudaApi.cuLaunchKernel(_function, chunks, (uint)_count, 1, Threads, 1, 1, 0, _dev.Stream, &parameter, null), "cuLaunchKernel(host_gather)");
        }

        _count = 0;
        _longest = 0;
    }

    /// <summary>Unloads the kernel (a context reset after a loss took it with it).</summary>
    public void Dispose()
    {
        if (!_dev.IsDisposed)
        {
            CudaApi.cuModuleUnload(_module);
        }
    }

    /// <summary>The kernel's parameter: the sources, destinations and lengths of up to <see cref="MaxCopies"/> copies.</summary>
    [StructLayout(LayoutKind.Sequential)]
    private struct Table
    {
        public Copies Sources;
        public Copies Destinations;
        public Copies Bytes;
    }

    /// <summary><see cref="MaxCopies"/> 64-bit values.</summary>
    [InlineArray(MaxCopies)]
    private struct Copies
    {
        private ulong _element;
    }
}
