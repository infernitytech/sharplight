using System.Globalization;
using Sharplight.Graph;
using Sharplight.Models;
using Sharplight.Runtime;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>
    /// Largest activation row count served by the integer-dot matvec for weights of <paramref name="type"/>, depth
    /// <paramref name="k"/> and <paramref name="n"/> outputs: 8, above which the skinny GEMM or gemm_cm2 win (K-quants:
    /// Mistral-7B Q4_K_M batch 16: 12 vs 18 ms per step; Q8_0 [17408→5120] at 12 rows: 100 µs int-dot vs 72 µs skinny), and 16
    /// for Q8_0 where the f16 tensor-core path is not usable. Q8_0 where the direct skinny GEMM serves it (<see cref="UseDirectSkinny"/>) up to 8 rows for these
    /// outputs (<see cref="SkinnyRowsFor"/>: from 1024) keeps only 2-4 rows on the matvec: from 5 rows the direct GEMM wins
    /// (RTX PRO 6000, Qwen3.8-27B Q8_0 decode steps at 5-8 rows: Vulkan 25.9-26.9 → 23.4-25.0 ms, CUDA 26.2-27.9 → 22.6-23.9 ms;
    /// at 2-4 rows it loses 3-12 %, on the RTX 4090 CUDA 0.7-1.1 % at 3-4 rows; benchmarks sections 129, 129.7). That changes the rounding of batched 5-8-row steps (serving), not
    /// that of speculative verification rows: those keep the single-row arithmetic (<see cref="InvariantRows"/>), so greedy MTP
    /// output still equals plain decoding; where single rows take this matvec (<see cref="IntDotMinRows"/>), the row-invariant rows
    /// above 4 stay on it too (#440). K-quants on CUDA C++ compiles (on Ada only where the hand-written K-quant GEMM takes 5-8 rows) likewise keep 1-4 rows (and the row-invariant ones) where the
    /// skinny GEMM takes 5-8 rows (<see cref="KQuantSkinnyFromFiveRows"/>). Metal compiles cap it by format (<see cref="MetalIntDotMaxRows"/>).
    /// </summary>
    private long IntDotMaxRows(DataType type, long k, long n)
    {
        if (DiagnosticSwitches.IntDotMaxRows is { } forced)
        {
            return forced;
        }

        if (_opt.Target == ShaderTarget.Metal)
        {
            long portable = Plain(() => PortableIntDotMaxRows(type, k, n));
            return Math.Max(Math.Min(MetalIntDotMaxRows(type), portable), IntDotMinRows(type) == 1 ? InvariantRows : 0);
        }

        return PortableIntDotMaxRows(type, k, n);
    }

    /// <summary>
    /// Largest row count of the integer-dot matvec on Metal for weights of <paramref name="type"/> (#800, benchmarks §302). Apple's GPUs
    /// have no packed int8 dot product (the quad products are byte extractions and integer multiplies), and from 4 activation columns
    /// Apple's compiler turns the K-quant kernels into code that runs 10-30x slower per column (Q6_K even with one weight row per
    /// workgroup): Llama-3.1-8B Q4_K_M decode steps of 3-4 rows took 436 ms, of 5-8 rows ~1030 ms, against 36 ms at 2. The f32 matvec,
    /// nearly flat in the rows there, serves 3-8 rows at 42-77 ms and also beats the int-dot matvec's best layout for Q4_K and Q4_0
    /// (Gemma 4 12B QAT at 4 rows: 67 against 74 ms). So every format stops at 2 rows (<c>SHARPLIGHT_MMVQ_METAL_MAX_ROWS</c>) except Q8_0,
    /// whose 3-4 rows stay on the int-dot matvec (6-8 % faster on Qwen3-0.6B; <c>SHARPLIGHT_MMVQ_METAL_Q8_MAX_ROWS</c>), with one weight
    /// row per workgroup there (<see cref="IntDotLayout"/>). Row-invariant rows stay on the matvec where single rows take it (<see cref="IntDotMaxRows"/>),
    /// which on Metal by default no format does (<see cref="IntDotMinRows"/>, #816).
    /// </summary>
    private static long MetalIntDotMaxRows(DataType type)
        => type == ShaderTypes.Q8_0R || type == DataType.Q8_0
            ? DiagnosticSwitches.MetalQ8IntDotMaxRows ?? MetalQ8IntDotMaxRowsDefault
            : DiagnosticSwitches.MetalIntDotMaxRows ?? MetalIntDotMaxRowsDefault;

    /// <summary>Default of <see cref="MetalIntDotMaxRows"/> for the formats other than Q8_0.</summary>
    private const long MetalIntDotMaxRowsDefault = 2;

    /// <summary>Default of <see cref="MetalIntDotMaxRows"/> for Q8_0.</summary>
    private const long MetalQ8IntDotMaxRowsDefault = 4;

    /// <summary><see cref="IntDotMaxRows"/> of the targets without a rule of their own.</summary>
    private long PortableIntDotMaxRows(DataType type, long k, long n)
    {
        if (type != ShaderTypes.Q8_0R && type != DataType.Q8_0)
        {
            return KQuantSkinnyFromFiveRows(type, k, n) ? Math.Max(CudaKQuantIntDotMaxRows, InvariantRows) : 8;
        }

        if (!(DiagnosticSwitches.SkinnyGemm && CoopUsable(type, k)))
        {
            return 16;
        }

        return UseDirectSkinny(type, half: true, 1, k) && (DiagnosticSwitches.SkinnyGemmMaxRows ?? SkinnyRowsFor(n, type)) >= MatvecMaxRows
            ? Math.Max(Q8DirectSkinnyIntDotMaxRows, IntDotMinRows(type) == 1 ? InvariantRows : 0) : 8;
    }

    /// <summary>Largest row count of the Q8_0 int-dot matvec where the direct skinny GEMM takes the rows above it (<see cref="IntDotMaxRows"/>).</summary>
    private const long Q8DirectSkinnyIntDotMaxRows = 4;

    /// <summary>Largest row count of the K-quant int-dot matvec on CUDA C++ compiles where the skinny GEMM takes the rows above it (<see cref="KQuantSkinnyFromFiveRows"/>).</summary>
    private const long CudaKQuantIntDotMaxRows = 4;

    /// <summary>
    /// True when the int-dot matvec of K-quant weights (Q4_K / Q5_K / Q6_K) of depth <paramref name="k"/> and <paramref name="n"/> outputs
    /// stops at <see cref="CudaKQuantIntDotMaxRows"/> rows and leaves 5-8 rows to the skinny GEMM's range (<c>gemm_sk</c> on the shared f16
    /// copy of x, or in its place the hand-written K-quant GEMM, <see cref="NativeKQuantSkinnyRange"/>, #599): CUDA C++ (NVRTC) compiles
    /// when the skinny GEMM serves 8 rows at this width (<see cref="SkinnyRowsFor"/>: from 1024 outputs). On Blackwell the matvec and the skinny
    /// GEMM tie since the matvec takes <c>__dp4a</c> (#217, benchmarks §218.3). On Ada (<see cref="DeviceFeatures.NativeGemmInt8Preferred"/>:
    /// f16 tensor-core products with f32 accumulation at half rate) the matvec beats the skinny GEMM at 5-8 rows by 2-29 % (RTX 4090 at 8 rows:
    /// Gemma 4 31B Q4_K_M 41.6 → 32.7 ms, §218.4), but loses to the hand-written K-quant GEMM (Qwen3-8B Q4_K_M at 8 rows 8.5 → 7.2 ms, #601,
    /// §276.2), so there the matvec stops at 4 rows only where that GEMM takes 5-8 rows (<see cref="NativeKQuantTakesFiveRows"/>).
    /// Q4Z_G32 (AWQ / compressed-tensors int4, #1652) stops at 4 rows only where the hand-written K-quant GEMM takes 5-8 (its skinny GEMM
    /// rows otherwise stay on the matvec): RTX PRO 6000, Qwen3.8-27B-AWQ-INT4 decode step at 8 rows 21.1 ms on the matvec against 16.9 at 9
    /// rows on that GEMM (docs/benchmarks/1652.md).
    /// Vulkan keeps the matvec up to 8 rows: its SPIR-V compile is faster there (Gemma at 8 rows 34 ms on the RTX 4090). Row-invariant
    /// (verification) rows above 4 stay on the matvec's single-row layout.
    /// </summary>
    private bool KQuantSkinnyFromFiveRows(DataType type, long k, long n)
        => (type == DataType.Q4_K || type == DataType.Q5_K || type == DataType.Q6_K || IsQ4zG32(type)) && _compiler.CompilesCuda(_opt.Target)
           && (DiagnosticSwitches.CudaKQuantSkinny ?? (IsQ4zG32(type) ? NativeKQuantTakesFiveRows(type, k, n)
               : !_opt.Has(DeviceFeatures.NativeGemmInt8Preferred) || NativeKQuantTakesFiveRows(type, k, n)))
           && DiagnosticSwitches.SkinnyGemm && CoopUsable(type, k)
           && (DiagnosticSwitches.SkinnyGemmMaxRows ?? SkinnyRowsFor(n, type)) >= MatvecMaxRows;

    /// <summary>
    /// True when the hand-written K-quant GEMM takes the skinny GEMM's rows above the int-dot matvec's <see cref="CudaKQuantIntDotMaxRows"/>
    /// (and the row-invariant rows) for [<paramref name="n"/>, <paramref name="k"/>] weights of <paramref name="type"/>
    /// (<see cref="NativeKQuantSkinnyRange"/>; not with <c>SHARPLIGHT_NATIVE_KQ_MIN_ROWS</c> above 5).
    /// </summary>
    private bool NativeKQuantTakesFiveRows(DataType type, long k, long n)
        => NativeKQuantSkinnyRange(type, n, k, Math.Max(CudaKQuantIntDotMaxRows, InvariantRows) + 1) is not null;

    /// <summary>
    /// First row count the skinny GEMM serves for a matmul whose small batches take the int-dot matvec: right above the int-dot
    /// range when that ends below <see cref="MatvecMaxRows"/> (<c>SHARPLIGHT_MMVQ_MAX_ROWS</c>) and the skinny GEMM covers the
    /// rows up to it for <paramref name="n"/> output rows, else above both the int-dot and the f32 matvec ranges.
    /// </summary>
    private long IntDotSkinnyMinRows(TensorRef w, long k, long n)
    {
        long cap = IntDotMaxRows(w.Type, k, n);
        return Math.Max((cap < MatvecMaxRows && SkinnyMaxRowsFor(n, w) >= MatvecMaxRows ? cap : Math.Max(MatvecMaxRows, cap)) + 1, InvariantRows + 1);
    }

    /// <summary>Threads an int-dot matvec launch aims for (splitting K inside workgroups when there are few weight rows).</summary>
    private const long IntDotTargetThreads = 128 * 1024;

    /// <summary>Activation-row buckets the integer-dot matvec is specialized for (each serves rows up to its size).</summary>
    private static readonly int[] s_intDotColumnBuckets = [1, 2, 4, 8, 16, 32];

    /// <summary>
    /// q8 copies of activations, shared by every int-dot matvec that reads the same rows (e.g. the Q, K and V projections),
    /// keyed by the activations' root value and layout, the row range the quantization runs for, the launch condition
    /// it was emitted under and the first row a compile without row-invariant rows gives the copy (<c>PlainMinRows</c>, see
    /// <see cref="QuantizedActivations"/>).
    /// </summary>
    private readonly Dictionary<(Value Root, long ByteOffset, long XStride, long K, long MinRows, long MaxRows, ActivationCode Code, object? Condition, long PlainMinRows), TensorRef> _quantizedActivations = [];

    /// <summary>Arena allocations that live as long as a root value (released by <see cref="ReleaseRootScratch"/>).</summary>
    private readonly Dictionary<Value, List<object>> _rootScratch = [];

    /// <summary>
    /// True when the integer-dot matvec (<c>mmvq.slang</c>, <see cref="DeviceFeatures.IntDot"/>) handles weights of
    /// <paramref name="type"/> with reduction length <paramref name="k"/>: q8-quantized activations, int8 dot products. IQ4_XS (#1277)
    /// runs by 32-value sub-blocks like IQ4_NL, in whole 256-value super-blocks. Not the dense NVFP4 matmuls whose every row count the FP4
    /// GEMM serves (<see cref="NativeFp4TakesAllRows"/>, #1110).
    /// </summary>
    /// <remarks>
    /// The matvec reads the quantized activation rows (k + k / 4 bytes) with 16-byte loads; where the target needs aligned vector loads
    /// (<see cref="LoweringOptions.AlignedVectorAccess"/>) the rows must be a multiple of 16 bytes, i.e. k a multiple of 64.
    /// </remarks>
    private bool UseIntDotMatvec(Node n, DataType type, long k)
        => QuantizedActivationsAllowed(n) && _opt.Has(DeviceFeatures.IntDot) && _opt.Has(DeviceFeatures.SubgroupOps)
           && (!_opt.AlignedVectorAccess || k % 64 == 0)
           && (k % 256 == 0 && (type == ShaderTypes.Q8_0R || type == DataType.Q4_K || type == DataType.Q5_K || type == DataType.Q6_K || type == DataType.IQ4_XS)
               || k % 32 == 0 && DiagnosticSwitches.IntDotBlockFormats && s_intDotBlockFormats.Contains(type))
           && !NativeFp4TakesAllRows(n, type, k);

    /// <summary>
    /// True when the integer-dot expert matvec (<c>moe_mmvq</c>) handles the expert products of weights of <paramref name="type"/>: the
    /// formats of <see cref="UseIntDotMatvec"/>, and the grid formats of ggml's low-bit quantizations (IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS /
    /// IQ3_S, 256-value super-blocks), whose decode matvec otherwise runs in f32 at about half the memory bandwidth and computes gate and up
    /// in separate launches. Dense matmuls of those formats keep the f32 kernels.
    /// </summary>
    private bool UseIntDotExpertMatvec(Node n, DataType type, long k)
        => UseIntDotMatvec(n, type, k)
           || k % 256 == 0 && DiagnosticSwitches.IntDotGridFormats && s_intDotGridFormats.Contains(type)
              && QuantizedActivationsAllowed(n) && _opt.Has(DeviceFeatures.IntDot) && _opt.Has(DeviceFeatures.SubgroupOps);

    private static readonly HashSet<DataType> s_intDotGridFormats = [DataType.IQ2_XXS, DataType.IQ2_XS, DataType.IQ2_S, DataType.IQ3_XXS, DataType.IQ3_S];

    /// <summary>
    /// False for matmuls marked <see cref="StandardOps.F32ActivationsAttribute"/> or <see cref="StandardOps.QuantizedActivationsAttribute"/>
    /// = false (unless the compile allows reduced precision; the latter also not under
    /// <see cref="PerformanceOptions.QuantizedDenoiserActivations"/>): their activations must not be quantized to 8 bits or fewer (int-dot
    /// matvec, int8 GEMMs, FP4 GEMM).
    /// </summary>
    private bool QuantizedActivationsAllowed(Node n) => QuantizedActivationsAllowedUnder(n, _opt.Compile);

    /// <summary><see cref="QuantizedActivationsAllowed(Node)"/> under <paramref name="compile"/>.</summary>
    private static bool QuantizedActivationsAllowedUnder(Node n, CompileOptions compile)
        => HalfActivationsAllowedUnder(n, compile)
           && (compile.AllowReducedPrecision || compile.Performance.QuantizedDenoiserActivations == true
               || n.Attributes.Get(StandardOps.QuantizedActivationsAttribute, true));

    /// <summary>
    /// False for matmuls marked <see cref="StandardOps.F32ActivationsAttribute"/> (unless the compile allows reduced precision): they keep
    /// their activations out of the f16 tensor-core GEMMs too. Matmuls marked only <see cref="StandardOps.QuantizedActivationsAttribute"/>
    /// = false take those (#2558).
    /// </summary>
    private bool HalfActivationsAllowed(Node n) => HalfActivationsAllowedUnder(n, _opt.Compile);

    /// <summary><see cref="HalfActivationsAllowed(Node)"/> under <paramref name="compile"/>.</summary>
    private static bool HalfActivationsAllowedUnder(Node n, CompileOptions compile)
        => compile.AllowReducedPrecision || !n.Attributes.Get(StandardOps.F32ActivationsAttribute, false);

    /// <summary>
    /// True when products of <paramref name="weight"/> may quantize their activations to a low-precision float format (E4M3 for the
    /// FP8 GEMMs, E2M1 for the FP4 GEMM): not for a weight whose quantization format is weight-only (<see cref="WeightInfo.Activations"/>
    /// <see cref="ActivationScheme.Unquantized"/>: W4A16 NVFP4, W8A16 FP8) unless the compile allows reduced precision; those products
    /// take the kernels that keep the activations (the integer-dot matvec's q8 blocks, the skinny GEMM and the GEMMs on decoded weights).
    /// </summary>
    private bool LowPrecisionActivationsAllowed(WeightInfo? weight) => LowPrecisionActivationsAllowedUnder(weight, _opt.Compile);

    /// <summary><see cref="LowPrecisionActivationsAllowed(WeightInfo)"/> under <paramref name="compile"/>.</summary>
    private static bool LowPrecisionActivationsAllowedUnder(WeightInfo? weight, CompileOptions compile)
        => compile.AllowReducedPrecision || weight?.Activations != ActivationScheme.Unquantized;

    /// <summary>
    /// Block formats of the integer-dot matvec read 32 values per chunk: the 32-value GGUF blocks, and the group-scaled formats of
    /// quantized Hugging Face checkpoints (integer codes with a zero point, NVFP4 with and without a global scale).
    /// </summary>
    private static readonly HashSet<DataType> s_intDotBlockFormats =
    [
        DataType.Q8_0, DataType.Q4_0, DataType.Q5_0, DataType.IQ4_NL, DataType.MXFP4, ShaderTypes.MXFP4R,
        DataType.Q4Z_G32, ShaderTypes.Q4Z_G32C, DataType.Q4Z_G128, DataType.Q8Z_G32, DataType.Q8Z_G128, DataType.NVFP4, DataType.NVFP4_GS, ShaderTypes.NVFP4P, ShaderTypes.NVFP4P_GS,
    ];

    /// <summary>
    /// Rows (inclusive) from which the int-dot path serves a matmul: 1, except where the compile keeps single rows exact in the
    /// activations (<see cref="ExactSingleRows"/>: f32 matvec, int-dot from 2 rows): Q8_0, and on Metal every format (#816).
    /// </summary>
    /// <remarks>
    /// On Metal, single rows on the int-dot matvec would keep row-invariant (speculative verification) rows on it too, and from 4
    /// columns Apple's compiler makes the K-quant kernels 10-30x slower (<see cref="MetalIntDotMaxRows"/>): Llama-3.1-8B Q4_K_M steps
    /// of 8 verification rows took 278 ms there against 79 ms on the f32 matvec, 4 rows 59.8 against 44.1 ms (Qwen3-0.6B: 91 against
    /// 9.7 ms, 10.6 against 6.1 ms). Single rows on the f32 matvec cost 1.5 % (Llama 34.4 → 34.9 ms) to 2.4 % (Qwen3-0.6B 3.88 → 3.97 ms)
    /// of a plain decode step; benchmarks §312.
    /// </remarks>
    private long IntDotMinRows(DataType type)
        => ExactSingleRows && (type == ShaderTypes.Q8_0R || type == DataType.Q8_0 || _opt.Target == ShaderTarget.Metal) ? 2 : 1;

    /// <summary>
    /// Whether single rows stay on the f32 matvec (<see cref="Runtime.CompileOptions.ExactSingleRowActivations"/>): those of Q8_0 weights,
    /// on Metal those of every format (<see cref="IntDotMinRows"/>). By default only SPIR-V compiles take the int-dot matvec for them (#157:
    /// NVIDIA's Vulkan driver runs the f32 split-K matvec of row-invariant verification rows slowly, while on CUDA it is the faster
    /// single-row kernel; benchmarks §158). WGSL keeps them on the f32 matvec too: with wgpu's barrier before every dispatch, Q8_0 single
    /// rows on the int-dot matvec cost 2-4 % more GPU time per decode step than the f32 split-K matvec, even with the int-dot matvec
    /// quantizing x itself (<see cref="IntDotSharedX"/>; RTX 4090: SmolLM2-135M 773 vs 755 µs, Qwen3-0.6B 1,333 vs 1,279 µs; #2481). Since the
    /// dual gate / up matvec writes the down projection's q8_1 row on WGSL (<c>MQ_Y8L</c>, #2538) Qwen3-0.6B is level (1,286-1,307 vs
    /// 1,282-1,286 µs, decode level) and 8 % faster barrier-free, but SmolLM2-135M (gate / up K = 576: f32 matvec, only the down projection
    /// on int-dot) stays 2 % slower with barriers (772 vs 756 µs, decode 2-3 % lower), so they stay exact. Neither fix of #2631 gets SmolLM2
    /// there (docs/benchmarks/2631.md): Q8_0R on int-dot from K % 64 put every projection on it at 777 µs (no faster barrier-free either), and
    /// the f32 dual matvec cannot write the q8_1 row cheaply, because every 32-row workgroup layout it would need costs at least +16 µs per step
    /// against the ≤ 5 µs the down projection would save.
    /// </summary>
    private bool ExactSingleRows => _opt.Compile.ExactSingleRowActivations ?? _opt.Target != ShaderTarget.SpirV;

    /// <summary>
    /// True when the single-row int-dot matvec may quantize its activation row into shared memory itself (<c>MQ_XS</c> in mmvq.slang, #2481)
    /// instead of reading the q8_1 row of a quantize_q8_1 launch: WGSL compiles (<c>SHARPLIGHT_MMVQ_SHARED_X=0</c> turns it off). On WebGPU
    /// every launch is a barrier-separated dispatch: Qwen3-0.6B Q4_K_M decode runs 55 dispatches fewer per step at the same GPU time, and
    /// Q8_0 single rows on the int-dot matvec (<c>--exact-q8 false</c>) 1,429 → ~1,333 µs of GPU time per step.
    /// </summary>
    private bool IntDotSharedX => _opt.Target == ShaderTarget.Wgsl && DiagnosticSwitches.IntDotSharedX;

    /// <summary>
    /// True when the single-row variant of an int-dot matvec over x (<paramref name="source"/>'s rows of <paramref name="k"/> values) quantizes
    /// x into shared memory itself (<see cref="IntDotSharedX"/>): one activation row per row of x, f32 rows, single rows served
    /// (<paramref name="minRows"/> 1) and larger ones too (they keep the quantize_q8_1 launch, from 2 rows on), the q8_1 row and the
    /// matvec's partial sums fitting the workgroup memory, and no producer writing the q8_1 rows of single steps (a row norm's copy,
    /// <see cref="NormQ8Copy"/>, costs the reader nothing). Not in compiles with row-invariant rows: their 2-4-row steps read the q8_1
    /// rows in the single-row layout and must round as the single row does, which WGSL (no <c>precise</c> through naga) does not promise
    /// across two different kernels.
    /// </summary>
    private bool QuantizesSingleRowInMatvec(Value source, TensorRef x, long xStride, long rowsPerLead, long k, long n, long minRows, long maxRows)
    {
        if (!IntDotSharedX || rowsPerLead != 1 || minRows != 1 || maxRows < 2 || x.Type != DataType.F32 || k % 32 != 0
            || k + k / 4 + 1024 > _opt.MaxSharedMemory || InvariantRows > 0 || n > IntDotSharedXMaxOutputs)
        {
            return false;
        }

        var root = RootOf(source);
        bool shareable = x.Buffer == _arena && (ReferenceEquals(x, Ref(source)) || FlattenedRowsOf(x, Ref(source))) && !_concatSliceRoots.Contains(root)
                         && _refs.TryGetValue(root, out var rootRef) && rootRef.Buffer == _arena;
        return !(shareable && (NormQ8Copy(root, x, xStride, k, rowsPerLead) is { } norm && norm.Written(1)
                               || ProducerQ8CopyOf(root, x, xStride, k, rowsPerLead) is { } produced && produced.Written(1)));
    }

    /// <summary>
    /// Emits the activation quantization and the integer-dot matvec launches of a matmul (or of a dual matmul when
    /// <paramref name="weights"/> holds two matrices), both conditioned on the row count being in the int-dot range.
    /// <paramref name="compile"/> builds the matvec entry from its macros (library or generated dual or store-epilogue source);
    /// <paramref name="epilogueArgs"/> are the tensors a store epilogue reads (<c>e0</c> .. <c>e2</c>). With <paramref name="member"/>
    /// (a plain single matmul), the launch is recorded for the multi-output int-dot matvec of the matmul's group, if it has one
    /// (<see cref="NoteIntDotMultiPart"/>), and skips the bindings that launch serves.
    /// </summary>
    private void EmitIntDotMatvec(string label, Node[] nodes, Value source, TensorRef x, long xStride, long rowsPerLead, TensorRef[] weights, TensorRef y,
        long n, long k, Func<Dictionary<string, string>, CompiledKernel> compile, TensorRef[]? epilogueArgs = null, long? yStride = null, Node? member = null,
        Value? output = null)
    {
        epilogueArgs ??= [];
        var w = weights[0];
        long minRows = IntDotFirstRow(w.Type);
        Func<Bindings, long> rows = b => Rows(b, x) * rowsPerLead;
        long maxRows = IntDotMaxRows(w.Type, k, n);
        bool InRange(Bindings b) => rows(b) >= minRows && rows(b) <= maxRows;
        var group = member is not null && weights.Length == 1 && epilogueArgs.Length == 0 && rowsPerLead == 1 && TryGetMatvecGroup(member, out var g)
            ? g : null;
        // The single-row variant quantizes x itself (#2481; the quantize_q8_1 launch runs from 2 rows on), unless the matmul belongs to a
        // multi-output group: one quantize launch and one merged matvec are fewer launches than a self-quantizing matvec per member.
        bool sharedX = group is null && QuantizesSingleRowInMatvec(source, x, xStride, rowsPerLead, k, n, minRows, maxRows);
        var buckets = new Dictionary<int, (Dictionary<string, string> Macros, int Subgroups, Func<Bindings, bool> Selects)>();
        var quantized = QuantizedActivations(label, nodes, source, x, xStride, rowsPerLead, k, sharedX ? 2 : minRows, maxRows);

        int format = WeightFormat(w.Type)!.Value;
        long chunks = k / IntDotChunkValues(w.Type);
        var (y8, y8Arrivals, y8Layout) = output is null ? (null, null, null) : IntDotQ8Copy(output, y, rowsPerLead, n, chunks, w.Type, weights.Length > 1,
            minRows, epilogueArgs.Length == 0 && (yStride ?? n) == n);
        var variants = new List<KernelVariant>();
        foreach (int columns in s_intDotColumnBuckets)
        {
            if (columns < minRows || columns / 2 >= maxRows)
            {
                continue;
            }

            // Buckets with row-invariant rows keep the single-row layout (same K split per row).
            var layout = y8Layout is { } local && columns == 1 ? local
                : sharedX && columns == 1 ? SharedXLayout(n, chunks, w.Type, weights.Length > 1)
                : IntDotLayout(InvariantBucket(columns) ? 1 : columns, n, chunks, w.Type, weights.Length > 1);
            var macros = Macros(("WFMT", format), ("K", k), ("N", n), ("Y_STRIDE", yStride ?? n), ("ROW_BYTES", w.Type.ByteSize(k) + "ull"),
                ("MQ_COLS", columns), ("MQ_ROWS", layout.Rows), ("MQ_SG", layout.Subgroups), ("MQ_LPR", layout.LanesPerRow),
                ("DUAL", weights.Length - 1), ("KERNEL_MMVQ", 1));
            // SPIR-V compiles of formats whose single rows take this kernel: explicit sums (mmvq.slang), which the Vulkan drivers
            // otherwise contract differently in variants that split K over several subgroups (benchmarks §123) or have more
            // columns (Q4_0 / Q5_0 at 2 rows, #440). Plain compiles
            // take them too: what the driver makes of the implicit expression in a plain single-row kernel differs per driver
            // (Blackwell / RADV vs the RTX 4090's, #102), so only the same explicit form on both sides reproduces it everywhere.
            // NVRTC (PTX) contracts every variant alike and keeps the implicit form.
            if (IntDotMinRows(w.Type) == 1 && _opt.Target == ShaderTarget.SpirV)
            {
                macros["MQ_FMA_CHAIN"] = "1";
            }

            if (y8 is not null && y8Arrivals is null)
            {
                // The single-row variant writes the q8_1 row of y within its workgroups (subgroups owning rows where a row group is a
                // whole subgroup); the others take the same parameters.
                macros[columns == 1 ? "MQ_Y8L" : "MQ_Y8L_ARG"] = "1";
                if (columns == 1 && layout.LanesPerRow == _opt.SubgroupSize)
                {
                    macros["MQ_SG_ROWS"] = "1";
                }
            }
            else if (y8 is not null)
            {
                // The single-row variant writes the q8_1 row of y; the others take the same parameters.
                macros[columns == 1 ? "MQ_Y8" : "MQ_Y8_ARG"] = "1";
                if (columns == 1)
                {
                    AddCrossWorkgroupMacros(macros);
                }
            }

            if (sharedX)
            {
                // The single-row variant quantizes x itself; the others take the same parameters.
                macros[columns == 1 ? "MQ_XS" : "MQ_XS_ARG"] = "1";
            }

            AlignIntDotLoads(macros);
            if (columns > 1)
            {
                foreach (var (name, value) in DiagnosticSwitches.IntDotExtraMacros)
                {
                    macros[name] = value;
                }
            }

            int bucket = columns;
            long rowsPerWorkgroup = layout.LanesPerRow < _opt.SubgroupSize || macros.ContainsKey("MQ_SG_ROWS")
                ? layout.Subgroups * (_opt.SubgroupSize / layout.LanesPerRow) * layout.Rows
                : layout.Rows;
            int previous = variants.Count == 0 ? 0 : s_intDotColumnBuckets[Array.IndexOf(s_intDotColumnBuckets, columns) - 1];
            if (group is not null && layout.Rows == 1 && layout.LanesPerRow == _opt.SubgroupSize && columns <= MultiMatvecMaxRows)
            {
                buckets[columns] = (macros, layout.Subgroups, b => InRange(b) && rows(b) <= bucket && rows(b) > previous);
            }

            variants.Add(new KernelVariant(b => InRange(b) && rows(b) <= bucket, compile(macros), _ => new Grid(Grid.Div(n, rowsPerWorkgroup))));
        }

        if (group is not null && NoteIntDotMultiPart(group, member!, quantized, w, y, yStride ?? n, buckets, TokenArg(x, rowsPerLead)))
        {
            variants = [.. variants.Select(v => v with { When = b => v.When(b) && !(group.IntDotServes?.Invoke(b) ?? false) })];
        }

        PointerArg[] xArgs = sharedX ? [Pointer(quantized), Pointer(x)] : [Pointer(quantized)];
        TensorRef[] xInputs = sharedX ? [quantized, x] : [quantized];
        Emit($"{label} int-dot", nodes, variants,
            y8 is null
                ? [.. xArgs, .. weights.Select(Pointer), Pointer(y), .. epilogueArgs.Select(Pointer), TokenArg(x, rowsPerLead)]
                : y8Arrivals is null
                ? [.. xArgs, .. weights.Select(Pointer), Pointer(y), Pointer(y8), .. epilogueArgs.Select(Pointer), TokenArg(x, rowsPerLead)]
                : [.. xArgs, .. weights.Select(Pointer), Pointer(y), Pointer(y8), Pointer(y8Arrivals), .. epilogueArgs.Select(Pointer), TokenArg(x, rowsPerLead)],
            [.. xInputs, .. weights, .. epilogueArgs], y8 is null ? [y] : y8Arrivals is null ? [y, y8] : [y, y8, y8Arrivals]);
    }

    /// <summary>
    /// The q8_1 row of <paramref name="output"/> (its f32 rows <paramref name="y"/>, [.., <paramref name="n"/>]) for the int-dot matvec
    /// about to be emitted to write at single rows (<c>MQ_Y8</c>, #1173), and the block arrival counters it uses; nulls when it does not
    /// apply. It applies where an int-dot matvec reads the output as x at one row (it quantizes the other row counts into the same rows,
    /// <see cref="ProducerQ8Copy"/>), the single-row variant makes one output value per workgroup (<paramref name="plainStore"/>: dense y,
    /// no store epilogue) and workgroups can hand data to each other. Saves the reader's quantize_q8_1 launch and its barrier per
    /// step: on Vulkan the down projection's input after the dual gate / up matvec. Without cross-workgroup fences (WGSL) the
    /// single-row variant takes a layout whose workgroups own whole 32-value blocks of y and quantize them in shared memory (<c>MQ_Y8L</c>,
    /// #2538; not with row-invariant rows): then the arrivals are null and the layout is returned.
    /// </summary>
    private (TensorRef? Copy, TensorRef? Arrivals, (int Rows, int Subgroups, int LanesPerRow)? Layout) IntDotQ8Copy(Value output, TensorRef y,
        long rowsPerLead, long n, long chunks, DataType type, bool dual, long minRows, bool plainStore)
    {
        if (!DiagnosticSwitches.IntDotQ8Copy || !plainStore || rowsPerLead != 1 || minRows != 1 || n % 32 != 0
            || !y.IsDense || y.Shape[^1] != n || !IntDotSingleRowReader(output, n))
        {
            return (null, null, null);
        }

        if (!_opt.CrossWorkgroupFences)
        {
            // Not in compiles with row-invariant rows: their 2-4-row buckets keep the single-row layout's K split (IntDotLayout).
            if (!DiagnosticSwitches.IntDotQ8LocalCopy || InvariantRows > 0 || Q8LocalLayout(n, chunks) is not { } local
                || ProducerQ8Copy(output, y, rows => rows == 1) is not { } localCopy)
            {
                return (null, null, null);
            }

            return (localCopy, null, local);
        }

        var layout = IntDotLayout(1, n, chunks, type, dual);
        if (layout.Rows != 1 || layout.LanesPerRow != _opt.SubgroupSize)
        {
            return (null, null, null);
        }

        if (ProducerQ8Copy(output, y, rows => rows == 1) is not { } copy)
        {
            return (null, null, null);
        }

        long bytes = Math.Max(16, n / 32 * 4);
        if (_mmvqY8Arrivals is null || _mmvqY8Arrivals.Bytes < bytes)
        {
            _mmvqY8Arrivals = NewBuffer(BufferKind.Weight, "const:mmvq-y8-arrivals", bytes, init: new byte[bytes]);
        }

        return (copy, new TensorRef(_mmvqY8Arrivals, 0, DataType.U32, [bytes / 4], [1], null), null);
    }

    /// <summary>
    /// Layout of the single-row int-dot matvec that writes the q8_1 row of y within its workgroups (<c>MQ_Y8L</c>, #2538): weight rows per
    /// row group, subgroups and lanes per row group such that a workgroup owns a multiple of 32 rows dividing <paramref name="n"/>; null when
    /// none fits the workgroup limit. <c>SHARPLIGHT_MMVQ_Y8_LOCAL_LAYOUT</c> forces another one.
    /// </summary>
    private (int Rows, int Subgroups, int LanesPerRow)? Q8LocalLayout(long n, long chunks)
    {
        int sg = _opt.SubgroupSize;
        var layout = DiagnosticSwitches.IntDotQ8LocalLayout is { } forced
            ? (Rows: forced[0], Subgroups: forced[1], LanesPerRow: forced.Length > 2 ? Math.Min(forced[2], sg) : sg)
            : (Rows: 1, Subgroups: 8, LanesPerRow: Math.Max(1, sg / 4));
        long rowsPerWorkgroup = layout.Subgroups * (sg / layout.LanesPerRow) * layout.Rows;
        return rowsPerWorkgroup % 32 == 0 && n % rowsPerWorkgroup == 0 && layout.Subgroups * sg <= _opt.MaxWorkgroupThreads && chunks >= layout.LanesPerRow
            ? layout : null;
    }

    /// <summary>
    /// Arrival counters of the int-dot matvecs writing q8_1 rows (<see cref="IntDotQ8Copy"/>): zero when created, and every launch leaves
    /// them zero. One buffer for all of them: the launches list it as an output, so they run one after another.
    /// </summary>
    private BufferDecl? _mmvqY8Arrivals;

    /// <summary>True when a matmul of the segment reads <paramref name="value"/> (rows of <paramref name="k"/> values) as x on the int-dot matvec at one row.</summary>
    private bool IntDotSingleRowReader(Value value, long k)
    {
        foreach (var node in _seg.Nodes)
        {
            if (node.Op.Name != "MatMul" || node.Inputs.Length < 2 || RootOf(node.Inputs[0]) != value || node.Inputs[1].Shape.Rank != 2
                || node.Inputs[0].Shape[-1].IsSymbolic || node.Inputs[0].Shape[-1].Fixed != k)
            {
                continue;
            }

            var w = node.Inputs[1];
            var type = ReaderWeightType(w);
            if (type != DataType.F32 && UseIntDotMatvec(node, type, k) && IntDotFirstRow(type) == 1 && IntDotMaxRows(type, k, w.Shape.Dims[0].Fixed) >= 1)
            {
                return true;
            }
        }

        return false;
    }

    /// <summary>
    /// The quantized copy of <paramref name="x"/> (q8_1 for the int8 kernels, E4M3 for the fp8 GEMM, f16 rows for the f16
    /// tensor-core GEMMs), made by a quantization launch that runs while x has <paramref name="minRows"/> to <paramref name="maxRows"/> rows; reused when
    /// an earlier matmul over the same rows (same root value, layout, row range, encoding and launch condition) already made one.
    /// <paramref name="plainMinRows"/> is the first row the reader would give the copy in a compile without row-invariant rows (default
    /// <paramref name="minRows"/>): readers share a copy only when they agree on it too, so a row-invariant compile shares copies (and
    /// with them forms multi-output GEMMs, which round differently from separate launches) exactly where the plain compile does (#485).
    /// </summary>
    private TensorRef QuantizedActivations(string label, Node[] nodes, Value source, TensorRef x, long xStride, long rowsPerLead, long k, long minRows,
        long maxRows, ActivationCode code = ActivationCode.Q8_1, long? plainMinRows = null)
    {
        var result = QuantizedActivationsCore(label, nodes, source, x, xStride, rowsPerLead, k, minRows, maxRows, code, plainMinRows ?? minRows);
        NoteCopyReader(RootOf(source), result, nodes, minRows, maxRows, x.Shape[0] * rowsPerLead);
        return result;
    }

    /// <summary>
    /// True when <paramref name="x"/> is <paramref name="source"/>'s static dense rows seen as one row axis (PlanMatMul's [B·T, K] view of a
    /// fixed-batch encoder's [B, T, K], #1691): the same memory, so the copies of the source's rows (a producer's f16 copy, #1708) serve it.
    /// </summary>
    private static bool FlattenedRowsOf(TensorRef x, TensorRef source)
        => x.Buffer == source.Buffer && x.ByteOffset == source.ByteOffset && x.Type == source.Type && x.Symbol is null && source.Symbol is null
           && x.IsDense && source.IsDense && x.Rank == 2 && source.Rank > 2 && source.Shape[^1] == x.Shape[1]
           && source.Shape.Aggregate(1L, (a, d) => a * d) == x.Shape[0] * x.Shape[1];

    private TensorRef QuantizedActivationsCore(string label, Node[] nodes, Value source, TensorRef x, long xStride, long rowsPerLead, long k, long minRows,
        long maxRows, ActivationCode code, long plainMinRows)
    {
        var root = RootOf(source);
        // Shared only while x is the root's own arena memory (not a concatenation computed in slices: its slices and views
        // share one root): copies made for this matmul are temporaries.
        bool shareable = x.Buffer == _arena && (ReferenceEquals(x, Ref(source)) || FlattenedRowsOf(x, Ref(source))) && !_concatSliceRoots.Contains(root)
                         && _refs.TryGetValue(root, out var rootRef) && rootRef.Buffer == _arena;
        var cacheKey = (root, x.ByteOffset, xStride, k, minRows, maxRows, code, (object?)_launchCondition, plainMinRows);
        if (shareable && _quantizedActivations.TryGetValue(cacheKey, out var cached))
        {
            return cached;
        }

        if (code == ActivationCode.F16 && shareable && NormHalfCopy(root, x, xStride, k, Math.Min(minRows, plainMinRows)) is { } normCopy)
        {
            if (normCopy.RangeScales is { } scales)
            {
                _rangeScales[normCopy.Copy] = scales;
            }

            // The producer writes the copy for some steps only; the others convert into the same buffer.
            if (normCopy.Written is { } written)
            {
                var conversionKey = (root, x.ByteOffset, xStride, k, minRows, maxRows, code, (object?)_launchCondition, plainMinRows);
                if (_quantizedActivations.TryAdd(conversionKey, normCopy.Copy))
                {
                    EmitActivationConversion(label, nodes, x, xStride, rowsPerLead, k, minRows, maxRows, code, normCopy.Copy, written);
                }
            }
            else if (maxRows > normCopy.MaxRows)
            {
                long from = Math.Max(minRows, normCopy.MaxRows + 1);
                var extensionKey = (root, x.ByteOffset, xStride, k, from, maxRows, code, (object?)_launchCondition, plainMinRows);
                if (_quantizedActivations.TryAdd(extensionKey, normCopy.Copy))
                {
                    EmitActivationConversion(label, nodes, x, xStride, rowsPerLead, k, from, maxRows, code, normCopy.Copy);
                }
            }

            return normCopy.Copy;
        }

        // Integer activations in [-128, 127] (the int8 codes of a static quantization, #1692) quantize exactly with unit block scales;
        // the producers' q8_1 rows scale by block maxima, so these take their own conversion, or the integer rows their row kernel
        // wrote (#1702, AddIntegerQ8CopyOutput).
        bool integerRows = code == ActivationCode.Q8_1 && Graph.Optimization.QuantizedProducts.IsInt8(root);
        if (code == ActivationCode.Q8_1 && (!integerRows || _integerQ8Copies.Contains(root)) && shareable
            && ProducerQ8CopyOf(root, x, xStride, k, rowsPerLead) is { } produced)
        {
            // The producer writes the rows for some steps only; the others quantize into the same rows.
            if (_quantizedActivations.TryAdd(cacheKey, produced.Copy))
            {
                EmitActivationConversion(label, nodes, x, xStride, rowsPerLead, k, minRows, maxRows, code, produced.Copy, produced.Written, integerRows);
            }

            return produced.Copy;
        }

        if (code == ActivationCode.Q8_1 && !integerRows && shareable && NormQ8Copy(root, x, xStride, k, rowsPerLead) is { } q8Copy)
        {
            // The norm writes the rows for some steps only (decode steps, prompt steps of the int8 GEMMs); the others of this reader's
            // range quantize into the same rows (#78: Qwen3.8-27B Q8_0 prefills of 171+ tokens read unwritten q8_1 rows).
            if (_quantizedActivations.TryAdd(cacheKey, q8Copy.Copy))
            {
                EmitActivationConversion(label, nodes, x, xStride, rowsPerLead, k, minRows, maxRows, code, q8Copy.Copy, q8Copy.Written);
            }

            return q8Copy.Copy;
        }

        if (code == ActivationCode.Fp8 && shareable && NormFp8Copy(root, x, xStride, k) is { } fp8Copy)
        {
            // The producer writes the rows for some steps only (a norm from a row count on, the dual pair's store at the steps
            // Fp8StoreServes selects); the others quantize into the same rows.
            if (_quantizedActivations.TryAdd(cacheKey, fp8Copy.Copy))
            {
                EmitActivationConversion(label, nodes, x, xStride, rowsPerLead, k, minRows, maxRows, code, fp8Copy.Copy, fp8Copy.Written);
            }

            return fp8Copy.Copy;
        }

        if (code == ActivationCode.Fp4 && shareable && ProducerFp4Copy(root, x, xStride, k, rowsPerLead) is { } fp4Copy)
        {
            // The norm or the dual FP4 GEMM writes the rows from fp4Copy.MinRows rows on; smaller steps quantize into the same rows.
            if (_quantizedActivations.TryAdd(cacheKey, fp4Copy.Copy))
            {
                EmitActivationConversion(label, nodes, x, xStride, rowsPerLead, k, minRows, maxRows, code, fp4Copy.Copy, rows => rows >= fp4Copy.MinRows,
                    fp4Exact: _fp4ExactRoots.Contains(root));
            }

            return fp4Copy.Copy;
        }

        if (code is ActivationCode.SplitF16 or ActivationCode.ScaledF16 or ActivationCode.SplitF16Blocks or ActivationCode.ScaledF16Blocks && shareable && NormSplitCopy(root, x, xStride, k, code) is { } splitCopy)
        {
            // The LayerNorm writes the split rows for some steps only; the others split into the same rows.
            if (_quantizedActivations.TryAdd(cacheKey, splitCopy.Copy))
            {
                EmitActivationConversion(label, nodes, x, xStride, rowsPerLead, k, minRows, maxRows, code, splitCopy.Copy, splitCopy.Written);
            }

            return splitCopy.Copy;
        }

        long rowsMax = x.Shape[0] * rowsPerLead;
        long[] shape = [rowsMax, code switch { ActivationCode.Fp8 => k + k / 32, ActivationCode.Fp4 => Fp4ActivationRowBytes(k), ActivationCode.F16 => 2 * k, ActivationCode.SplitF16 => 4 * k + 16, ActivationCode.ScaledF16 => 2 * k + 16, ActivationCode.SplitF16Blocks or ActivationCode.ScaledF16Blocks => SplitRowBytes(code, k), _ => k + k / 4 }];
        if (code == ActivationCode.Fp8)
        {
            // With the hand-written FP8 GEMM, room for the dense copy of the scales after the rows.
            shape[0] = Fp8ActivationRows(rowsMax, shape[1]);
        }

        if (code == ActivationCode.Fp4)
        {
            // FP4 rows come in groups of 128 (codes, scale plane, row scales).
            shape[0] = Fp4ActivationRows(rowsMax);
        }

        if (code == ActivationCode.F16 && DiagnosticSwitches.F16RangeGuard)
        {
            // A row-ranged copy (x is no norm output, so its rows may exceed f16's range): the scale words follow the rows.
            shape[0] += RangeScaleRows(rowsMax, k);
        }

        TensorRef quantized;
        if (shareable)
        {
            var allocation = new object();
            long offset = _alloc.Allocate(allocation, DataType.U8.ByteSize(shape[0] * shape[1]));
            quantized = new TensorRef(_arena, offset, DataType.U8, shape, TensorRef.DenseStrides(shape), x.Symbol);
            if (!_rootScratch.TryGetValue(root, out var list))
            {
                _rootScratch[root] = list = [];
            }

            list.Add(allocation);
            _quantizedActivations[cacheKey] = quantized;
        }
        else
        {
            quantized = Temp(DataType.U8, shape, x.Symbol);
        }

        if (code == ActivationCode.Fp8)
        {
            NoteDenseScales(quantized, rowsMax);
        }

        if (code == ActivationCode.F16 && DiagnosticSwitches.F16RangeGuard)
        {
            _rangeScales[quantized] = rowsMax * k * 2;
        }

        EmitActivationConversion(label, nodes, x, xStride, rowsPerLead, k, minRows, maxRows, code, quantized, integerRows: integerRows,
            fp4Exact: code == ActivationCode.Fp4 && _fp4ExactRoots.Contains(root));
        return quantized;
    }

    /// <summary>
    /// The launch converting x into <paramref name="quantized"/> while x has <paramref name="minRows"/> to <paramref name="maxRows"/> rows,
    /// except for the row counts where <paramref name="written"/> holds (the producer of x wrote the copy). With <paramref name="integerRows"/>
    /// (q8_1 of integers in [-128, 127]) the codes are x itself and every block scale 1 (<c>Q8_INTEGER</c>). With <paramref name="fp4Exact"/>
    /// (FP4 rows of a value in <see cref="_fp4ExactRoots"/>) <c>quantize_fp4</c> codes as the dual FP4 GEMM's row store (<c>Q4N_EXACT</c>).
    /// </summary>
    private void EmitActivationConversion(string label, Node[] nodes, TensorRef x, long xStride, long rowsPerLead, long k, long minRows, long maxRows,
        ActivationCode code, TensorRef quantized, Func<long, bool>? written = null, bool integerRows = false, bool fp4Exact = false)
    {
        Func<Bindings, long> rows = b => Rows(b, x) * rowsPerLead;
        bool ranged = code == ActivationCode.F16 && _rangeScales.ContainsKey(quantized);
        var kernel = code switch
        {
            ActivationCode.Fp8 => Lib("gemm_fp8.slang", "quantize_fp8", QuantizeFp8Macros(k, xStride, quantized)),
            ActivationCode.Fp4 => QuantizeFp4Kernel(k, xStride, exact: fp4Exact),
            ActivationCode.F16 when ranged => Lib("data.slang", "to_f16_ranged",
                AlignConversion(Macros(("K", k), ("X_STRIDE", xStride), ("Y_RS", _rangeScales[quantized] + "ull")), x, xStride, quantized, k)),
            ActivationCode.F16 => Lib("data.slang", "to_f16", AlignConversion(Macros(("K", k), ("X_STRIDE", xStride)), x, xStride, quantized, k)),
            ActivationCode.SplitF16 or ActivationCode.ScaledF16 => SplitRowsKernel(code, k, xStride, x, quantized),
            ActivationCode.SplitF16Blocks => Lib("data.slang", "split_blocks", AlignConversion(Macros(("K", k), ("X_STRIDE", xStride)), x, xStride, quantized, k)),
            ActivationCode.ScaledF16Blocks => Lib("data.slang", "split_blocks",
                AlignConversion(Macros(("K", k), ("X_STRIDE", xStride), ("SPLIT_PARTS", 1)), x, xStride, quantized, k)),
            _ => Lib("mmvq.slang", "quantize_q8_1", AlignIntDotLoads(Macros(("K", k), ("X_STRIDE", xStride), ("KERNEL_QUANTIZE_Q8_1", 1), ("Q8_INTEGER", integerRows ? 1 : 0)))),
        };
        long valuesPerThread = code == ActivationCode.F16 ? 8 : 4;
        int splitLanes = code is ActivationCode.SplitF16 or ActivationCode.ScaledF16 ? SplitRowsLanes(k) : 0;
        Func<Bindings, Grid> grid = code is ActivationCode.SplitF16Blocks or ActivationCode.ScaledF16Blocks
            ? b => new Grid(Grid.Div(rows(b) * (k / 8), 256))
            : splitLanes > 0
            ? b => new Grid(Grid.Div(rows(b), 256 / splitLanes))
            : code is ActivationCode.SplitF16 or ActivationCode.ScaledF16 or ActivationCode.Fp4 || ranged
            ? b => new Grid((uint)rows(b))
            : b => new Grid(Grid.Div(rows(b) * (k / valuesPerThread), 256));
        string what = code switch { ActivationCode.Fp8 => "fp8", ActivationCode.Fp4 => "fp4", ActivationCode.F16 => ranged ? "ranged f16" : "f16", ActivationCode.SplitF16 => "split f16", ActivationCode.ScaledF16 => "scaled f16", ActivationCode.SplitF16Blocks => "block-split f16", ActivationCode.ScaledF16Blocks => "block-scaled f16", _ => integerRows ? "int8 q8" : "q8" };
        Emit($"{label} x→{what}", nodes,
            [new KernelVariant(b => rows(b) >= minRows && rows(b) <= maxRows && !(written?.Invoke(rows(b)) ?? false), kernel, grid)],
            [Pointer(x), Pointer(quantized), TokenArg(x, rowsPerLead)],
            [x], [quantized]);
    }

    /// <summary>
    /// Lanes per row of <c>split_rows_narrow</c> for rows of <paramref name="k"/> values (8 per lane and step, a power of two up to
    /// the 32-lane subgroup), or 0 for <c>split_rows</c> (a 256-thread workgroup per row): rows up to <see cref="SplitRowsNarrowMaxK"/> values, where split_rows
    /// leaves most of its threads idle (ConvNeXt-tiny's 96-value rows: 12 of 256; #69).
    /// </summary>
    private int SplitRowsLanes(long k)
    {
        if (!DiagnosticSwitches.SplitRowsNarrow || k > SplitRowsNarrowMaxK || _opt.SubgroupSize != 32 || !_opt.Has(DeviceFeatures.SubgroupOps))
        {
            return 0;
        }

        int lanes = 1;
        while (lanes < 32 && lanes * 8 < k)
        {
            lanes *= 2;
        }

        return lanes;
    }

    /// <summary>
    /// Longest rows <c>split_rows_narrow</c> takes: RTX PRO 4500 (CUDA), ConvNeXt-tiny b8, 25088 rows of 384 values 46.6 → 32.4 us,
    /// but 768-value rows 13.7 → 15.6 us (three dependent steps per lane), so those keep split_rows.
    /// RTX 4090 (Vulkan) crosses over at the same place (benchmarks §211.3).
    /// </summary>
    private const long SplitRowsNarrowMaxK = 512;

    /// <summary>The split pass (<c>split_rows</c> or <c>split_rows_narrow</c>, see <see cref="SplitRowsLanes"/>) for <paramref name="code"/>.</summary>
    private CompiledKernel SplitRowsKernel(ActivationCode code, long k, long xStride, TensorRef x, TensorRef y)
    {
        int lanes = SplitRowsLanes(k);
        var macros = AlignConversion(Macros(("K", k), ("X_STRIDE", xStride)), x, xStride, y, k);
        if (code == ActivationCode.ScaledF16)
        {
            macros["SPLIT_PARTS"] = "1";
        }

        if (lanes == 0)
        {
            return Lib("data.slang", "split_rows", macros);
        }

        macros["SPLIT_LANES"] = lanes.ToString(System.Globalization.CultureInfo.InvariantCulture);
        return Lib("data.slang", "split_rows_narrow", macros);
    }

    /// <summary>Macros of <c>quantize_fp8</c> writing <paramref name="quantized"/> (with its dense scale copy when it has one).</summary>
    private Dictionary<string, string> QuantizeFp8Macros(long k, long xStride, TensorRef quantized)
    {
        var macros = Macros(("K", k), ("X_STRIDE", xStride), ("KERNEL_QUANTIZE_FP8", 1));
        if (DenseScaleCapacityOf(quantized) is > 0 and var cap)
        {
            macros["DENSE_XCAP"] = cap.ToString(CultureInfo.InvariantCulture);
        }

        return macros;
    }

    /// <summary>
    /// Declares the 16-byte alignment of mmvq.slang's vector loads (<c>SL_A16_MQ</c>) where the device's compiler gains from it
    /// (<see cref="DeviceFeatures.AlignedVectorLoads"/>, #517, benchmarks §287), unless <c>SHARPLIGHT_ALIGNED_LOADS</c> lists the families itself.
    /// At K % 64 != 0, which only targets without <see cref="LoweringOptions.AlignedVectorAccess"/> lower, the quantized rows are not 16-byte
    /// aligned and the shader keeps plain loads for them (<c>MQ_X4</c>).
    /// </summary>
    private Dictionary<string, string> AlignIntDotLoads(Dictionary<string, string> macros)
    {
        if (AlignedLoadsByDefault)
        {
            macros["SL_A16_MQ"] = "1";
        }

        return macros;
    }

    /// <summary>Whether the lowering picks the kernels whose vector loads declare 16-byte alignment (<see cref="DeviceFeatures.AlignedVectorLoads"/>).</summary>
    private bool AlignedLoadsByDefault
        => DiagnosticSwitches.AlignedLoads is null && _opt.Target == ShaderTarget.SpirV && _opt.Has(DeviceFeatures.AlignedVectorLoads);

    /// <summary>
    /// The same for the matmul.slang matvecs (<c>SL_A16_MV</c>, every weight format: f32, E4M3 and Q8_0 gain, the others measure equal) and the
    /// skinny GEMM (<c>SL_A16_SK</c>: E4M3 only with <see cref="DeviceFeatures.AlignedSkinnyLoads"/>; Q8_0 is 2 % slower with it, E4M3 on
    /// the RTX 4090 0.4-1.8 %, §380; MXFP4R on every such device: gpt-oss-20b's expert skinny GEMMs 2.5-15 % faster on the RTX 4090, #627)
    /// of weights of <paramref name="type"/>. Also the expert (MatMulId) kernels' macros (moe.slang's moe_matvec, the expert skinny GEMMs, #627).
    /// </summary>
    private Dictionary<string, string> AlignMatMulLoads(Dictionary<string, string> macros, DataType type)
    {
        if (!AlignedLoadsByDefault)
        {
            return macros;
        }

        macros["SL_A16_MV"] = "1";
        if (type == ShaderTypes.MXFP4R || ((type == DataType.F8E4M3 || IsFp8Weight(type)) && _opt.Has(DeviceFeatures.AlignedSkinnyLoads)))
        {
            macros["SL_A16_SK"] = "1";
        }

        return macros;
    }

    /// <summary>
    /// Declares the 16-byte alignment of the f32 → f16 / split-f16 activation conversions (<c>SL_A16_CV</c>, common.slang: to_f16,
    /// to_f16_ranged, f16_range_fixup, split_rows, split_blocks, split_strided, moe_gather_x16; #627) where the device's compiler gains
    /// from it (<see cref="AlignedLoadsByDefault"/>) and the addresses have it: the copy <paramref name="y"/> and the f32 rows
    /// <paramref name="x"/> (row stride <paramref name="xStride"/> values; null for kernels without vector loads of x) at byte offsets
    /// that are multiples of 16 (buffers start at multiples of 256), <paramref name="xStride"/> % 4 == 0 and K % 8 == 0, which makes
    /// every copy row (2 K, 4 K + 16, 2 K + 16 or 2 K / 4 K + SPLIT_BLOCK_SCALE_BYTES bytes) a multiple of 16 bytes.
    /// </summary>
    private Dictionary<string, string> AlignConversion(Dictionary<string, string> macros, TensorRef? x, long xStride, TensorRef y, long k)
    {
        if (AlignedLoadsByDefault && k % 8 == 0 && y.ByteOffset % 16 == 0
            && (x is null || (x.Type == DataType.F32 && x.ByteOffset % 16 == 0 && xStride % 4 == 0)))
        {
            macros["SL_A16_CV"] = "1";
        }

        return macros;
    }

    /// <summary>
    /// Emits the int-dot form of the per-item expert matvec of a MatMulId (decode): quantizes the activation rows and runs
    /// <c>moe_mmvq</c> while there are at most <paramref name="maxItems"/> (token, slot) items.
    /// </summary>
    private void EmitIntDotExpertMatvec(string label, Node n, TensorRef x, long xStride, long rowsPerLead, TensorRef w, TensorRef ids, TensorRef y,
        Dictionary<string, string> macros, long maxItems, long slots)
        => EmitIntDotExpertMatvec(label, [n], n, x, xStride, rowsPerLead, [w], ids, y, macros, maxItems, slots, [], m => Lib("mmvq.slang", "moe_mmvq", m));

    /// <summary>
    /// The int-dot expert matvec over one or two expert matrices (<paramref name="weights"/>; with two, the kernel source that
    /// <paramref name="compile"/> builds defines the epilogue <c>MOE_EPI</c>, which may read the per-expert <paramref name="tables"/>).
    /// </summary>
    private void EmitIntDotExpertMatvec(string label, Node[] nodes, Node n, TensorRef x, long xStride, long rowsPerLead, TensorRef[] weights, TensorRef ids,
        TensorRef y, Dictionary<string, string> macros, long maxItems, long slots, TensorRef[] tables, Func<Dictionary<string, string>, CompiledKernel> compile,
        bool slotSum = false)
    {
        var w = weights[0];
        long N = w.Shape[1];
        long K = w.Shape[2];
        // Activation rows: one per token, or one per (token, slot) item when x is per slot (rowsPerLead = slots).
        long maxRows = Math.Max(1, rowsPerLead == 1 ? maxItems / slots : maxItems);
        var quantized = QuantizedActivations(label, nodes, n.Inputs[0], x, xStride, rowsPerLead, K, 1, maxRows);
        Func<Bindings, long> items = b => Rows(b, ids) * slots;
        int lanesPerRow = Math.Min(_opt.SubgroupSize, DiagnosticSwitches.IntDotLayout is { Length: > 2 } forced ? forced[2] : _opt.SubgroupSize);
        int rowsPerGroup = DiagnosticSwitches.IntDotLayout is { } layout ? layout[0] : 1;
        int subgroups = DiagnosticSwitches.IntDotLayout is { } layout2 ? layout2[1] : 4;
        if (slotSum)
        {
            subgroups = (int)slots;   // one subgroup per slot
        }

        long rowsPerWorkgroup = (slotSum ? 1 : subgroups) * (_opt.SubgroupSize / lanesPerRow) * rowsPerGroup;
        var m = new Dictionary<string, string>(macros)
        {
            ["MQ_COLS"] = "1",
            ["MQ_ROWS"] = rowsPerGroup.ToString(CultureInfo.InvariantCulture),
            ["MQ_SG"] = subgroups.ToString(CultureInfo.InvariantCulture),
            ["MQ_LPR"] = lanesPerRow.ToString(CultureInfo.InvariantCulture),
            ["KERNEL_MOE_MMVQ"] = "1",
            ["DUAL"] = (weights.Length - 1).ToString(CultureInfo.InvariantCulture),
            ["SLOT_SUM"] = slotSum ? "1" : "0",
        };
        AlignIntDotLoads(m);
        Emit(label + " int-dot", nodes,
            [new KernelVariant(b => items(b) <= maxItems && Rows(b, x) * rowsPerLead <= maxRows, compile(m),
                b => new Grid(Grid.Div(N, rowsPerWorkgroup), (uint)Math.Max(1, slotSum ? Rows(b, ids) : items(b))))],
            [Pointer(quantized), .. weights.Select(Pointer), Pointer(ids), Pointer(y), .. tables.Select(Pointer), TokenArg(ids)],
            [quantized, .. weights, ids, .. tables], [y]);
    }

    /// <summary>Frees the arena allocations tied to <paramref name="root"/> and forgets the q8 copies made of it.</summary>
    private void ReleaseRootScratch(Value root)
    {
        if (!_rootScratch.Remove(root, out var allocations))
        {
            return;
        }

        foreach (var allocation in allocations)
        {
            _alloc.Free(allocation, root);
        }

        _halfCopies.Remove(root);
        foreach (var source in _channelsLastCopies.Keys.Where(source => RootOf(source) == root).ToList())
        {
            _channelsLastCopies.Remove(source);
        }

        foreach (var concat in _scaledConcatTensors.Keys.Where(concat => RootOf(concat) == root).ToList())
        {
            _scaledConcatTensors.Remove(concat);
        }

        foreach (var key in _convConcatStaged.Keys.Where(key => RootOf(key.Concat) == root).ToList())
        {
            _convConcatStaged.Remove(key);
        }

        foreach (var value in _scaledStaged.Keys.Where(value => RootOf(value) == root).ToList())
        {
            _scaledStaged.Remove(value);
        }

        foreach (var value in _plainStaged.Keys.Where(value => RootOf(value) == root).ToList())
        {
            _plainStaged.Remove(value);
        }

        foreach (var key in _quantizedActivations.Keys.Where(key => key.Root == root).ToList())
        {
            _quantizedActivations.Remove(key);
        }
    }

    /// <summary>Values per thread work item of the int-dot matvec for a weight format (see <c>CHUNK_VALUES</c>).</summary>
    private static long IntDotChunkValues(DataType type) => type == ShaderTypes.Q8_0R ? 16 : type == DataType.Q6_K ? 64 : 32;

    /// <summary>Weights (K x N) from which a single Q4_K / Q5_K int-dot matvec at 8 rows takes two weight rows per workgroup on Ada (benchmarks §218.4).</summary>
    private const long IntDotAdaSharedWeights = 64L << 20;

    /// <summary>
    /// Weight rows per workgroup and subgroups per workgroup of the int-dot matvec: enough threads along K to keep
    /// several chunks per thread in flight, and more rows per workgroup for more activation rows (amortizes x loads).
    /// </summary>
    private (int Rows, int Subgroups, int LanesPerRow) IntDotLayout(int columns, long n, long chunks, DataType type, bool dual)
    {
        if (DiagnosticSwitches.IntDotLayout is { } forced)
        {
            return (forced[0], forced[1], forced.Length > 2 ? Math.Min(forced[2], _opt.SubgroupSize) : _opt.SubgroupSize);
        }

        // Several weight rows per workgroup share each activation load (2-4x fewer), when there are rows enough to fill the GPU.
        // Metal compiles keep one from 4 columns (the Q8_0 rows of MetalIntDotMaxRows, row-invariant rows): Apple's compiler makes the
        // 4-row form of the 4- and 8-column buckets 4-20x slower (Gemma 4 12B QAT Q4_0 gate / up at 4 rows 2.2 ms against 0.56 ms; #800).
        int rowsPerGroup = n < 4096 ? 1 : columns >= 4 && n % 4 == 0 ? 4 : columns >= 2 && n % 2 == 0 ? 2 : 1;
        if (columns > 2 && _opt.Target == ShaderTarget.Metal && DiagnosticSwitches.MetalIntDotSingleRow)
        {
            rowsPerGroup = 1;
        }

        long workgroups = (n + rowsPerGroup - 1) / rowsPerGroup;
        int subgroups = 1;
        while (subgroups < 8 && workgroups * subgroups * _opt.SubgroupSize < IntDotTargetThreads && chunks >= subgroups * 2 * _opt.SubgroupSize)
        {
            subgroups *= 2;
        }

        // CUDA C++ (NVRTC) compiles lose more than the shared activation loads gain: on the RTX 4090, one weight row per workgroup
        // takes Qwen3-8B / Qwen3.8 27B / Gemma 4 31B Q4_K_M decode steps at 4 rows from 11.1 / 36.5 / 44.8 to 7.3 / 23.9 / 27.2 ms, at
        // 8 rows from 18.1 / 51.7 / 61.3 to 11.3 / 37.6 / 49.1 ms (benchmarks section 137). Since the kernel's CUDA form uses __dp4a
        // (#217, section 218), two rows sharing the activation loads win back where those dominate: single (not dual) matmuls at 8
        // rows, and at 4 rows Q6_K (64-value chunks) and vocabulary-wide heads. The dual form keeps one row (its accumulators
        // double). The subgroups stay those of the shared layout, so every output row keeps its K split and its sums, bit for bit.
        // On Ada (section 218.4) one row wins everywhere at 4 rows, and at 8 rows for Q4_K / Q5_K below 64 Mi weights.
        if (rowsPerGroup > 1 && DiagnosticSwitches.IntDotCudaSingleRow && _compiler.CompilesCuda(_opt.Target))
        {
            bool shared = _opt.Has(DeviceFeatures.NativeGemmInt8Preferred)
                ? columns >= 8 && ((type != DataType.Q4_K && type != DataType.Q5_K) || chunks * IntDotChunkValues(type) * n >= IntDotAdaSharedWeights)
                : columns >= 8 || (columns >= 4 && (type == DataType.Q6_K || n >= 65536));
            rowsPerGroup = !dual && n % 2 == 0 && shared ? 2 : 1;
            if (DiagnosticSwitches.IntDotCudaRows is { } table && table.TryGetValue((dual ? "d" : "") + columns, out int forcedRows) && n % forcedRows == 0)
            {
                rowsPerGroup = forcedRows;
            }
        }

        return (rowsPerGroup, subgroups, _opt.SubgroupSize);
    }

    /// <summary>
    /// Most outputs of a single-row int-dot matvec that quantizes x itself (<see cref="QuantizesSingleRowInMatvec"/>): every workgroup reads
    /// the f32 row, so a vocabulary-wide head (Qwen3-0.6B: 151,936 outputs, ~19,000 workgroups) reads it more often than one quantize
    /// launch costs it.
    /// </summary>
    private const long IntDotSharedXMaxOutputs = 16384;

    /// <summary>
    /// Layout of the single-row int-dot matvec that quantizes x itself (<c>MQ_XS</c>, #2481): 8 weight rows per workgroup of 4 subgroups,
    /// each row on half a subgroup, so that a workgroup's quantization of x serves 8 outputs (one row per workgroup re-reads x 8x as
    /// often; Qwen3-0.6B Q8_0 decode on the RTX 4090, GPU busy per step with wgpu's barriers ~1,495 → ~1,330 µs).
    /// <c>SHARPLIGHT_MMVQ_SHARED_X_LAYOUT</c> forces another one.
    /// </summary>
    private (int Rows, int Subgroups, int LanesPerRow) SharedXLayout(long n, long chunks, DataType type, bool dual)
    {
        if (DiagnosticSwitches.IntDotSharedXLayout is { } forced)
        {
            return (forced[0], forced[1], forced.Length > 2 ? Math.Min(forced[2], _opt.SubgroupSize) : _opt.SubgroupSize);
        }

        return _opt.SubgroupSize >= 16 ? (1, 4, _opt.SubgroupSize / 2) : IntDotLayout(1, n, chunks, type, dual);
    }

    /// <summary>The launch-condition guard that keeps the f32 matvec/GEMM launches off the int-dot row range.</summary>
    private Func<Bindings, bool> OutsideIntDotRange(TensorRef x, long rowsPerLead, DataType weightType, long k, long n)
    {
        long minRows = IntDotFirstRow(weightType);
        long maxRows = IntDotMaxRows(weightType, k, n);
        return b => Rows(b, x) * rowsPerLead is var r && (r < minRows || r > maxRows);
    }
}
