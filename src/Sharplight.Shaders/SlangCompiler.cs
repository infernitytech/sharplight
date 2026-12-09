using System.Collections.Concurrent;
using System.Diagnostics;
using System.Globalization;
using System.Reflection;
using System.Text;
using Sharplight.Runtime;
using Sharplight.Storage;
using SlangShaderSharp;

namespace Sharplight.Shaders;

/// <summary>
/// Thin, thread-safe wrapper over the Slang compiler that compiles kernels of the embedded kernel
/// library (or generated source) for any backend target. Kernels are looked up in the model-level cache first (keyed by the source
/// text, macros, compiler and target: the package's artifact sets, then the per-user <see cref="Runtime.ArtifactStore"/>, see
/// <see cref="Runtime.CompilationArtifacts"/>) and only then compiled. Shared by all providers.
/// </summary>
internal sealed class SlangCompiler : IDisposable
{
    private static long s_compileTicks;
    private static int s_compiled;

    private readonly string _libraryDir;
    private readonly Lazy<string> _wgslLibraryDir;
    private readonly ConcurrentDictionary<string, CompiledKernel> _memCache = new();
    private readonly KernelTranslator? _translator;
    private readonly SlangWorkerPool _pool;

    /// <summary>Creates a compiler, extracting the embedded kernel library on first use.</summary>
    public SlangCompiler()
        : this(null)
    {
    }

    /// <summary>Creates a compiler whose requests for <see cref="KernelTranslator.Target"/> go through <paramref name="translator"/>.</summary>
    /// <param name="translator">Translates Slang's output before it is cached, or <see langword="null"/>.</param>
    /// <param name="storage">The storage layout the kernel library is extracted to, or <see langword="null"/> for the one of this process.</param>
    public SlangCompiler(KernelTranslator? translator, StorageLayout? storage = null)
        : this(translator, storage, SlangWorkerPool.Shared)
    {
    }

    /// <summary>Creates a compiler that compiles on <paramref name="pool"/> (tests).</summary>
    internal SlangCompiler(KernelTranslator? translator, StorageLayout? storage, SlangWorkerPool pool)
    {
        _libraryDir = KernelLibrary.Extract(storage);
        _wgslLibraryDir = new(() => KernelLibrary.ExtractWgsl(storage));
        _translator = translator;
        _pool = pool;
    }

    /// <summary>
    /// SPIR-V for a device without <c>shaderFloat16</c> (#746): kernels go through <see cref="SpirvHalfConversions.Rewrite"/>, so
    /// <c>f16tof32</c> / <c>f32tof16</c> do not declare the <c>Float16</c> capability. Part of every SPIR-V cache key.
    /// </summary>
    internal bool SpirvWithoutFloat16 { get; init; }

    /// <summary>
    /// Storage buffer slots of a <see cref="ShaderTarget.Wgsl"/> kernel (<c>SL_WG_SLOTS</c> of <c>wgsl_ptr.slang</c>, 1 to 16): bindings
    /// 1 to this many hold the buffers its pointers address. The WebGPU provider sets the device's storage buffer limit less the parameter
    /// buffer. Part of every WGSL cache key.
    /// </summary>
    internal int WgslBufferSlots { get; init; } = 7;

    /// <summary>
    /// True when <see cref="ShaderTarget.Wgsl"/> kernels run their subgroups of <c>SG</c> lanes as logical ones inside larger or varying
    /// hardware subgroups (<c>SL_WAVE_LOGICAL</c> of <c>wgsl_ptr.slang</c>, #2131). Part of every WGSL cache key.
    /// </summary>
    internal bool WgslLogicalSubgroups { get; init; }

    /// <summary>
    /// What to do when a kernel is missing and there is no kernel compiler (<see cref="KernelCompiler"/>), appended to the
    /// <see cref="KernelCompilerUnavailableException"/>'s message; null for <see cref="DefaultMissingCompilerHint"/>. Providers name their
    /// precompile profiles here.
    /// </summary>
    internal string? MissingCompilerHint { get; init; }

    /// <summary>The provider-neutral <see cref="MissingCompilerHint"/>.</summary>
    internal const string DefaultMissingCompilerHint =
        "Load a package precompiled for this device (sharplight-convert precompile <model>.slm --profile <provider>:<device>), or ship Slang's library with the application.";

    /// <summary>Process-wide totals of the kernels this process compiled with Slang (diagnostics).</summary>
    public static CompileStatistics Statistics
        => new(Volatile.Read(ref s_compiled), TimeSpan.FromSeconds((double)Volatile.Read(ref s_compileTicks) / Stopwatch.Frequency));

    /// <summary>Slang build tag, part of every cache key (the native library ships with the SlangShaderSharp package).</summary>
    private static string Version { get; } = typeof(Slang).Assembly.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion
        ?? typeof(Slang).Assembly.GetName().Version?.ToString() ?? "";

    /// <summary>
    /// Name and version of the compiler (<c>slang-&lt;build tag&gt;</c>), recorded in the descriptors of stored code artifacts.
    /// Kernel cache keys include it, so code from another compiler version never hits.
    /// </summary>
    public static string CompilerId => "slang-" + Version;

    /// <summary>
    /// Start of the first line of every kernel compiled for <see cref="ShaderTarget.Metal"/>, followed by the threadgroup size of the
    /// entry point (<c>// sharplight-threads: 256 1 1</c>): Metal takes it at dispatch, the MSL source does not state it.
    /// </summary>
    public const string MetalThreadsHeader = "// sharplight-threads: ";

    /// <summary>
    /// Start of the first line of every kernel compiled for <see cref="ShaderTarget.CudaSource"/>, followed by the block size of the
    /// entry point (<c>// sharplight-threads: 256 1 1</c>): CUDA takes it at launch, the source does not state it.
    /// </summary>
    public const string CudaThreadsHeader = MetalThreadsHeader;

    /// <summary>Prefix of the model-level cache keys of compiled kernels (<c>kernel/&lt;content hash&gt;</c>).</summary>
    public const string KernelKeyPrefix = "kernel/";

    /// <summary>The Slang profile code for <paramref name="target"/> is generated with (e.g. <c>spirv_1_6</c>).</summary>
    public static string TargetProfile(ShaderTarget target) => Profile(target);

    /// <summary>Compiles an entry point of a library kernel file (e.g. "matmul.slang", "matvec").</summary>
    /// <param name="file">Kernel file name in the embedded library.</param>
    /// <param name="entryPoint">Entry point; also defines <c>KERNEL_&lt;ENTRY&gt;</c> for files with several entry points.</param>
    /// <param name="target">Code generation target.</param>
    /// <param name="macros">Preprocessor macros specializing the kernel.</param>
    /// <param name="cache">Optional model-level cache, see <c>Compile</c>.</param>
    /// <returns>The kernel; identical requests return the same instance. It may still be compiling in the background (see <see cref="CompiledKernel.Code"/>).</returns>
    public CompiledKernel CompileLibrary(string file, string entryPoint, ShaderTarget target, IReadOnlyDictionary<string, string> macros,
        Runtime.ICompilationCache? cache = null)
        => CompileLibrary(file, entryPoint, target, macros, cache, CancellationToken.None);

    /// <summary>Compiles an entry point of a library kernel file for a load that can be cancelled.</summary>
    /// <param name="file">Kernel file name in the embedded library.</param>
    /// <param name="entryPoint">Entry point; also defines <c>KERNEL_&lt;ENTRY&gt;</c> for files with several entry points.</param>
    /// <param name="target">Code generation target.</param>
    /// <param name="macros">Preprocessor macros specializing the kernel.</param>
    /// <param name="cache">Optional model-level cache, see <c>Compile</c>.</param>
    /// <param name="cancellationToken">The requesting load's cancellation, see <c>Compile</c>.</param>
    /// <returns>The kernel; identical requests return the same instance. It may still be compiling in the background (see <see cref="CompiledKernel.Code"/>).</returns>
    public CompiledKernel CompileLibrary(string file, string entryPoint, ShaderTarget target, IReadOnlyDictionary<string, string> macros,
        Runtime.ICompilationCache? cache, CancellationToken cancellationToken)
    {
        var source = KernelLibrary.ReadSource(file);
        // Files with several entry points guard each one with #ifdef KERNEL_<entry>.
        var m = new Dictionary<string, string>(macros) { ["KERNEL_" + entryPoint.ToUpperInvariant()] = "1" };
        return Compile(file, source, KernelLibrary.FileDigest(file), entryPoint, target, m, cache, cancellationToken);
    }

    /// <summary>Compiles generated source (may #include library files).</summary>
    /// <param name="name">File name used in diagnostics and dumps.</param>
    /// <param name="source">Slang source text.</param>
    /// <param name="entryPoint">Entry point to compile.</param>
    /// <param name="target">Code generation target.</param>
    /// <param name="macros">Preprocessor macros.</param>
    /// <param name="cache">Optional model-level cache (saved compiled models): consulted first, and given every
    /// kernel resolved so it can be exported.</param>
    /// <returns>The kernel; identical requests return the same instance. Unless it was found in a cache it compiles on a
    /// background thread (see <see cref="SlangWorkerPool"/>): a rejection by Slang surfaces as a
    /// <see cref="KernelCompilationException"/> from <see cref="CompiledKernel.Code"/>.</returns>
    public CompiledKernel Compile(string name, string source, string entryPoint, ShaderTarget target, IReadOnlyDictionary<string, string> macros,
        Runtime.ICompilationCache? cache = null)
        => Compile(name, source, entryPoint, target, macros, cache, CancellationToken.None);

    /// <summary>Compiles generated source (may #include library files) for a load that can be cancelled.</summary>
    /// <param name="name">File name used in diagnostics and dumps.</param>
    /// <param name="source">Slang source text.</param>
    /// <param name="entryPoint">Entry point to compile.</param>
    /// <param name="target">Code generation target.</param>
    /// <param name="macros">Preprocessor macros.</param>
    /// <param name="cache">Optional model-level cache, see the overload without a token.</param>
    /// <param name="cancellationToken">
    /// The requesting load's cancellation: a queued compilation that has not started yet is skipped when the tokens of all requests for
    /// the kernel are cancelled (its <see cref="CompiledKernel.CodeTask"/> then faults with <see cref="OperationCanceledException"/> and a
    /// later request queues it again, #682). The default never skips.
    /// </param>
    /// <returns>The kernel; identical requests return the same instance. Unless it was found in a cache it compiles on a
    /// background thread (see <see cref="SlangWorkerPool"/>): a rejection by Slang surfaces as a
    /// <see cref="KernelCompilationException"/> from <see cref="CompiledKernel.Code"/>.</returns>
    public CompiledKernel Compile(string name, string source, string entryPoint, ShaderTarget target, IReadOnlyDictionary<string, string> macros,
        Runtime.ICompilationCache? cache, CancellationToken cancellationToken)
        => Compile(name, source, KernelLibrary.Digest(source), entryPoint, target, macros, cache, cancellationToken);

    /// <summary>
    /// True when <paramref name="target"/> takes kernels written in CUDA C++ (<see cref="CompileCuda(string, string, string, int, int, ShaderTarget, IReadOnlyDictionary{string, string}, Runtime.ICompilationCache?, string?, CancellationToken)"/>): the compiler translates
    /// CUDA C++ for it (the CUDA provider's NVRTC, see <see cref="KernelTranslator"/>).
    /// </summary>
    public bool CompilesCuda(ShaderTarget target) => _translator is { SourceTarget: ShaderTarget.CudaSource } t && t.Target == target;

    /// <summary>
    /// Compiles a kernel written in CUDA C++ (a <c>.cu</c> file of the kernel library) for a target that takes CUDA C++
    /// (<see cref="CompilesCuda"/>): the file with <paramref name="macros"/> as <c>#define</c> lines and <paramref name="prefix"/>
    /// in front goes to the translator directly, without Slang. Kernels of this kind exist only where Slang cannot express what a
    /// provider offers (asynchronous copies, dynamic shared memory layouts); the lowering selects them through device features.
    /// </summary>
    /// <param name="file">Kernel file name in the embedded library (<c>.cu</c>).</param>
    /// <param name="prefix">Generated source placed after the macros and before the file (e.g. an epilogue function), or empty.</param>
    /// <param name="entryPoint">The <c>extern "C"</c> kernel function.</param>
    /// <param name="threads">Threads per block (x).</param>
    /// <param name="dynamicSharedBytes">Dynamic shared memory the kernel takes at launch (0 for none).</param>
    /// <param name="target">Code generation target.</param>
    /// <param name="macros">Preprocessor macros specializing the kernel.</param>
    /// <param name="cache">Optional model-level cache, consulted first and given the kernel once compiled.</param>
    /// <exception cref="NotSupportedException">The target does not take CUDA C++.</exception>
    /// <param name="tensorMaps">
    /// Tensor maps the provider encodes into the kernel's parameters after its scalars (<see cref="CudaTensorMapsHeader"/>), or null.
    /// </param>
    public CompiledKernel CompileCuda(string file, string prefix, string entryPoint, int threads, int dynamicSharedBytes, ShaderTarget target,
        IReadOnlyDictionary<string, string> macros, Runtime.ICompilationCache? cache = null, string? tensorMaps = null)
        => CompileCuda(file, prefix, entryPoint, threads, dynamicSharedBytes, target, macros, cache, tensorMaps, CancellationToken.None);

    /// <summary>Compiles a kernel written in CUDA C++ like the overload without a token, for a load that can be cancelled.</summary>
    /// <param name="file">Kernel file name in the embedded library (<c>.cu</c>).</param>
    /// <param name="prefix">Generated source placed after the macros and before the file, or empty.</param>
    /// <param name="entryPoint">The <c>extern "C"</c> kernel function.</param>
    /// <param name="threads">Threads per block (x).</param>
    /// <param name="dynamicSharedBytes">Dynamic shared memory the kernel takes at launch (0 for none).</param>
    /// <param name="target">Code generation target.</param>
    /// <param name="macros">Preprocessor macros specializing the kernel.</param>
    /// <param name="cache">Optional model-level cache, consulted first and given the kernel once compiled.</param>
    /// <param name="tensorMaps">Tensor maps encoded into the kernel's parameters (<see cref="CudaTensorMapsHeader"/>), or null.</param>
    /// <param name="cancellationToken">The requesting load's cancellation, see <c>Compile</c>.</param>
    /// <exception cref="NotSupportedException">The target does not take CUDA C++.</exception>
    public CompiledKernel CompileCuda(string file, string prefix, string entryPoint, int threads, int dynamicSharedBytes, ShaderTarget target,
        IReadOnlyDictionary<string, string> macros, Runtime.ICompilationCache? cache, string? tensorMaps, CancellationToken cancellationToken)
    {
        if (!CompilesCuda(target))
        {
            throw new NotSupportedException($"Kernel {file} is CUDA C++, which target {target} does not take.");
        }

        var translator = _translator!;
        var text = new StringBuilder();
        text.Append(CultureInfo.InvariantCulture, $"{CudaThreadsHeader}{threads} 1 1\n");
        if (dynamicSharedBytes > 0)
        {
            text.Append(CultureInfo.InvariantCulture, $"{CudaSharedHeader}{dynamicSharedBytes}\n");
        }

        if (tensorMaps is not null)
        {
            text.Append(CudaTensorMapsHeader).Append(tensorMaps).Append('\n');
        }

        foreach (var (name, value) in macros.OrderBy(m => m.Key, StringComparer.Ordinal))
        {
            text.Append("#define ").Append(name).Append(' ').Append(value).Append('\n');
        }

        text.Append(prefix).Append('\n').Append(KernelLibrary.ReadSource(file));
        string source = text.ToString();
        string key = CacheKey(KernelLibrary.Digest(source), entryPoint, target, new Dictionary<string, string>(), translator.Id);
        string ckey = KernelKeyPrefix + key;
        string? dumpPath = null;
        if (DiagnosticSwitches.DumpKernelsDirectory is { } dumpDirectory)
        {
            // The CUDA C++ source with its headers and macros (#1274), then the code it compiled to next to it.
            Directory.CreateDirectory(dumpDirectory);
            dumpPath = Path.Combine(dumpDirectory, $"{Path.GetFileNameWithoutExtension(file)}_{entryPoint}_{key[..12]}");
            File.WriteAllText(dumpPath + ".cu", source);
        }

        var kernel = GetOrQueue(key, () => new CompiledKernel(file, entryPoint, target, key), cancellationToken, fresh =>
        {
            if (cache is not null && cache.TryGet(ckey, out var stored))
            {
                fresh.CompleteFromCache(stored.ToArray());
                return;
            }

            Enqueue(fresh, () => fresh.Complete(translator.Translate(file, entryPoint, Encoding.UTF8.GetBytes(source))));
        });

        if (dumpPath is not null)
        {
            kernel.WhenReady(code => File.WriteAllBytes(dumpPath + ".cu.txt", code));
        }

        if (cache is not null && !cache.TryGet(ckey, out _))
        {
            kernel.WhenReady(code => cache.Put(ckey, code));
        }

        return kernel;
    }

    /// <summary>
    /// Start of the second header line of a CUDA C++ kernel that takes dynamic shared memory, followed by its bytes
    /// (<c>// sharplight-shared: 101376</c>); the translator keeps it in front of the PTX.
    /// </summary>
    public const string CudaSharedHeader = "// sharplight-shared: ";

    /// <summary>
    /// Start of the header line of a CUDA C++ kernel whose parameters end in tensor maps (<c>CUtensorMap</c>, 64-byte aligned after the
    /// 32-bit scalars), followed by one description per map, separated by <c>;</c>: the index of the pointer argument it covers, the
    /// rank, the dimensions innermost first, the byte strides of the outer dimensions and the box, each a comma-separated list
    /// (<c>// sharplight-tensormaps: 0 2 4096,2048 4224 128,128</c>), and optionally the swizzle span: <c>0</c> for unswizzled boxes,
    /// <c>64</c> or <c>128</c> (the default) bytes. Elements are bytes. The translator keeps the line in front of the PTX after the shared memory line.
    /// </summary>
    public const string CudaTensorMapsHeader = "// sharplight-tensormaps: ";

    private CompiledKernel Compile(string name, string source, string sourceDigest, string entryPoint, ShaderTarget target, IReadOnlyDictionary<string, string> macros,
        Runtime.ICompilationCache? cache, CancellationToken cancellationToken)
    {
        var translator = _translator is { } t && t.Target == target ? t : null;
        macros = WithAlignedLoads(macros, target);
        if (!DiagnosticSwitches.Fp8HardwareConversion)
        {
            macros = new Dictionary<string, string>(macros) { ["FP8_CVT"] = "0" };
        }

        var key = CacheKey(sourceDigest, entryPoint, target, macros, translator?.Id, HalfConversions(target), target == ShaderTarget.Wgsl ? WgslBufferSlots : 0,
            target == ShaderTarget.Wgsl && WgslLogicalSubgroups);
        string ckey = KernelKeyPrefix + key;
        if (DiagnosticSwitches.DumpKernelsDirectory is { } dumpDirectory)
        {
            Directory.CreateDirectory(dumpDirectory);
            File.WriteAllText(Path.Combine(dumpDirectory, $"{Path.GetFileNameWithoutExtension(name)}_{entryPoint}_{key[..12]}.slang"),
                $"// macros: {FormatMacros(macros)}\n{source}");
        }

        var kernel = GetOrQueue(key, () => new CompiledKernel(name, entryPoint, target, key), cancellationToken,
            fresh => Resolve(fresh, source, ckey, macros, cache, translator));

        if (DiagnosticSwitches.DumpKernelsDirectory is { } codeDirectory)
        {
            string codePath = Path.Combine(codeDirectory, $"{Path.GetFileNameWithoutExtension(name)}_{entryPoint}_{key[..12]}.{(target switch { ShaderTarget.SpirV => "spv", ShaderTarget.Metal => "metal", ShaderTarget.Wgsl => "wgsl", _ => "cu.txt" })}");
            kernel.WhenReady(code => File.WriteAllBytes(codePath, code));
        }

        if (cache is not null && !cache.TryGet(ckey, out _))
        {
            kernel.WhenReady(code => cache.Put(ckey, code));
        }

        return kernel;
    }

    /// <summary>Fills a new kernel from the model-level cache (artifact sets, then the artifact store), or queues its compilation.</summary>
    private void Resolve(CompiledKernel kernel, string source, string modelCacheKey, IReadOnlyDictionary<string, string> macros, Runtime.ICompilationCache? cache,
        KernelTranslator? translator)
    {
        if (cache is not null && cache.TryGet(modelCacheKey, out var stored))
        {
            kernel.CompleteFromCache(stored.ToArray());
            return;
        }

        if (KernelCompiler.UnavailableReason is { } reason)
        {
            // Not cached as failed: a later load with a package that holds the kernel gets it.
            _memCache.TryRemove(new KeyValuePair<string, CompiledKernel>(kernel.CacheKey, kernel));
            kernel.Fail(new KernelCompilerUnavailableException(
                $"Kernel {kernel.Name}:{kernel.EntryPoint} ({kernel.Target}) is not among the model's precompiled kernels, and this process cannot " +
                $"compile kernels: {reason}. {MissingCompilerHint ?? DefaultMissingCompilerHint}"));
            return;
        }

        Enqueue(
            kernel,
            () =>
            {
                long start = Stopwatch.GetTimestamp();
                var code = CompileUncached(SlangWorkerPool.Session, kernel.Name, source, kernel.EntryPoint, translator?.SourceTarget ?? kernel.Target, macros, kernel.Target);
                Interlocked.Add(ref s_compileTicks, Stopwatch.GetTimestamp() - start);
                Interlocked.Increment(ref s_compiled);
                if (translator is not null)
                {
                    code = translator.Translate(kernel.Name, kernel.EntryPoint, code);
                }

                if (HalfConversions(kernel.Target))
                {
                    code = SpirvHalfConversions.Rewrite(code);
                }

                kernel.Complete(code);
            });
    }

    /// <summary>
    /// The kernel of <paramref name="key"/> from the in-memory cache with the request's interest recorded, or a new one from
    /// <paramref name="create"/> that <paramref name="resolve"/> fills from a cache or queues. A kernel whose queued compilation was
    /// skipped (every request cancelled) is replaced.
    /// </summary>
    private CompiledKernel GetOrQueue(string key, Func<CompiledKernel> create, CancellationToken cancellationToken, Action<CompiledKernel> resolve)
    {
        while (true)
        {
            var fresh = create();
            var kernel = _memCache.GetOrAdd(key, fresh);
            if (kernel == fresh)
            {
                fresh.AddInterest(cancellationToken);
                resolve(fresh);
                return fresh;
            }

            if (kernel.AddInterest(cancellationToken))
            {
                return kernel;
            }

            // Skipped: its job removes it too, but may not have yet.
            _memCache.TryRemove(new KeyValuePair<string, CompiledKernel>(key, kernel));
        }
    }

    /// <summary>
    /// Queues the compilation of <paramref name="kernel"/>. The job does nothing when every request for the kernel was cancelled
    /// before it started (#682); a skipped or failed kernel leaves the in-memory cache, so later requests queue it again.
    /// </summary>
    private void Enqueue(CompiledKernel kernel, Action compile)
        => _pool.Enqueue(
            () =>
            {
                if (!kernel.TryStart())
                {
                    throw new OperationCanceledException(
                        $"Compilation of {kernel.Name}:{kernel.EntryPoint} skipped: every load that requested it was cancelled.");
                }

                compile();
            },
            error =>
            {
                // A failed or skipped kernel must not poison later requests.
                _memCache.TryRemove(new KeyValuePair<string, CompiledKernel>(kernel.CacheKey, kernel));
                kernel.Fail(error);
            });

    /// <summary>
    /// Adds the <c>SL_A16_&lt;family&gt;</c> macros of <see cref="DiagnosticSwitches.AlignedLoads"/> (common.slang, #189) to SPIR-V and Metal
    /// compiles; CUDA C++ already reads <c>*(uint4*)p</c> as one 16-byte load. A family macro the caller set itself is kept.
    /// </summary>
    private static IReadOnlyDictionary<string, string> WithAlignedLoads(IReadOnlyDictionary<string, string> macros, ShaderTarget target)
    {
        if (DiagnosticSwitches.AlignedLoads is not { Count: > 0 } families || target is not (ShaderTarget.SpirV or ShaderTarget.Metal))
        {
            return macros;
        }

        var m = new Dictionary<string, string>(macros);
        foreach (var family in families)
        {
            m.TryAdd("SL_A16_" + family, "1");
        }

        return m;
    }

    /// <summary>
    /// Kernel macro that compiles a SPIR-V kernel for the Vulkan memory model: required by <c>loadCoherent</c> / <c>storeCoherent</c>, the
    /// accesses to data one workgroup of a launch writes and another one reads.
    /// </summary>
    internal const string VulkanMemoryModelMacro = "SL_VULKAN_MEMORY_MODEL";

    // codeTarget: the target of the finished code, target itself or the one a translator turns Slang's output into (HipCode adds
    // SL_TARGET_HIP, see TargetMacros).
    private byte[] CompileUncached(SlangGlobalSession gs, string name, string source, string entryPoint, ShaderTarget target, IReadOnlyDictionary<string, string> macros,
        ShaderTarget codeTarget)
    {
        try
        {
            // WGSL: the kernel and the library files it includes rewritten for emulated pointers (WgslSourceRewriter).
            string libraryDir = target == ShaderTarget.Wgsl ? _wgslLibraryDir.Value : _libraryDir;
            if (target == ShaderTarget.Wgsl)
            {
                source = WgslSourceRewriter.Rewrite(source);
            }

            IEnumerable<KeyValuePair<string, string>> targetMacros = target == ShaderTarget.Wgsl
                ? [.. TargetMacros(target), new KeyValuePair<string, string>("SL_WG_SLOTS", WgslBufferSlots.ToString(CultureInfo.InvariantCulture)),
                    new KeyValuePair<string, string>("SL_WAVE_LOGICAL", WgslLogicalSubgroups ? "1" : "0")]
                : codeTarget == ShaderTarget.HipCode ? [.. TargetMacros(target), .. TargetMacros(codeTarget)] : TargetMacros(target);
            IEnumerable<KeyValuePair<string, string>> kernelMacros = target == ShaderTarget.Wgsl
                ? macros.Select(kv => new KeyValuePair<string, string>(kv.Key, WgslSourceRewriter.RewriteLiterals(kv.Value)))
                : macros;
            using var session = new SlangKernelSession(gs, Format(target), Profile(target), libraryDir, [.. kernelMacros, .. targetMacros],
                target == ShaderTarget.SpirV && macros.ContainsKey(VulkanMemoryModelMacro) ? "vk_mem_model" : null,
                keepLocals: target == ShaderTarget.Metal && DiagnosticSwitches.MetalKeepsLocals);
            session.Link(Path.GetFileNameWithoutExtension(name) + "_" + entryPoint, Path.Combine(libraryDir, name), source, entryPoint);
            var code = session.GenerateCode();
            if (target is not ShaderTarget.Metal and not ShaderTarget.CudaSource and not ShaderTarget.Wgsl)
            {
                return code;
            }

            // MSL and CUDA C++ have no threadgroup-size attribute: the dispatch passes it, so the code carries the entry point's [numthreads]
            // in a header line.
            var threads = session.ThreadGroupSize();
            var header = Encoding.UTF8.GetBytes($"{MetalThreadsHeader}{threads.X} {threads.Y} {threads.Z}\n");
            return [.. header, .. code];
        }
        catch (KernelCompilationException e)
        {
            throw new KernelCompilationException($"{name}:{entryPoint}: {e.Message}\nmacros: {FormatMacros(macros)}");
        }
    }

    /// <summary>
    /// Macros naming the code generation target, for the kernels with target-specific forms: <c>SL_TARGET_CUDA</c> for CUDA C++ (the
    /// cooperative-matrix fragments of <c>cuda_mma.slang</c>), <c>SL_TARGET_METAL</c> for MSL (the IQ4 codebook lookup of
    /// <c>common.slang</c>, #1299). <c>SL_TARGET_HIP</c> for the HIP provider's code (<see cref="ShaderTarget.HipCode"/>), whose Slang
    /// output is CUDA C++ too (<c>SL_TARGET_CUDA</c> as well): the WMMA / MFMA forms of the fragments (<c>hip_wmma.slang</c>, #2076; <c>hip_mfma.slang</c>, #2392). The target is
    /// part of every cache key, so they are not.
    /// </summary>
    private static IEnumerable<KeyValuePair<string, string>> TargetMacros(ShaderTarget target) => target switch
    {
        ShaderTarget.CudaSource => [new KeyValuePair<string, string>("SL_TARGET_CUDA", "1")],
        ShaderTarget.Metal => [new KeyValuePair<string, string>("SL_TARGET_METAL", "1")],
        ShaderTarget.Wgsl => [new KeyValuePair<string, string>("SL_TARGET_WGSL", "1")],
        ShaderTarget.HipCode => [new KeyValuePair<string, string>("SL_TARGET_HIP", "1")],
        _ => [],
    };

    private static string FormatMacros(IReadOnlyDictionary<string, string> m) => string.Join(" ", m.Select(kv => $"{kv.Key}={kv.Value}"));

    private static SlangCompileTarget Format(ShaderTarget t) => t switch
    {
        ShaderTarget.SpirV => SlangCompileTarget.Spirv,
        ShaderTarget.CudaSource => SlangCompileTarget.CudaSource,
        ShaderTarget.Ptx => SlangCompileTarget.PTX,
        ShaderTarget.Metal => SlangCompileTarget.Metal,
        ShaderTarget.Wgsl => SlangCompileTarget.Wgsl,
        _ => throw new ArgumentOutOfRangeException(nameof(t)),
    };

    private static string Profile(ShaderTarget t) => t switch
    {
        ShaderTarget.SpirV => "spirv_1_6",
        ShaderTarget.CudaSource or ShaderTarget.Ptx => "sm_8_0",
        ShaderTarget.Metal => "metal",
        _ => "",
    };

    private bool HalfConversions(ShaderTarget target) => SpirvWithoutFloat16 && target == ShaderTarget.SpirV;

    private static string CacheKey(string sourceDigest, string entry, ShaderTarget target, IReadOnlyDictionary<string, string> macros, string? translatorId,
        bool halfConversions = false, int wgslSlots = 0, bool wgslLogical = false)
    {
        var sb = new StringBuilder();
        sb.Append(Version).Append('\n').Append(sourceDigest).Append('\n').Append(target).Append('\n').Append(entry).Append('\n');
        if (translatorId is not null)
        {
            sb.Append(translatorId).Append('\n');
        }

        if (halfConversions)
        {
            sb.Append("half-conversions-3\n");
        }

        if (target == ShaderTarget.Metal && DiagnosticSwitches.MetalKeepsLocals)
        {
            sb.Append("metal-keep-locals-1\n");
        }

        if (target == ShaderTarget.Wgsl)
        {
            sb.Append(WgslSourceRewriter.Version).Append(" slots=").Append(wgslSlots).Append(wgslLogical ? " logical" : "").Append('\n');
        }

        foreach (var kv in macros.OrderBy(k => k.Key, StringComparer.Ordinal))
        {
            sb.Append(kv.Key).Append('=').Append(kv.Value).Append(';');
        }

        return Convert.ToHexString(Sha256.HashData(Encoding.UTF8.GetBytes(sb.ToString())))[..32].ToLowerInvariant();
    }

    /// <summary>Does nothing: compiled kernels are plain data and the Slang session is process-wide.</summary>
    public void Dispose()
    {
    }
}
