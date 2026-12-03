using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using SlangShaderSharp;

namespace Sharplight.Shaders;

/// <summary>
/// The Slang session of one kernel, from its source text to the code of one entry point. It calls Slang's COM interfaces directly and
/// releases everything in <see cref="Dispose"/>, on the thread that owns the global session (#432). SlangShaderSharp's wrappers release
/// native objects only in their finalizers: a kernel's session holds at least 4 MB the garbage collector does not see, would end on the
/// finalizer thread while the global session compiles the next kernel, and never ends at all after the package's span overload of
/// <c>CreateCompositeComponentType</c>, which keeps a reference to every component.
/// </summary>
internal sealed unsafe class SlangKernelSession : IDisposable
{
    // Slots of Slang's COM vtables (slang.h; IUnknown takes 0-2). COM interfaces only grow at their end.
    private const int GlobalCreateSession = 3;
    private const int SessionCreateComposite = 6;
    private const int SessionLoadModuleFromSourceString = 20;
    private const int ModuleFindEntryPointByName = 17;
    private const int ComponentGetLayout = 4;
    private const int ComponentGetEntryPointCode = 6;
    private const int ComponentLink = 10;
    private const int BlobGetBufferPointer = 3;
    private const int BlobGetBufferSize = 4;

    /// <summary>Everything to release, in the order it was created.</summary>
    private readonly Stack<nint> _owned = new();
    private readonly void* _session;
    private void* _linked;

    /// <summary>Opens a session for one target.</summary>
    /// <param name="globalSession">The calling worker's global session (<see cref="SlangWorkerPool.Session"/>).</param>
    /// <param name="format">Code format.</param>
    /// <param name="profile">Profile name (e.g. <c>spirv_1_6</c>).</param>
    /// <param name="searchPath">Folder <c>#include</c>s are resolved in.</param>
    /// <param name="macros">Preprocessor macros.</param>
    /// <param name="capability">A capability of the target beyond the profile's (e.g. <c>vk_mem_model</c>), or <see langword="null"/>.</param>
    /// <param name="keepLocals">Compile with standard debug information, so the generated source keeps every named local variable instead of
    /// folding its expression into the uses (see <see cref="DiagnosticSwitches.MetalKeepsLocals"/>).</param>
    /// <exception cref="KernelCompilationException">Slang does not open the session.</exception>
    public SlangKernelSession(SlangGlobalSession globalSession, SlangCompileTarget format, string profile, string searchPath, IReadOnlyCollection<KeyValuePair<string, string>> macros,
        string? capability = null, bool keepLocals = false)
    {
        var strings = new List<nint>();
        try
        {
            byte* path = Utf8(searchPath, strings);
            var macroDescs = stackalloc MacroDescription[macros.Count];
            int count = 0;
            foreach (var (name, value) in macros)
            {
                macroDescs[count++] = new MacroDescription { Name = Utf8(name, strings), Value = Utf8(value, strings) };
            }

            var options = stackalloc OptionEntry[3];
            uint optionCount = 0;
            // SPIR-V at optimization level 0 (#1112): Slang's own output, without spirv-opt, on every OS. Slang loads slang-glslang
            // (SPIRV-Tools) for spirv-opt at the default level: as slang-glslang.dll on Windows, which the SlangShaderSharp package has,
            // but as libslang-glslang-<version>.so / .dylib elsewhere, which it does not, so Windows alone optimized. Level 0 gives
            // Linux's and macOS's SPIR-V byte for byte and never loads the library (applications leave it out, buildTransitive/
            // Sharplight.Shaders.targets). Kernel cache keys do not hold the level: turning spirv-opt on must add it to them
            // (docs/notes/gpu-common.md "SPIR-V optimization").
            if (format == SlangCompileTarget.Spirv)
            {
                options[optionCount++] = new OptionEntry
                {
                    Name = CompilerOptionName.Optimization,
                    Value = new OptionValue { Kind = CompilerOptionValueKind.Int, IntValue0 = (int)SlangOptimizationLevel.None },
                };
            }

            if (capability is not null)
            {
                options[optionCount++] = new OptionEntry
                {
                    Name = CompilerOptionName.Capability,
                    Value = new OptionValue { Kind = CompilerOptionValueKind.String, StringValue0 = Utf8(capability, strings) },
                };
            }

            if (keepLocals)
            {
                options[optionCount++] = new OptionEntry
                {
                    Name = CompilerOptionName.DebugInformation,
                    Value = new OptionValue { Kind = CompilerOptionValueKind.Int, IntValue0 = (int)SlangDebugInfoLevel.Standard },
                };
            }

            var target = new TargetDescription
            {
                StructureSize = (nuint)sizeof(TargetDescription),
                Format = format,
                Profile = globalSession.FindProfile(profile),
                Flags = SlangTargetFlags.GenerateSpirvDirectly,
                CompilerOptions = optionCount == 0 ? null : options,
                CompilerOptionCount = optionCount,
            };
            var description = new SessionDescription
            {
                StructureSize = (nuint)sizeof(SessionDescription),
                Targets = &target,
                TargetCount = 1,
                MatrixLayout = SlangMatrixLayoutMode.RowMajor,
                SearchPaths = &path,
                SearchPathCount = 1,
                Macros = macroDescs,
                MacroCount = count,
            };
            void* global = globalSession.Pointer;
            void* session = null;
            int result = ((delegate* unmanaged[MemberFunction]<void*, SessionDescription*, void**, int>)Table(global)[GlobalCreateSession])(
                global, &description, &session);
            if (result < 0)
            {
                throw new KernelCompilationException($"Slang create session failed ({new SlangResult(result)}).");
            }

            _session = session;
            _owned.Push((nint)session);
        }
        finally
        {
            foreach (nint text in strings)
            {
                Marshal.FreeCoTaskMem(text);
            }
        }
    }

    /// <summary>Compiles the module and links its entry point.</summary>
    /// <param name="moduleName">Module name.</param>
    /// <param name="path">File path shown in diagnostics.</param>
    /// <param name="source">Slang source text.</param>
    /// <param name="entryPoint">Entry point.</param>
    /// <exception cref="KernelCompilationException">Slang rejects the kernel; the message holds its diagnostics.</exception>
    public void Link(string moduleName, string path, string source, string entryPoint)
    {
        var strings = new List<nint>();
        try
        {
            void* diagnostics = null;
            // The session owns the module.
            void* module = ((delegate* unmanaged[MemberFunction]<void*, byte*, byte*, byte*, void**, void*>)Table(_session)[SessionLoadModuleFromSourceString])(
                _session, Utf8(moduleName, strings), Utf8(path, strings), Utf8(source, strings), &diagnostics);
            string? messages = TakeText(diagnostics);
            if (module is null)
            {
                throw new KernelCompilationException("Slang failed to compile:\n" + messages);
            }

            void* entry = null;
            Check(((delegate* unmanaged[MemberFunction]<void*, byte*, void**, int>)Table(module)[ModuleFindEntryPointByName])(
                module, Utf8(entryPoint, strings), &entry), "find entry point", null, entry);

            void** components = stackalloc void*[2] { module, entry };
            void* composite = null;
            diagnostics = null;
            int result = ((delegate* unmanaged[MemberFunction]<void*, void**, nint, void**, void**, int>)Table(_session)[SessionCreateComposite])(
                _session, components, 2, &composite, &diagnostics);
            Check(result, "compose", diagnostics, composite);

            void* linked = null;
            diagnostics = null;
            result = ((delegate* unmanaged[MemberFunction]<void*, void**, void**, int>)Table(composite)[ComponentLink])(composite, &linked, &diagnostics);
            Check(result, "link", diagnostics, linked);
            _linked = linked;
        }
        finally
        {
            foreach (nint text in strings)
            {
                Marshal.FreeCoTaskMem(text);
            }
        }
    }

    /// <summary>Generates the code of the linked entry point.</summary>
    /// <exception cref="KernelCompilationException">Code generation fails.</exception>
    public byte[] GenerateCode()
    {
        void* code = null;
        void* diagnostics = null;
        int result = ((delegate* unmanaged[MemberFunction]<void*, nint, nint, void**, void**, int>)Table(_linked)[ComponentGetEntryPointCode])(_linked, 0, 0, &code, &diagnostics);
        Check(result, "codegen", diagnostics, code);
        return Content(code).ToArray();
    }

    /// <summary>The <c>[numthreads]</c> of the linked entry point.</summary>
    public (nuint X, nuint Y, nuint Z) ThreadGroupSize()
    {
        void* diagnostics = null;
        nint layout = ((delegate* unmanaged[MemberFunction]<void*, nint, void**, nint>)Table(_linked)[ComponentGetLayout])(_linked, 0, &diagnostics);
        string? messages = TakeText(diagnostics);
        if (layout == 0)
        {
            throw new KernelCompilationException("Slang layout failed: " + messages);
        }

        // SlangShaderSharp's reflection types are the native handle alone, without ownership (the component owns the layout).
        Span<nuint> threads = stackalloc nuint[3];
        Unsafe.BitCast<nint, ShaderReflection>(layout).GetEntryPointByIndex(0).GetComputeThreadGroupSize(threads);
        return (threads[0], threads[1], threads[2]);
    }

    /// <summary>Releases the session and everything compiled in it; on the thread that owns the global session.</summary>
    public void Dispose()
    {
        _linked = null;
        while (_owned.TryPop(out nint unknown))
        {
            Marshal.Release(unknown);
        }
    }

    /// <summary>Takes ownership of <paramref name="created"/> and of the diagnostics; throws when <paramref name="result"/> is a failure.</summary>
    private void Check(int result, string what, void* diagnostics, void* created)
    {
        if (created is not null)
        {
            _owned.Push((nint)created);
        }

        string? messages = TakeText(diagnostics);
        if (result < 0 || created is null)
        {
            throw new KernelCompilationException($"Slang {what} failed ({new SlangResult(result)}): {messages}");
        }
    }

    private static void** Table(void* unknown) => *(void***)unknown;

    private static ReadOnlySpan<byte> Content(void* blob)
    {
        void* data = ((delegate* unmanaged[MemberFunction]<void*, void*>)Table(blob)[BlobGetBufferPointer])(blob);
        nuint size = ((delegate* unmanaged[MemberFunction]<void*, nuint>)Table(blob)[BlobGetBufferSize])(blob);
        return new ReadOnlySpan<byte>(data, checked((int)size));
    }

    /// <summary>The text of a diagnostics blob, which is released; null without one.</summary>
    private static string? TakeText(void* blob)
    {
        if (blob is null)
        {
            return null;
        }

        string text = System.Text.Encoding.UTF8.GetString(Content(blob));
        Marshal.Release((nint)blob);
        return text;
    }

    private static byte* Utf8(string text, List<nint> strings)
    {
        nint copy = Marshal.StringToCoTaskMemUTF8(text);
        strings.Add(copy);
        return (byte*)copy;
    }

    /// <summary>slang::PreprocessorMacroDesc.</summary>
    private struct MacroDescription
    {
        public byte* Name;
        public byte* Value;
    }

    /// <summary>slang::CompilerOptionEntry.</summary>
    private struct OptionEntry
    {
        public CompilerOptionName Name;
        public OptionValue Value;
    }

    /// <summary>slang::CompilerOptionValue.</summary>
    private struct OptionValue
    {
        public CompilerOptionValueKind Kind;
        public int IntValue0;
#pragma warning disable CS0649 // part of the native layout; no option set here uses the second value pair
        public int IntValue1;
        public byte* StringValue0;
        public byte* StringValue1;
#pragma warning restore CS0649
    }

    /// <summary>slang::TargetDesc.</summary>
    private struct TargetDescription
    {
        public nuint StructureSize;
        public SlangCompileTarget Format;
        public SlangProfileID Profile;
        public SlangTargetFlags Flags;
        public SlangFloatingPointMode FloatingPointMode;
        public SlangLineDirectiveMode LineDirectiveMode;
        public byte ForceGlslScalarBufferLayout;
        public void* CompilerOptions;
        public uint CompilerOptionCount;
    }

    /// <summary>slang::SessionDesc.</summary>
    private struct SessionDescription
    {
        public nuint StructureSize;
        public TargetDescription* Targets;
        public nint TargetCount;
        public SessionFlags Flags;
        public SlangMatrixLayoutMode MatrixLayout;
        public byte** SearchPaths;
        public nint SearchPathCount;
        public MacroDescription* Macros;
        public nint MacroCount;
        public nint FileSystem;
        public byte EnableEffectAnnotations;
        public byte AllowGlslSyntax;
        public void* CompilerOptions;
        public uint CompilerOptionCount;
        public byte SkipSpirvValidation;
    }
}
