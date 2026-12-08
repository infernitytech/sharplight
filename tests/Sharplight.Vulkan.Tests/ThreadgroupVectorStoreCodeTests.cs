using System.Text;
using System.Text.RegularExpressions;
using Sharplight.Shaders;

namespace Sharplight.Vulkan.Tests;

/// <summary>
/// #2175 / #2182: in the MSL Slang emits, stores of different components of one threadgroup vector from different threads
/// (<c>buf[i / 4][i % 4] = x</c> with neighbouring <c>i</c> across threads) lose writes on Apple GPUs (docs/notes/metal.md
/// "Threadgroup vectors"). Checked on the kernel sources and the Metal code without a device: every kernel that stores single
/// components of a <c>groupshared</c> vector is on a reviewed list with the reason it never compiles to MSL, and <c>gemm_wide</c>,
/// which does (<c>SHARPLIGHT_GEMM_WIDE=force</c>), keeps the vector type off its shared tiles there.
/// </summary>
public sealed class ThreadgroupVectorStoreCodeTests
{
    /// <summary>
    /// Kernel file and shared buffer of each reviewed component store. None of them reaches Metal: add an entry only with the gate
    /// that keeps the kernel off MSL (or when one thread stores all components of its own vector, which is fine).
    /// </summary>
    private static readonly string[] Reviewed =
    [
        "attention.slang feBuf",       // FE_REG: DeviceFeatures.MatrixMmaLayout (GraphLowerer.RegisterSoftmax)
        "conv_cl.slang sA",            // 16x16 f16 / bf16 fragments, no SmallFragments (GraphLowerer.ChooseConvChannelsLast)
        "conv_int8.slang sMem",        // SPIR-V with DeviceFeatures.MatrixInt8 (GraphLowerer.ConvInt8Vulkan)
        "wkv7_chunked.slang cS",       // 48 KB of shared memory, Apple GPUs have 32 (GraphLowerer.WkvChunkable)
    ];

    private const string Index = @"\[(?:[^\[\]]|\[[^\[\]]*\])*\]";

    [Fact]
    public void ComponentStoresIntoSharedVectorsAreReviewed()
    {
        var assembly = typeof(SlangCompiler).Assembly;
        var found = new SortedSet<string>(StringComparer.Ordinal);
        int kernels = 0;
        foreach (string resource in assembly.GetManifestResourceNames().Where(n => n.EndsWith(".slang", StringComparison.Ordinal)))
        {
            using var reader = new StreamReader(assembly.GetManifestResourceStream(resource)!, Encoding.UTF8);
            string file = resource["Sharplight.Kernels.".Length..];
            kernels++;
            foreach (string name in ComponentStores(reader.ReadToEnd()))
            {
                found.Add($"{file} {name}");
            }
        }

        Assert.True(kernels > 50, $"only {kernels} kernel sources found");
        Assert.Equal(Reviewed, found);
    }

    [Theory]
    [InlineData("0", "800ull")]    // f32 weights
    [InlineData("1", "400ull")]    // another format (load8 staging)
    public void WideGemmHasScalarTilesInMetal(string format, string rowBytes)
    {
        var macros = new Dictionary<string, string>
        {
            ["SG"] = "32", ["WFMT"] = format, ["K"] = "200", ["N"] = "520", ["X_STRIDE"] = "200", ["Y_STRIDE"] = "520", ["ROW_BYTES"] = rowBytes,
            ["GEMM_BM"] = "128", ["GEMM_SPLITK"] = "1", ["KERNEL_GEMM_WIDE"] = "1",
        };
        var compiler = new SlangCompiler();
        string metal = Encoding.UTF8.GetString(compiler.CompileLibrary("matmul.slang", "gemm_wide", ShaderTarget.Metal, macros, null, TestContext.Current.CancellationToken).Code);
        var tiles = Regex.Matches(metal, @"^\s*threadgroup\s+(?<type>\S.*?)\s+w[XW]_\d+;", RegexOptions.Multiline);
        Assert.Equal(2, tiles.Count);
        Assert.All(tiles, t => Assert.DoesNotContain("float4", t.Groups["type"].Value));
    }

    [Fact]
    public void TheScanFindsAStoreAcrossThreads()
    {
        const string Source = """
            groupshared float4 a[2][16];
            groupshared uint4 b[8];
            groupshared float c[8][4];
            void f(uint i, float4 v)
            {
                a[1][i / 4][i % 4] = v.x;
                b[i].y |= 1;
                a[0][i] = v;
                c[i][2] = v.x;
                if (a[1][i][0] == b[i][1]) { }
            }
            """;
        Assert.Equal(["a", "b"], ComponentStores(Source));
    }

    /// <summary>
    /// Names of the <c>groupshared</c> vector arrays of <paramref name="source"/> with a store of fewer than all components (one more
    /// index than the declaration has dimensions, or a swizzle). A name declared more than once (under different macros) counts when
    /// no declaration explains the store as one of a whole element.
    /// </summary>
    private static SortedSet<string> ComponentStores(string source)
    {
        var declarations = new Dictionary<string, List<(bool Vector, int Dimensions)>>(StringComparer.Ordinal);
        foreach (Match m in Regex.Matches(source, @"groupshared\s+(?<type>\w+)\s+(?<name>\w+)(?<dims>(?:\[[^\]]*\])*)"))
        {
            if (!declarations.TryGetValue(m.Groups["name"].Value, out var list))
            {
                declarations[m.Groups["name"].Value] = list = [];
            }

            list.Add((Regex.IsMatch(m.Groups["type"].Value, @"^(float|half|double|u?int(8|16|32|64)?(_t)?|uint|bool)[234]$"), m.Groups["dims"].Value.Count(c => c == '[')));
        }

        var found = new SortedSet<string>(StringComparer.Ordinal);
        foreach (var (name, forms) in declarations.Where(d => d.Value.Any(f => f.Vector)))
        {
            foreach (Match m in Regex.Matches(source, $@"\b{Regex.Escape(name)}(?<idx>(?:{Index})+)\s*(?<swizzle>\.[xyzwrgba]{{1,3}}\b)?\s*(?:[-+*/|&^]|<<|>>)?=(?!=)"))
            {
                int indices = Regex.Matches(m.Groups["idx"].Value, Index).Count;
                bool whole = !m.Groups["swizzle"].Success && forms.Any(f => f.Dimensions == indices);
                bool component = forms.Any(f => f.Vector && (f.Dimensions < indices || m.Groups["swizzle"].Success && f.Dimensions == indices));
                if (component && !whole)
                {
                    found.Add(name);
                }
            }
        }

        return found;
    }
}
