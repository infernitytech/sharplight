namespace Sharplight.Package;

/// <summary>Kinds of package sections (the <c>u32 kind</c> of a section table entry).</summary>
internal enum PackageSectionKind : uint
{
    /// <summary>DEFN: Sharplight IR graphs, states, properties, metadata.</summary>
    Definition = 1,
    /// <summary>WIDX: weight index (name, type, shape, offset, length).</summary>
    WeightIndex = 2,
    /// <summary>WDAT: weight bytes, 64 KiB aligned.</summary>
    WeightData = 3,
    /// <summary>
    /// KSET: kernel set of one device target in version 1 packages. No longer read (the kernels are recompiled): such sections are skipped
    /// like any unknown kind and dropped from the section table by the next rewrite (#1094). The number stays reserved.
    /// </summary>
    RetiredKernelSet = 4,
    /// <summary>ARTS: one artifact set (descriptor and entries), version 2.</summary>
    ArtifactSet = 5,
    /// <summary>DESC: the model description (<see cref="Models.ModelDescription"/>) as UTF-8 JSON; absent in LLM-only packages.</summary>
    Description = 6,
    /// <summary>ATCH: one attachment (<see cref="Models.ModelDefinition.Attachments"/>), named by the section name, 64 KiB aligned.</summary>
    Attachment = 7,
    /// <summary>WLAY: per weight, layout facts kernels may rely on (<see cref="Models.WeightInfo.ScaleRowBlock"/>); absent when none apply.</summary>
    WeightLayout = 8,
    /// <summary>
    /// WACT: per weight, the activation scheme of its quantization format (<see cref="Models.WeightInfo.Activations"/>); absent when no
    /// weight has one.
    /// </summary>
    WeightActivations = 9,
    /// <summary>
    /// WCBK: per weight with a codebook form (<see cref="Models.WeightInfo.Codebook"/>), the names of its codes, codebooks and scales; absent
    /// when no weight has one.
    /// </summary>
    WeightCodebooks = 10,
    /// <summary>
    /// BILD: what the definition was built from and with (<see cref="Models.ModelBuildRecord"/>), so a newer engine can rebuild its graphs;
    /// absent in packages written before it existed and for definitions built outside the architecture catalog.
    /// </summary>
    BuildRecord = 11,
}
