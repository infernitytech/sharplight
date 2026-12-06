namespace Sharplight.Hub.Catalog;

/// <summary>
/// A file set a variant needs besides its own files (a text encoder, VAE, vocoder, vision projector, second transformer...), built
/// into the same package as the auxiliary source of <see cref="Role"/>.
/// </summary>
public sealed record CatalogCompanion : CatalogFileSet
{
    /// <summary>
    /// The catalog-only role of tokenizer files a checkpoint ships without (#1907: LeRobot pi0 policies load PaliGemma's tokenizer from
    /// <c>google/paligemma-3b-pt-224</c> at run time). It is no auxiliary source an adapter takes, so such a companion goes
    /// <see cref="IntoVariantFolder"/> (or <see cref="BesideVariantFolder"/>), and its variants require <see cref="CatalogHostFeatures.Tokenizer"/>.
    /// </summary>
    public const string TokenizerRole = "tokenizer";

    /// <summary>
    /// The catalog-only role of further files the importer reads from the variant's folder and no other role describes (#1930: MiniVLA's
    /// VQ action decoder, <c>Stanford-ILIAD/pretrain_vq</c>'s <c>pretrain_vq+…/</c> folder, which openvla-mini publishes apart from its runs).
    /// Like <see cref="TokenizerRole"/> it is no auxiliary source: the companion goes <see cref="IntoVariantFolder"/> (or
    /// <see cref="BesideVariantFolder"/>) with its repository-relative paths, and its variants require <see cref="CatalogHostFeatures.Files"/>.
    /// </summary>
    public const string FilesRole = "files";

    /// <summary>The catalog-only roles (<see cref="TokenizerRole"/>, <see cref="FilesRole"/>): no auxiliary source, the files go into or beside the variant's folder.</summary>
    public static IReadOnlyList<string> FolderOnlyRoles { get; } = [TokenizerRole, FilesRole];

    /// <summary>Unique within the entry; variants refer to it.</summary>
    public required string Id { get; init; }

    /// <summary>The auxiliary role (<c>Sharplight.Vision.AuxiliaryRoles</c>: <c>text-encoder</c>, <c>vae</c>, <c>vocoder</c>, <c>mmproj</c>, ...), <see cref="TokenizerRole"/> or <see cref="FilesRole"/>.</summary>
    public required string Role { get; init; }

    /// <summary>
    /// Further roles the same files fill (a pipeline folder that serves as the text encoder and the VAE): downloaded once, passed in
    /// every role.
    /// </summary>
    public IReadOnlyList<string> AdditionalRoles { get; init; } = [];

    /// <summary><see cref="Role"/> followed by <see cref="AdditionalRoles"/>.</summary>
    public IEnumerable<string> AllRoles => [Role, .. AdditionalRoles];

    /// <summary>
    /// Whether the files go beside the variant's own files instead of being passed in <see cref="Role"/>: for a release whose files
    /// are split over repositories and whose importer expects them in one folder (SeedVR2 7B's DiT and VAE with the text embeddings of
    /// the 3B repository). <see cref="Role"/> still names what the files are (older hosts, which do not know this property, pass them
    /// in that role).
    /// </summary>
    public bool IntoVariantFolder { get; init; }

    /// <summary>
    /// Whether the files go into a folder beside the variant's own folder, named like the companion's repository (<c>deberta-v3-small</c>),
    /// instead of being passed in <see cref="Role"/>: for an importer that looks for a companion as a sibling folder, such as GLiNER's
    /// backbone tokenizer and configuration (the released GLiNER repositories have none). <see cref="Role"/> still names what the files
    /// are (older hosts, which do not know this property, pass them in that role).
    /// </summary>
    public bool BesideVariantFolder { get; init; }

    /// <summary>What the companion is, e.g. <c>T5-XXL encoder (Q8_0)</c>.</summary>
    public required string Label { get; init; }
}
