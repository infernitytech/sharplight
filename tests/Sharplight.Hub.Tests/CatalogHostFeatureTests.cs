using Sharplight.CatalogTool;
using Sharplight.Hub.Catalog;

namespace Sharplight.Hub.Tests;

/// <summary>
/// <see cref="CatalogVariant.Requires"/> (#1902): variants name the host features installing them needs; hosts without one list the variant
/// as needing a newer version, and hosts older than the property get a legacy copy without such variants.
/// </summary>
public sealed class CatalogHostFeatureTests
{
    private static readonly CatalogFileJoin s_join = new() { Into = "model.pt", Parts = ["model.pt.part0", "model.pt.part1"] };

    private static CatalogVariant Split(string id = "bf16-pytorch") => CatalogSamples.Variant(id) with
    {
        Label = "BF16 PyTorch", Format = "pytorch", Primary = "", Files = [CatalogSamples.File("model.pt.part0"), CatalogSamples.File("model.pt.part1")],
        Join = [s_join], Requires = [CatalogHostFeatures.Join],
    };

    [Fact]
    public void ValidatorDemandsTheFeaturesAVariantUses_AndAllowsUnknownOnes()
    {
        Assert.Empty(CatalogValidator.Validate(CatalogSamples.Catalog(CatalogSamples.Entry("ok", Split()))));
        // A catalog naming a feature of a later host still validates here: the variant is only not installable.
        Assert.Empty(CatalogValidator.Validate(CatalogSamples.Catalog(CatalogSamples.Entry("future", CatalogSamples.Variant() with { Requires = ["future-feature"] }))));

        Assert.Contains(CatalogValidator.Validate(CatalogSamples.Catalog(CatalogSamples.Entry("missing", Split() with { Requires = null }))),
            problem => problem.Contains("uses the host feature 'join' but does not list it", StringComparison.Ordinal));
        Assert.Contains(CatalogValidator.Validate(CatalogSamples.Catalog(CatalogSamples.Entry("empty", CatalogSamples.Variant() with { Requires = [] }))),
            problem => problem.Contains("requires must be omitted", StringComparison.Ordinal));
        Assert.Contains(CatalogValidator.Validate(CatalogSamples.Catalog(CatalogSamples.Entry("twice", Split() with { Requires = ["join", "join"] }))),
            problem => problem.Contains("requires must be omitted", StringComparison.Ordinal));
    }

    [Fact]
    public void AKindNewToTheEngineIsRequiredOnItsVariants_AndLeftOutOfTheLegacyCopy()
    {
        // #2882: hosts on an engine before #2872 cannot convert a spoken-language identifier, so its variants require the kind's feature.
        var variant = CatalogSamples.Variant() with { Requires = [CatalogHostFeatures.SpokenLanguageIdentification] };
        var entry = CatalogSamples.Entry("language-id", variant) with { Kind = "spoken-language-identification" };

        Assert.Equal([CatalogHostFeatures.SpokenLanguageIdentification], CatalogHostFeatures.UsedBy(entry, entry.Variants[0]));
        Assert.Empty(CatalogHostFeatures.Missing(variant.Requires));
        Assert.Empty(CatalogValidator.Validate(CatalogSamples.Catalog(entry)));
        Assert.Contains(CatalogValidator.Validate(CatalogSamples.Catalog(entry with { Variants = [variant with { Requires = null }] })),
            problem => problem.Contains("'spoken-language-identification' but does not list it", StringComparison.Ordinal));
        Assert.DoesNotContain(CatalogSamples.Catalog(entry).ForLegacyHosts().Entries, legacy => legacy.Variants.Count > 0);
    }

    [Fact]
    public void ACompanionsJoinIsRequiredOnTheVariant()
    {
        var companion = new CatalogCompanion
        {
            Id = "vae", Role = "vae", Label = "VAE", Repository = "owner/Vae", Revision = CatalogSamples.Commit, Primary = "model.pt",
            Files = [CatalogSamples.File("model.pt.part0"), CatalogSamples.File("model.pt.part1")], Join = [s_join],
        };
        var entry = CatalogSamples.Entry("companion", CatalogSamples.Variant(companions: "vae")) with { Companions = [companion] };

        Assert.Equal([CatalogHostFeatures.Join], CatalogHostFeatures.UsedBy(entry, entry.Variants[0]));
        Assert.Contains(CatalogValidator.Validate(CatalogSamples.Catalog(entry)), problem => problem.Contains("'join' but does not list it", StringComparison.Ordinal));
    }

    [Fact]
    public void TokenizerCompanionIsRequiredOnTheVariant_AndGoesIntoAFolder()
    {
        var tokenizer = new CatalogCompanion
        {
            Id = "tokenizer", Role = CatalogCompanion.TokenizerRole, Label = "Tokenizer", Repository = "owner/Tokenizer", Revision = CatalogSamples.Commit,
            Primary = "tokenizer.json", Files = [CatalogSamples.File("tokenizer.json")], IntoVariantFolder = true,
        };
        var variant = CatalogSamples.Variant(companions: "tokenizer") with { Requires = [CatalogHostFeatures.Tokenizer] };
        var entry = CatalogSamples.Entry("policy", variant) with { Companions = [tokenizer] };

        Assert.Equal([CatalogHostFeatures.Tokenizer], CatalogHostFeatures.UsedBy(entry, entry.Variants[0]));
        Assert.Empty(CatalogValidator.Validate(CatalogSamples.Catalog(entry)));
        Assert.Contains(CatalogValidator.Validate(CatalogSamples.Catalog(entry with { Variants = [variant with { Requires = null }] })),
            problem => problem.Contains("'tokenizer' but does not list it", StringComparison.Ordinal));
        Assert.Contains(CatalogValidator.Validate(CatalogSamples.Catalog(entry with { Companions = [tokenizer with { IntoVariantFolder = false }] })),
            problem => problem.Contains("needs intoVariantFolder or besideVariantFolder", StringComparison.Ordinal));

        // Hosts older than the role get the legacy copy, without the variant and its companion.
        Assert.DoesNotContain(CatalogSamples.Catalog(entry).ForLegacyHosts().Entries, legacy => legacy.Variants.Count > 0 || legacy.Companions.Count > 0);
    }

    [Fact]
    public void FilesCompanionIsRequiredOnTheVariant_AndGoesIntoAFolder()
    {
        // MiniVLA's VQ action decoder (#1930): a second catalog-only companion beside the tokenizer, with repository-relative paths.
        var tokenizer = new CatalogCompanion
        {
            Id = "tokenizer", Role = CatalogCompanion.TokenizerRole, Label = "Tokenizer", Repository = "owner/Tokenizer", Revision = CatalogSamples.Commit,
            Primary = "tokenizer.json", Files = [CatalogSamples.File("tokenizer.json")], IntoVariantFolder = true,
        };
        var vq = new CatalogCompanion
        {
            Id = "vq", Role = CatalogCompanion.FilesRole, Label = "VQ-VAE", Repository = "owner/Vq", Revision = CatalogSamples.Commit,
            Primary = "", Files = [CatalogSamples.File("vq+libero/config.json"), CatalogSamples.File("vq+libero/checkpoints/model.pt")], IntoVariantFolder = true,
        };
        var variant = CatalogSamples.Variant(companions: ["tokenizer", "vq"]) with { Requires = [CatalogHostFeatures.Tokenizer, CatalogHostFeatures.Files] };
        var entry = CatalogSamples.Entry("policy", variant) with { Companions = [tokenizer, vq] };

        Assert.Contains(CatalogHostFeatures.Files, CatalogHostFeatures.Supported);
        Assert.Equal([CatalogHostFeatures.Tokenizer, CatalogHostFeatures.Files], CatalogHostFeatures.UsedBy(entry, entry.Variants[0]));
        Assert.Empty(CatalogValidator.Validate(CatalogSamples.Catalog(entry)));
        Assert.Contains(CatalogValidator.Validate(CatalogSamples.Catalog(entry with { Variants = [variant with { Requires = [CatalogHostFeatures.Tokenizer] }] })),
            problem => problem.Contains("'files' but does not list it", StringComparison.Ordinal));
        Assert.Contains(CatalogValidator.Validate(CatalogSamples.Catalog(entry with { Companions = [tokenizer, vq with { IntoVariantFolder = false }] })),
            problem => problem.Contains("a files companion is no auxiliary source", StringComparison.Ordinal));

        // Folder-only companions fill no auxiliary role, so two of the same role are no "role filled twice".
        var twoTokenizers = entry with
        {
            Variants = [variant with { Requires = [CatalogHostFeatures.Tokenizer] }],
            Companions = [tokenizer, vq with { Role = CatalogCompanion.TokenizerRole }],
        };
        Assert.Empty(CatalogValidator.Validate(CatalogSamples.Catalog(twoTokenizers)));

        // Hosts older than the role get the legacy copy, without the variant and its companions.
        Assert.DoesNotContain(CatalogSamples.Catalog(entry).ForLegacyHosts().Entries, legacy => legacy.Variants.Count > 0 || legacy.Companions.Count > 0);
    }

    [Fact]
    public void RoleOfALaterHost_IsAcceptedOnlyWhenItsVariantsNeedThatHost()
    {
        var companion = new CatalogCompanion
        {
            Id = "future", Role = "future-role", Label = "Future", Repository = "owner/Future", Revision = CatalogSamples.Commit,
            Primary = "model.bin", Files = [CatalogSamples.File("model.bin")],
        };
        var entry = CatalogSamples.Entry("later", CatalogSamples.Variant(companions: "future") with { Requires = ["future-feature"] }) with { Companions = [companion] };

        Assert.Empty(CatalogValidator.Validate(CatalogSamples.Catalog(entry)));
        Assert.Contains(CatalogValidator.Validate(CatalogSamples.Catalog(entry with { Variants = [entry.Variants[0] with { Requires = null }] })),
            problem => problem.Contains("unknown role 'future-role'", StringComparison.Ordinal));
    }

    [Fact]
    public void UnknownFeaturesMakeAVariantUnsupported()
    {
        var known = Split();
        var future = CatalogSamples.Variant("q4") with { Label = "Q4", Requires = ["future-feature", CatalogHostFeatures.Join] };
        var entry = CatalogSamples.Entry("mixed", known, future);

        Assert.True(CatalogSamples.Variant().IsSupported);
        Assert.True(known.IsSupported);
        Assert.False(future.IsSupported);
        Assert.Empty(CatalogInstallPlan.For(entry, known).MissingFeatures);
        Assert.Equal(["future-feature"], CatalogInstallPlan.For(entry, future).MissingFeatures);
        Assert.True(entry.IsInstallable);
    }

    [Fact]
    public void RequiresRoundTrips_AndIsNotWrittenWhenAbsent()
    {
        var catalog = CatalogSamples.Catalog(CatalogSamples.Entry("plain"), CatalogSamples.Entry("split", Split()));
        var json = VerifiedCatalogSerializer.Serialize(catalog);

        Assert.Equal(1, json.Split("\"requires\"").Length - 1);
        var read = VerifiedCatalogSerializer.Parse(json);
        Assert.Null(read.Entries[0].Variants[0].Requires);
        Assert.Equal([CatalogHostFeatures.Join], read.Entries[1].Variants[0].Requires);
    }

    [Fact]
    public void LegacyCopyLeavesOutVariantsThatRequireFeatures_AndTheirOwnCompanions()
    {
        static CatalogCompanion Companion(string id) => new()
        {
            Id = id, Role = id == "vae" ? "vae" : "text-encoder", Label = id, Repository = "owner/" + id, Revision = CatalogSamples.Commit, Primary = "x.gguf",
            Files = [CatalogSamples.File("x.gguf")],
        };
        var plain = CatalogSamples.Variant("q8-0-gguf", CatalogSamples.Commit, "vae");
        var split = Split() with { Companions = ["vae", "text-encoder"] };
        var mixed = CatalogSamples.Entry("mixed", plain, split) with { Companions = [Companion("vae"), Companion("text-encoder")] };
        var only = CatalogSamples.Entry("only-split", Split());
        var catalog = CatalogSamples.Catalog(CatalogSamples.Entry("plain"), mixed, only);
        Assert.Empty(CatalogValidator.Validate(catalog));

        var legacy = catalog.ForLegacyHosts();

        Assert.Same(catalog.Entries[0], legacy.Entries[0]);
        Assert.Equal(["q8-0-gguf"], legacy.Entries[1].Variants.Select(variant => variant.Id));
        Assert.Equal(["vae"], legacy.Entries[1].Companions.Select(companion => companion.Id));
        Assert.Empty(legacy.Entries[2].Variants);
        Assert.False(legacy.Entries[2].IsInstallable);
        Assert.Empty(CatalogValidator.Validate(legacy));
        Assert.DoesNotContain("\"requires\"", VerifiedCatalogSerializer.Serialize(legacy), StringComparison.Ordinal);
    }

    [Fact]
    public void CommittedCatalogsLegacyCopyHasNoJoinsAndValidates()
    {
        var catalog = VerifiedCatalogSerializer.Parse(File.ReadAllText(Path.Combine(CatalogPaths.FindRepositoryRoot(AppContext.BaseDirectory), CatalogPaths.Catalog)));
        var legacy = catalog.ForLegacyHosts();

        Assert.Empty(CatalogValidator.Validate(legacy));
        Assert.Equal(catalog.Entries.Select(entry => entry.Id), legacy.Entries.Select(entry => entry.Id));
        Assert.All(legacy.Entries.SelectMany(entry => entry.Variants), variant => Assert.Null(variant.Requires));
        Assert.All(legacy.Entries.SelectMany(entry => entry.Variants.Cast<CatalogFileSet>().Concat(entry.Companions)), set => Assert.Null(set.Join));
        Assert.False(legacy.Find("evo2-40b")!.IsInstallable);
    }
}
