using System.Globalization;
using System.Text.RegularExpressions;
using Sharplight.Models;
using Sharplight.Vision;

namespace Sharplight.Hub.Catalog;

/// <summary>Checks a <see cref="VerifiedCatalog"/> for consistency without the network (docs/verified-catalog.md, "Rules").</summary>
public static partial class CatalogValidator
{
    /// <summary>The task kinds an entry may have.</summary>
    public static IReadOnlyList<string> Kinds { get; } =
    [
        ModelKinds.TextGeneration, ModelKinds.SpeechRecognition, ModelKinds.SpeechSynthesis, ModelKinds.SpeechToSpeech, ModelKinds.ImageGeneration, ModelKinds.VideoGeneration, ModelKinds.VideoEnhancement,
        ModelKinds.ImageClassification, ModelKinds.ImageEmbedding, ModelKinds.ObjectDetection, ModelKinds.ImageSegmentation,
        ModelKinds.SemanticSegmentation, ModelKinds.DepthEstimation, ModelKinds.Ocr, ModelKinds.ImageUpscaling, ModelKinds.AudioCodec,
        ModelKinds.VoiceActivity, ModelKinds.SpokenLanguageIdentification, ModelKinds.AudioSeparation, ModelKinds.AudioEmbedding, ModelKinds.MusicGeneration, ModelKinds.AudioGeneration, ModelKinds.TimeSeriesForecasting, ModelKinds.RobotAction, EmbeddingsKind, RerankerKind,
        ModelKinds.TextClassification, ModelKinds.ZeroShotClassification, ModelKinds.TokenClassification, ModelKinds.EntityExtraction, ModelKinds.ThreeDGeneration,
        ModelKinds.MultiVectorEmbedding, ModelKinds.BioSequence, ModelKinds.ProteinStructure,
    ];

    /// <summary>The companion roles.</summary>
    public static IReadOnlyList<string> Roles { get; } =
    [
        AuxiliaryRoles.Mmproj, AuxiliaryRoles.Draft, AuxiliaryRoles.Vocoder, AuxiliaryRoles.TextEncoder, AuxiliaryRoles.SecondTextEncoder,
        AuxiliaryRoles.ThirdTextEncoder, AuxiliaryRoles.Vae, AuxiliaryRoles.Lora, AuxiliaryRoles.SecondTransformer, AuxiliaryRoles.ImageEncoder,
        AuxiliaryRoles.TinyVae, AuxiliaryRoles.ControlNet, AuxiliaryRoles.TextRecognizer, AuxiliaryRoles.Audio, AuxiliaryRoles.TextLineOrientation,
        AuxiliaryRoles.AudioVae,
        CatalogCompanion.TokenizerRole, CatalogCompanion.FilesRole,
    ];

    /// <summary>The kind of text embedding models (not a <see cref="ModelKinds"/> value).</summary>
    public const string EmbeddingsKind = "embeddings";

    /// <summary>The kind of reranking models, cross-encoders and decoder rerankers (not a <see cref="ModelKinds"/> value).</summary>
    public const string RerankerKind = "reranker";

    /// <summary>The longest <see cref="CatalogEntry.LicenseNotice"/>: it is shown as a callout, not a licence text.</summary>
    public const int MaxLicenseNoticeLength = 600;

    /// <summary>Every problem found; empty when the catalog is consistent.</summary>
    /// <param name="catalog">The catalog to check.</param>
    public static IReadOnlyList<string> Validate(VerifiedCatalog catalog)
    {
        ArgumentNullException.ThrowIfNull(catalog);
        var problems = new List<string>();
        if (catalog.SchemaVersion != VerifiedCatalog.CurrentSchemaVersion)
        {
            problems.Add($"schemaVersion {catalog.SchemaVersion} is not {VerifiedCatalog.CurrentSchemaVersion}");
        }

        if (!IsDate(catalog.Updated))
        {
            problems.Add($"updated '{catalog.Updated}' is not a yyyy-MM-dd date");
        }

        var ids = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (var entry in catalog.Entries)
        {
            if (!ids.Add(entry.Id))
            {
                problems.Add($"entry id {entry.Id} is used twice");
            }

            ValidateEntry(entry, problems);
        }

        return problems;
    }

    private static void ValidateEntry(CatalogEntry entry, List<string> problems)
    {
        void Problem(string text) => problems.Add($"{entry.Id}: {text}");
        if (!IdPattern().IsMatch(entry.Id))
        {
            Problem("the id must be lower-case letters, digits, '.' and '-'");
        }

        if (string.IsNullOrWhiteSpace(entry.Name))
        {
            Problem("the name is empty");
        }

        if (entry.LicenseNotice is { } licenseNotice && (string.IsNullOrWhiteSpace(licenseNotice) || licenseNotice.Length > MaxLicenseNoticeLength))
        {
            Problem($"licenseNotice must be one to {MaxLicenseNoticeLength} characters");
        }

        if (CatalogLicenses.NeedsNotice(entry.License) && string.IsNullOrWhiteSpace(entry.LicenseNotice))
        {
            Problem($"the license '{entry.License}' is not permissive: add a licenseNotice");
        }

        if (!Kinds.Contains(entry.Kind))
        {
            Problem($"unknown kind '{entry.Kind}'");
        }

        if (entry.Verification.Date.Length > 0 && !IsDate(entry.Verification.Date))
        {
            Problem($"verification date '{entry.Verification.Date}' is not yyyy-MM-dd");
        }

        if (entry.IsInstallable && (entry.Verification.Date.Length == 0 || entry.Verification.Summary.Length == 0 || entry.Verification.Providers.Count == 0))
        {
            Problem("an installable entry needs a verification summary, providers and date");
        }

        if (entry.Variants.Count(variant => variant.Recommended) > 1)
        {
            Problem("more than one variant is recommended");
        }

        // Roles of the companions passed as auxiliary sources; files that go into or beside the variant's folder (two tokenizers of pi0-FAST, #1906) fill no role.
        var roles = entry.Variants.Select(variant => variant.Companions.SelectMany(id => entry.Companions.Where(companion => companion.Id == id))
            .Where(companion => !companion.IntoVariantFolder && !companion.BesideVariantFolder).SelectMany(companion => companion.AllRoles).ToList());
        if (roles.Any(list => list.Count != list.Distinct().Count()))
        {
            Problem("a variant fills a companion role twice");
        }

        var variantIds = new HashSet<string>(StringComparer.Ordinal);
        var variantLabels = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var companionIds = entry.Companions.Select(companion => companion.Id).ToHashSet(StringComparer.Ordinal);
        foreach (var variant in entry.Variants)
        {
            if (!variantIds.Add(variant.Id) || !IdPattern().IsMatch(variant.Id))
            {
                Problem($"variant id '{variant.Id}' is invalid or used twice");
            }

            if (!ModelFormats.All.Contains(variant.Format))
            {
                Problem($"variant {variant.Id}: unknown format '{variant.Format}'");
            }

            if (string.IsNullOrWhiteSpace(variant.Label))
            {
                Problem($"variant {variant.Id}: the label is empty");
            }
            else if (!variantLabels.Add(variant.Label))
            {
                // Studio lists the variants by label: two with one label cannot be told apart.
                Problem($"variant {variant.Id}: the label '{variant.Label}' is used twice");
            }

            foreach (var id in variant.Companions.Where(id => !companionIds.Contains(id)))
            {
                Problem($"variant {variant.Id}: unknown companion '{id}'");
            }

            ValidateFiles($"variant {variant.Id}", variant, Problem);
            // Unknown feature names are no problem: a newer catalog may name features this host does not have (it shows the variant as
            // needing a newer version). Features the variant uses must be listed, so that hosts without them do not offer it.
            foreach (var feature in CatalogHostFeatures.UsedBy(entry, variant).Where(feature => !(variant.Requires ?? []).Contains(feature, StringComparer.Ordinal)))
            {
                Problem($"variant {variant.Id}: uses the host feature '{feature}' but does not list it in requires");
            }

            if (variant.Requires is { } requires && (requires.Count == 0 || requires.Count != requires.Distinct(StringComparer.Ordinal).Count() || requires.Any(string.IsNullOrWhiteSpace)))
            {
                Problem($"variant {variant.Id}: requires must be omitted or list distinct, non-empty feature names");
            }

            if (variant.Level is { } level && (level is not (CatalogLevel.Verified or CatalogLevel.Partial) || level < entry.Level))
            {
                Problem($"variant {variant.Id}: level {level} must be verified or partial and not above the entry's level {entry.Level}");
            }

            if (variant.Level == CatalogLevel.Partial && entry.Level != CatalogLevel.Partial && string.IsNullOrWhiteSpace(variant.Verification))
            {
                Problem($"variant {variant.Id}: a partial variant of a verified entry needs a verification note (what was and was not checked)");
            }

            if (variant.Quality is { } quality && !CatalogQualityTiers.All.Contains(quality, StringComparer.Ordinal))
            {
                Problem($"variant {variant.Id}: unknown quality '{quality}' ({string.Join(", ", CatalogQualityTiers.All)})");
            }
        }

        if (companionIds.Count != entry.Companions.Count)
        {
            Problem("companion ids must be distinct");
        }

        foreach (var companion in entry.Companions)
        {
            // A role of a later host is no problem when every variant using the companion requires a feature this host lacks: such variants
            // are listed as needing a newer version and never installed here, so a new role does not make this host reject the catalog.
            bool laterHostOnly = entry.Variants.Where(variant => variant.Companions.Contains(companion.Id)).ToList() is { Count: > 0 } users
                && users.All(variant => CatalogHostFeatures.Missing(variant.Requires).Count > 0);
            foreach (var role in companion.AllRoles.Where(role => !Roles.Contains(role) && !laterHostOnly))
            {
                Problem($"companion {companion.Id}: unknown role '{role}'");
            }

            foreach (var role in companion.AllRoles.Intersect(CatalogCompanion.FolderOnlyRoles).Where(_ => !companion.IntoVariantFolder && !companion.BesideVariantFolder))
            {
                Problem($"companion {companion.Id}: a {role} companion is no auxiliary source; it needs intoVariantFolder or besideVariantFolder");
            }

            if (!entry.Variants.Any(variant => variant.Companions.Contains(companion.Id)))
            {
                Problem($"companion {companion.Id} is not used by any variant");
            }

            ValidateFiles($"companion {companion.Id}", companion, Problem);
            if (companion.IntoVariantFolder && companion.BesideVariantFolder)
            {
                Problem($"companion {companion.Id}: intoVariantFolder and besideVariantFolder exclude each other");
            }

            foreach (var variant in entry.Variants.Where(variant => companion.BesideVariantFolder && variant.Companions.Contains(companion.Id)))
            {
                if (string.Equals(RepoPath.Name(companion.Repository), RepoPath.Name(variant.Repository), StringComparison.OrdinalIgnoreCase))
                {
                    Problem($"companion {companion.Id}: its folder beside variant {variant.Id} would have the variant folder's name");
                }
            }

            foreach (var variant in entry.Variants.Where(variant => companion.IntoVariantFolder && variant.Companions.Contains(companion.Id)))
            {
                foreach (var file in companion.Files.Where(file => variant.Files.Any(own => string.Equals(own.Path, file.Path, StringComparison.OrdinalIgnoreCase))))
                {
                    Problem($"companion {companion.Id}: '{file.Path}' goes into the folder of variant {variant.Id}, which has a file of that name");
                }
            }
        }
    }

    private static void ValidateFiles(string what, CatalogFileSet set, Action<string> problem)
    {
        if (!RepositoryPattern().IsMatch(set.Repository))
        {
            problem($"{what}: '{set.Repository}' is not a repository id");
        }

        if (!CommitPattern().IsMatch(set.Revision))
        {
            problem($"{what}: revision '{set.Revision}' is not a 40-digit lower-case commit");
        }

        if (set.Files.Count == 0)
        {
            problem($"{what}: no files");
            return;
        }

        var paths = new HashSet<string>(StringComparer.Ordinal);
        foreach (var file in set.Files)
        {
            if (!paths.Add(file.Path) || file.Path.Length == 0 || file.Path.StartsWith('/') || file.Path.Contains("..", StringComparison.Ordinal))
            {
                problem($"{what}: file path '{file.Path}' is invalid or listed twice");
            }

            if (file.Size <= 0)
            {
                problem($"{what}: {file.Path} has no size");
            }

            bool hasSha = file.Sha256 is { } sha && Sha256Pattern().IsMatch(sha);
            bool hasOid = file.GitOid is { } oid && CommitPattern().IsMatch(oid);
            if (!hasSha && !hasOid)
            {
                problem($"{what}: {file.Path} needs a sha256 (LFS) or a git oid");
            }
        }

        var joined = new HashSet<string>(StringComparer.Ordinal);
        foreach (var join in set.Join ?? [])
        {
            if (join.Into.Length == 0 || join.Into.StartsWith('/') || join.Into.Contains("..", StringComparison.Ordinal) || paths.Contains(join.Into) || !joined.Add(join.Into))
            {
                problem($"{what}: join target '{join.Into}' is invalid, a listed file or joined twice");
            }

            if (join.Parts.Count < 2)
            {
                problem($"{what}: join '{join.Into}' needs at least two parts");
            }

            foreach (var part in join.Parts.Where(part => !paths.Contains(part) || !joined.Add(part)))
            {
                problem($"{what}: join '{join.Into}': part '{part}' is not a listed file or is joined twice");
            }
        }

        bool primaryKnown = set.Primary.Length == 0 || paths.Contains(set.Primary) || paths.Any(path => path.StartsWith(set.Primary + "/", StringComparison.Ordinal))
            || (set.Join ?? []).Any(join => join.Into == set.Primary);
        if ((set.Join ?? []).Any(join => join.Parts.Contains(set.Primary, StringComparer.Ordinal)))
        {
            problem($"{what}: primary '{set.Primary}' is a part that is joined (name the join target)");
        }
        if (!primaryKnown)
        {
            problem($"{what}: primary '{set.Primary}' is neither a listed file nor a directory of one");
        }
    }

    private static bool IsDate(string text) => DateOnly.TryParseExact(text, "yyyy-MM-dd", CultureInfo.InvariantCulture, DateTimeStyles.None, out _);

    [GeneratedRegex(@"^[a-z0-9][a-z0-9.-]*$")]
    private static partial Regex IdPattern();

    [GeneratedRegex(@"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")]
    private static partial Regex RepositoryPattern();

    [GeneratedRegex(@"^[0-9a-f]{40}$")]
    private static partial Regex CommitPattern();

    [GeneratedRegex(@"^[0-9a-f]{64}$")]
    private static partial Regex Sha256Pattern();
}
