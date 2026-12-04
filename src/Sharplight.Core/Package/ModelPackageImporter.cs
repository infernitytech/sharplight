using Sharplight.Models;

namespace Sharplight.Package;

/// <summary>Opens <c>.slm</c> packages for the <see cref="ModelLoader"/> (registered with <c>services.AddPackageImporter()</c>).</summary>
public sealed class ModelPackageImporter : IModelImporter
{
    /// <summary>The roles of separate models a package is paired with by name (<see cref="PairedPackagePath"/>): a chat model's own voice.</summary>
    private static readonly string[] PairedRoles = [Vision.AuxiliaryRoles.SpeechGenerator, Vision.AuxiliaryRoles.SpeechDecoder];

    /// <inheritdoc/>
    public string Format => ModelFormats.Slm;

    /// <inheritdoc/>
    public bool CanOpen(string path) => ModelPackage.IsPackage(path);

    /// <inheritdoc/>
    public ModelSource Open(string path)
    {
        var file = new PackageFile(path);
        try
        {
            return new ModelSource
            {
                Format = Format,
                Architecture = file.Definition.Architecture,
                Metadata = file.Definition.SourceMetadata,
                Weights = file.Weights,
                Definition = file.Definition,
                OwnedResources = [file],
                Path = path,
                Artifacts = file,
            };
        }
        catch
        {
            file.Dispose();
            throw;
        }
    }

    /// <summary>
    /// The package of the separate model with <paramref name="role"/> that belongs to the package at <paramref name="packagePath"/> (#1503):
    /// <c>&lt;folder&gt;/&lt;name&gt;.&lt;role&gt;.slm</c> beside <c>&lt;folder&gt;/&lt;name&gt;.slm</c>, e.g. <c>omni.speech-generator.slm</c> and
    /// <c>omni.speech-decoder.slm</c> for <c>omni.slm</c>.
    /// </summary>
    /// <param name="packagePath">The primary package.</param>
    /// <param name="role">The paired model's role (<see cref="Vision.AuxiliaryRoles.SpeechGenerator"/>, <see cref="Vision.AuxiliaryRoles.SpeechDecoder"/>).</param>
    public static string PairedPackagePath(string packagePath, string role)
    {
        ArgumentException.ThrowIfNullOrEmpty(packagePath);
        ArgumentException.ThrowIfNullOrEmpty(role);
        string folder = Path.GetDirectoryName(Path.GetFullPath(packagePath)) ?? ".";
        return Path.Combine(folder, $"{Path.GetFileNameWithoutExtension(packagePath)}.{role}{ModelPackage.Extension}");
    }

    /// <inheritdoc/>
    /// <remarks>
    /// The packages named after this one with a role (<see cref="PairedPackagePath"/>) that exist beside it: the speech generator and the speech decoder of a
    /// chat model's own voice, as <c>sharplight-convert convert</c> writes them (<see cref="ConversionOptions.PairedModels"/>).
    /// </remarks>
    public IReadOnlyDictionary<string, string> FindPairedModels(string path)
    {
        var paired = new Dictionary<string, string>(StringComparer.Ordinal);
        try
        {
            if (!File.Exists(path))
            {
                return paired;
            }

            foreach (string role in PairedRoles)
            {
                string candidate = PairedPackagePath(path, role);
                if (ModelPackage.IsPackage(candidate))
                {
                    paired[role] = candidate;
                }
            }
        }
        catch (IOException)
        {
        }
        catch (UnauthorizedAccessException)
        {
        }

        return paired;
    }
}
