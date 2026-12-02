using Microsoft.Extensions.DependencyInjection;
using Sharplight.Models;
using Sharplight.Tensors;
using Xunit;

namespace Sharplight.Import.Gguf.Tests;

/// <summary><c>services.AddGgufImporter()</c>: every importer it registers survives <see cref="ModelImporterCatalog"/>'s one-per-format rule.</summary>
public class GgufImporterRegistrationTests
{
    [Fact]
    public void AddGgufImporter_KeepsThePlainGgufImporter()
    {
        // #851: MiniCPM-o's token2wav importer also called itself "gguf", so the catalog dropped GgufImporter and no host opened a GGUF file.
        var catalog = new ServiceCollection().AddGgufImporter().BuildServiceProvider().GetRequiredService<ModelImporterCatalog>();
        Assert.Contains(catalog.Importers, importer => importer is GgufImporter);
        Assert.Contains(catalog.Importers, importer => importer is MiniCpmoToken2WavImporter);

        string path = Path.GetTempFileName();
        try
        {
            using (var stream = File.Create(path))
            {
                new GgufWriter().AddMetadata("general.architecture", "llama").AddTensorNe("a", DataType.F32, new byte[256], 64).Write(stream);
            }

            Assert.True(catalog.TryFind(path, out var found));
            Assert.IsType<GgufImporter>(found);
        }
        finally
        {
            File.Delete(path);
        }
    }
}
