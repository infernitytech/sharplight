using Xunit;
using Sharplight.Vision;

namespace Sharplight.Import.HuggingFace.Tests;

/// <summary>A fast image processor's configuration resizes like torchvision, a slow one like Pillow (#1846).</summary>
public class HfImageProcessorReferenceTests
{
    [Theory]
    [InlineData("""{"image_processor_type": "ViTImageProcessorFast", "size": {"height": 224, "width": 224}}""", ImageResizeReference.Torchvision)]
    [InlineData("""{"image_processor_type": "ViTImageProcessor", "size": {"height": 224, "width": 224}}""", ImageResizeReference.Pillow)]
    [InlineData("""{"size": {"height": 224, "width": 224}}""", ImageResizeReference.Pillow)]
    [InlineData(null, ImageResizeReference.Pillow)]
    public void ProcessorTypePicksTheResizeReference(string? json, ImageResizeReference expected)
    {
        var dir = Directory.CreateTempSubdirectory("hf-processor-");
        try
        {
            if (json is not null)
            {
                File.WriteAllText(Path.Combine(dir.FullName, "preprocessor_config.json"), json);
            }

            Assert.Equal(expected, HfImageProcessorConfig.Read(dir.FullName, 224).ResizeReference);
        }
        finally
        {
            dir.Delete(recursive: true);
        }
    }
}
