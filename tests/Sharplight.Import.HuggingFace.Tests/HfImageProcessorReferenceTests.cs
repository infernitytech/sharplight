using Xunit;
using Sharplight.Vision;

namespace Sharplight.Import.HuggingFace.Tests;

/// <summary>
/// The resize reference follows transformers 5.x's AutoImageProcessor: torchvision for every class with a torchvision backend (#1846, #1883),
/// Pillow for PIL-only classes and remote-code slow processors.
/// </summary>
public class HfImageProcessorReferenceTests
{
    [Theory]
    [InlineData("""{"image_processor_type": "ViTImageProcessorFast", "size": {"height": 224, "width": 224}}""", ImageResizeReference.Torchvision)]
    [InlineData("""{"image_processor_type": "ViTImageProcessor", "size": {"height": 224, "width": 224}}""", ImageResizeReference.Torchvision)]
    [InlineData("""{"image_processor_type": "OneFormerImageProcessor", "size": {"shortest_edge": 800}}""", ImageResizeReference.Torchvision)]
    [InlineData("""{"image_processor_type": "ViTImageProcessorPil", "size": {"height": 224, "width": 224}}""", ImageResizeReference.Torchvision)]
    [InlineData("""{"feature_extractor_type": "ViTFeatureExtractor", "size": 224}""", ImageResizeReference.Torchvision)]
    [InlineData("""{"size": {"height": 224, "width": 224}}""", ImageResizeReference.Torchvision)]
    [InlineData(null, ImageResizeReference.Torchvision)]
    [InlineData("""{"image_processor_type": "TimmWrapperImageProcessor"}""", ImageResizeReference.Pillow)]
    [InlineData("""{"image_processor_type": "VideoLlavaImageProcessor"}""", ImageResizeReference.Pillow)]
    [InlineData("""{"image_processor_type": "MiniCPMVImageProcessor", "auto_map": {"AutoImageProcessor": "image_processing_minicpmv.MiniCPMVImageProcessor"}}""", ImageResizeReference.Pillow)]
    [InlineData("""{"image_processor_type": "Qwen2VLImageProcessorFast", "auto_map": {"AutoImageProcessor": "x.Y"}}""", ImageResizeReference.Torchvision)]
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
