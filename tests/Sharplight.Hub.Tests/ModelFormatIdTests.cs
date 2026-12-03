using Sharplight.Models;

namespace Sharplight.Hub.Tests;

/// <summary>One kebab-case format-id vocabulary (<see cref="ModelFormats"/>) for importers, the verified catalog and the Hub's store formats.</summary>
public class ModelFormatIdTests
{
    [Fact]
    public void StoreFormats_RoundTripThroughTheirIds()
    {
        foreach (var format in Enum.GetValues<ModelFormat>())
        {
            Assert.Equal(format, ModelFormat.FromId(format.Id));
            Assert.Contains(format.Id, ModelFormats.All);
        }

        Assert.Equal(ModelFormat.Diffusers, ModelFormat.FromId(ModelFormats.SingleFile));
        Assert.Equal(ModelFormat.Safetensors, ModelFormat.FromId("gliner"));
    }

    [Theory]
    [InlineData("hf", ModelFormats.Safetensors)]
    [InlineData("whisper.cpp", ModelFormats.WhisperCpp)]
    [InlineData("sharplight", ModelFormats.Slm)]
    [InlineData("esrgan", "super-resolution")]
    [InlineData("gguf", ModelFormats.Gguf)]
    [InlineData("gliner", "gliner")]
    public void IdsOfEarlierVersions_AreStillRead(string old, string current)
    {
        Assert.Equal(current, ModelFormats.Normalize(old));
        Assert.Equal(ModelFormat.FromId(current), ModelFormat.FromId(old));
    }
}
