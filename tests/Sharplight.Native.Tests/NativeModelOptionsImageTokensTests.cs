namespace Sharplight.Native.Tests;

/// <summary>
/// The image budgets of <c>sharplight_model_options</c> (#2704): <c>image_tokens</c> (the vision encoder's compiled bound, the hosting JSON's
/// <c>imageTokens</c>) and <c>default_image_tokens</c> (the budget of auto-detail images, <c>defaultImageTokens</c>); 0 = unset.
/// </summary>
public sealed unsafe class NativeModelOptionsImageTokensTests
{
    /// <summary>sizeof(sharplight_model_options) before #2704: through <c>reserved</c>, which <c>image_tokens</c> replaced.</summary>
    private const uint SizeBefore2704 = 72;

    [Fact]
    public void TheStructGrewByDefaultImageTokensAndItsPadding()
    {
        Assert.Equal(80, sizeof(NativeModelOptions));
        NativeModelOptions options = default;
        Assert.Equal(68, (int)((byte*)&options.ImageTokens - (byte*)&options));
        Assert.Equal(72, (int)((byte*)&options.DefaultImageTokens - (byte*)&options));
    }

    [Fact]
    public void ImageTokensReachTheHostedModel()
    {
        var read = Read(imageTokens: 2048, defaultImageTokens: 512);
        Assert.Equal(2048, read.ImageTokens);
        Assert.Equal(512, read.DefaultImageTokens);
    }

    [Fact]
    public void ZeroIsTheModelsOwnBudget()
    {
        var read = Read(imageTokens: 0, defaultImageTokens: 0);
        Assert.Null(read.ImageTokens);
        Assert.Null(read.DefaultImageTokens);
    }

    [Fact]
    public void AHostOfTheOlderHeaderSetsNeither()
    {
        // Only the first 72 bytes are the host's: what follows is not read.
        var read = Read(imageTokens: 0, defaultImageTokens: 777, structSize: SizeBefore2704);
        Assert.Null(read.ImageTokens);
        Assert.Null(read.DefaultImageTokens);
    }

    [Theory]
    [InlineData(-1, 0)]
    [InlineData(0, -1)]
    public void NegativeBudgetsAreRefused(int imageTokens, int defaultImageTokens)
    {
        var error = Assert.Throws<NativeApiException>(() => Read(imageTokens, defaultImageTokens));
        Assert.Equal(NativeStatus.InvalidArgument, error.Status);
        Assert.Contains("image_tokens", error.Message, StringComparison.Ordinal);
    }

    private static Hosting.HostedModelOptions Read(int imageTokens, int defaultImageTokens, uint structSize = 0)
    {
        fixed (byte* path = "model.gguf\0"u8)
        {
            var options = new NativeModelOptions
            {
                StructSize = structSize == 0 ? (uint)sizeof(NativeModelOptions) : structSize,
                Path = path,
                ImageTokens = imageTokens,
                DefaultImageTokens = defaultImageTokens,
            };
            return Exports.ReadModelOptions(&options);
        }
    }
}
