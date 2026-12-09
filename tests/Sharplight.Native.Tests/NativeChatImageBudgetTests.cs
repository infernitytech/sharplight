using Sharplight.Llm.Serving.Chat;

namespace Sharplight.Native.Tests;

/// <summary>
/// An image part's <c>image_tokens</c> (#2383, the C form of #2115's <c>image_url.detail</c>): 0 = auto, <c>SHARPLIGHT_IMAGE_DETAIL_LOW</c> /
/// <c>_HIGH</c> the detail levels, other values the image's most tokens.
/// </summary>
public sealed class NativeChatImageBudgetTests
{
    private static readonly ImageData Image = new(new byte[] { 1, 2, 3 }, "image/png", null);

    [Fact]
    public void ImageTokensMapToTheDetailOrTheMostTokens()
    {
        Assert.Same(Image, NativeChat.ImageBudget(Image, 0, "part"));
        Assert.Equal((ImageDetail.Low, (int?)null), Budget(0xFFFF_FFFEu));
        Assert.Equal((ImageDetail.High, (int?)null), Budget(0xFFFF_FFFFu));
        Assert.Equal((ImageDetail.Auto, (int?)300), Budget(300));
        Assert.Equal((ImageDetail.Auto, (int?)int.MaxValue), Budget(int.MaxValue));
    }

    [Fact]
    public void ImageTokensAboveInt32AreRefused()
    {
        var error = Assert.Throws<NativeApiException>(() => NativeChat.ImageBudget(Image, (uint)int.MaxValue + 1, "messages[0].parts[1]"));
        Assert.Equal(NativeStatus.InvalidArgument, error.Status);
        Assert.Contains("messages[0].parts[1].image_tokens", error.Message, StringComparison.Ordinal);
    }

    private static (ImageDetail Detail, int? MaxTokens) Budget(uint imageTokens)
    {
        var image = NativeChat.ImageBudget(Image, imageTokens, "part");
        return (image.Detail, image.MaxTokens);
    }
}
