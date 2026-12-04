using Sharplight.Imaging;
using Sharplight.Studio.Models;
using Sharplight.Studio.Services.Runtime;
using Sharplight.Vision;

namespace Sharplight.Studio.Tests;

/// <summary>The image token count Ask budgets page images with, on the real engine runtime (skipped when the model is not on disk).</summary>
[Collection(LargeModelCollection.Name)]
public sealed class SearchVisionRealTests
{
    [Fact]
    public async Task CountedImageTokens_AreWhatTheChatRequestTakes()
    {
        string folder = RealStudioSession.Require("hf/InternVL3-1B-hf");
        var ct = TestContext.Current.CancellationToken;
        using var session = new RealStudioSession();
        var device = session.Runtime.Devices[^1];
        var settings = new LoadSettings { DeviceId = device.Id, ContextLength = 2048, BatchTokens = 128, Slots = 1 };
        var model = await session.Runtime.LoadAsync(new ModelLoadRequest("internvl", folder, settings, []), null, ct);
        var image = new ImageContent(PngCodec.Encode(new RgbImage(64, 32, new byte[64 * 32 * 3])).ToArray(), "image/png");
        int tokens = Assert.NotNull(await model.CountImageTokensAsync(image, ct));
        Assert.Equal(tokens, await PromptTokensAsync([image]) - await PromptTokensAsync([]));

        async Task<int> PromptTokensAsync(IReadOnlyList<ImageContent> images)
        {
            MessageStats? stats = null;
            var input = new ChatInput([new ChatInputMessage(ChatRole.User, "Image", images)], new SamplingSettings { Temperature = 0, MaxTokens = 1 }, false);
            await foreach (var update in model.StreamChatAsync(input, ct))
            {
                Assert.Null(update.Error);
                stats = update.Stats ?? stats;
            }

            return stats!.PromptTokens;
        }
    }
}
