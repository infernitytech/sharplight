using Sharplight.Studio.Models;
using Sharplight.Studio.Services.Runtime;
using Sharplight.Studio.Tests.Fakes;
using Sharplight.Studio.ViewModels;
using Sharplight.Studio.ViewModels.Chat;

namespace Sharplight.Studio.Tests;

/// <summary>
/// Chat video input (#1067): video files attach to messages only for models with <see cref="ModelCapabilities.VideoInput"/>, become video parts of the
/// engine request and round-trip with the conversation.
/// </summary>
public sealed class ChatVideoTests
{
    private const ModelCapabilities Watcher = ModelCapabilities.Chat | ModelCapabilities.Vision | ModelCapabilities.VideoInput;

    private static ConversationViewModel Create(TestServices services, Func<ILoadedModel?> model) =>
        new(new Conversation(), services.Services, model, _ => { });

    [Fact]
    public async Task AVideoFile_BecomesAVideoPart_AndRoundTripsWithTheConversation()
    {
        using var services = new TestServices();
        using var dir = new TempDir();
        var model = services.Runtime.Add(new FakeModel("qwen-vl", Watcher));
        var chat = Create(services, () => model);
        byte[] bytes = [0, 0, 0, 24, 102, 116, 121, 112, 109, 112, 52, 50];
        string path = dir.File("clip.mp4");
        await File.WriteAllBytesAsync(path, bytes, TestContext.Current.CancellationToken);

        Assert.True(chat.SupportsVideo);
        await chat.AddFilesAsync([path]);
        var attachment = Assert.Single(chat.Attachments);
        Assert.Equal((true, false, false, "clip.mp4"), (attachment.IsVideo, attachment.IsImage, attachment.IsAudio, attachment.Name));
        Assert.False(chat.VideoNotSupported);

        chat.InputText = "What happens?";
        await chat.SendCommand.ExecuteAsync(null);

        var message = Assert.Single(Assert.Single(model.Inputs).Messages);
        var video = Assert.Single(message.Video);
        Assert.Equal("video/mp4", video.MediaType);
        Assert.Equal(bytes, video.Data);
        var turn = ChatRequestMapper.ToTurn(message);
        Assert.Equal(["video", "text"], turn.Parts!.Select(part => part.Type));
        Assert.Equal(bytes, turn.Parts![0].Video!.Bytes.ToArray());
        Assert.Equal("video/mp4", turn.Parts![0].Video!.MediaType);

        var stored = (await services.Conversations.LoadAsync(chat.Id))!.Messages.Single(record => record.Role == ChatRole.User).Attachments.Single();
        Assert.Equal((AttachmentKind.Video, "video/mp4"), (stored.Kind, stored.MediaType));
        Assert.Equal(bytes, stored.Data);
    }

    [Fact]
    public async Task Videos_AreRefused_AndNotOffered_ForModelsWithoutVideoInput()
    {
        using var services = new TestServices();
        using var dir = new TempDir();
        var model = services.Runtime.Add(new FakeModel("text-only", ModelCapabilities.Chat | ModelCapabilities.Vision));
        var chat = Create(services, () => model);
        string path = dir.File("clip.mp4");
        await File.WriteAllBytesAsync(path, [1, 2, 3], TestContext.Current.CancellationToken);

        Assert.False(chat.SupportsVideo);
        await chat.AddFilesAsync([path]);
        Assert.Empty(chat.Attachments);
        Assert.Contains("cannot take video", chat.Notice);

        services.Platform.PickedFiles = [];
        await chat.AttachCommand.ExecuteAsync(null);
        Assert.DoesNotContain(services.Platform.LastFilters.Where(filter => filter.Name != "All files").SelectMany(filter => filter.Patterns), pattern => pattern == "*.mp4");
    }

    [Fact]
    public async Task ThePicker_OffersVideoFiles_AndABadgeShows_ForAVideoModel()
    {
        using var services = new TestServices();
        var model = services.Runtime.Add(new FakeModel("qwen-vl", Watcher));
        var chat = Create(services, () => model);

        services.Platform.PickedFiles = [];
        await chat.AttachCommand.ExecuteAsync(null);
        Assert.Contains("*.mp4", services.Platform.LastFilters.SelectMany(filter => filter.Patterns));
        Assert.Contains("videos", chat.AttachTip);
        Assert.True(new CapabilityBadges(Watcher).Video);
        Assert.False(new CapabilityBadges(Watcher).TextOnly);
    }

    [Fact]
    public async Task AModelSwitch_WithAVideoInTheComposer_BlocksSending()
    {
        using var services = new TestServices();
        var watcher = services.Runtime.Add(new FakeModel("qwen-vl", Watcher));
        var other = services.Runtime.Add(new FakeModel("qwen"));
        ILoadedModel current = watcher;
        var chat = Create(services, () => current);
        Assert.True(chat.AddVideo([1, 2, 3], "a.mp4"));

        current = other;
        chat.OnModelChanged();
        Assert.True(chat.VideoNotSupported);
        await chat.SendCommand.ExecuteAsync(null);
        Assert.Empty(other.Inputs);
        Assert.Contains("cannot take video", chat.Notice);
    }

    [Theory]
    [InlineData("a.MP4", "video/mp4")]
    [InlineData("a.webm", "video/webm")]
    [InlineData("a.mov", "video/quicktime")]
    [InlineData("a.mkv", "video/x-matroska")]
    [InlineData("a.avi", null)]
    public void VideoMediaType_FollowsTheExtension(string path, string? expected) => Assert.Equal(expected, ChatRequestMapper.VideoMediaType(path));
}
