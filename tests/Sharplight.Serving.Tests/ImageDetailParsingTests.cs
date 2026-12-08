using System.Text.Json;
using Microsoft.Extensions.AI;
using Sharplight.AspNetCore;
using Sharplight.Extensions.AI;
using Sharplight.Llm.Serving.Chat;

namespace Sharplight.Serving.Tests;

/// <summary>#2115: OpenAI's image <c>detail</c> and the MEAI <c>AdditionalProperties["detail"]</c> reach <see cref="ImageData.Detail"/>.</summary>
public class ImageDetailParsingTests
{
    [Theory]
    [InlineData(null, ImageDetail.Auto)]
    [InlineData("auto", ImageDetail.Auto)]
    [InlineData("low", ImageDetail.Low)]
    [InlineData("HIGH", ImageDetail.High)]
    public void OpenAiDetailParses(string? detail, ImageDetail expected) => Assert.Equal(expected, OpenAiApi.ParseImageDetail(detail, "p"));

    [Fact]
    public void OpenAiDetailRejectsOtherValues() => Assert.Throws<ApiException>(() => OpenAiApi.ParseImageDetail("original", "p"));

    [Fact]
    public async Task ChatCompletionsRejectAnUnknownDetail()
    {
        await using var h = await ApiHost.Create();
        var (status, body) = await h.PostJson("/v1/chat/completions",
            """{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA","detail":"ultra"}}]}]}""");
        Assert.Equal(System.Net.HttpStatusCode.BadRequest, status);
        Assert.Contains("detail", body.GetProperty("error").GetProperty("message").GetString());
    }

    [Theory]
    [InlineData(null, ImageDetail.Auto)]
    [InlineData("high", ImageDetail.High)]
    [InlineData("Low", ImageDetail.Low)]
    [InlineData("nonsense", ImageDetail.Auto)]
    public void ChatClientReadsTheDetailProperty(string? detail, ImageDetail expected)
    {
        var image = new DataContent(new byte[] { 1, 2, 3 }, "image/png");
        if (detail is not null)
        {
            image.AdditionalProperties = new() { [ServingChatClient.ImageDetailProperty] = detail };
        }

        var turn = ServingChatClient.ToTurn(new ChatMessage(ChatRole.User, [image, new TextContent("Read it.")]));
        Assert.Equal(expected, turn.Parts![0].Image!.Detail);

        // After a JSON round trip (the server forwards MEAI messages to other nodes) the value is a JsonElement.
        var json = JsonSerializer.Serialize(new ChatMessage(ChatRole.User, [image]), AIJsonUtilities.DefaultOptions);
        var back = JsonSerializer.Deserialize<ChatMessage>(json, AIJsonUtilities.DefaultOptions)!;
        Assert.Equal(expected, ServingChatClient.DetailOf(back.Contents[0]));
        Assert.Equal(ImageDetail.High, ServingChatClient.DetailOf(new DataContent(new byte[] { 1 }, "image/png")
        {
            AdditionalProperties = new() { [ServingChatClient.ImageDetailProperty] = ImageDetail.High },
        }));
    }
}
