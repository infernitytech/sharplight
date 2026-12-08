namespace Sharplight.Llm.Serving.Chat;

/// <summary>An image attached to a message: encoded file bytes (PNG/JPEG/...) or a URL.</summary>
/// <param name="Bytes">Encoded image file contents when supplied inline; empty otherwise.</param>
/// <param name="MediaType">MIME type, for example <c>image/png</c>.</param>
/// <param name="Url">Where the image can be fetched, when it is not inline.</param>
public sealed record ImageData(ReadOnlyMemory<byte> Bytes, string? MediaType, string? Url)
{
    /// <summary>
    /// The image's token budget level (#2115; OpenAI's <c>image_url.detail</c>): <see cref="ImageDetail.Auto"/> (default) the serving model's default,
    /// <see cref="ImageDetail.Low"/> a small budget, <see cref="ImageDetail.High"/> the vision encoder's compiled bound. <see cref="MaxTokens"/> wins when set.
    /// </summary>
    public ImageDetail Detail { get; init; }

    /// <summary>
    /// Most tokens the image becomes (larger images are scaled down to fit), capped by the vision encoder's compiled bound
    /// (<see cref="LlmLoadOptions.ImageTokens"/>); null (default): <see cref="Detail"/> decides. Must be positive. Towers with a fixed image size or tile
    /// grid (CogVLM, PaliGemma, Idefics3, InternVL, MiniCPM-V, LFM2-VL, Llama 4, DeepSeek-OCR views) ignore it.
    /// </summary>
    public int? MaxTokens { get; init; }
}
