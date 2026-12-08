namespace Sharplight.Llm.Serving.Chat;

/// <summary>
/// How many tokens an image of a chat message may become (OpenAI's <c>image_url.detail</c>, #2115). The vision encoder's compiled bound
/// (<see cref="LlmLoadOptions.ImageTokens"/>, default 1,024) is the upper limit of every level; larger images are scaled down to the level's budget.
/// </summary>
public enum ImageDetail
{
    /// <summary>The serving model's default budget (<see cref="ModelServiceOptions.DefaultImageTokens"/>; unset: the compiled bound).</summary>
    Auto,

    /// <summary>A small budget for a quick look (<see cref="ModelServiceOptions.LowDetailImageTokens"/>, default 256).</summary>
    Low,

    /// <summary>The compiled bound: the most the model's vision encoder takes (document pages, small print).</summary>
    High,
}
