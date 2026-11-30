using Sharplight.Studio.Services.Runtime;

namespace Sharplight.Studio.Services.Search;

/// <summary>A passage as given to the chat model.</summary>
/// <param name="Label">The file and the place in it.</param>
/// <param name="Text">The passage's text; of a page image, what the model reads when the image is not attached.</param>
/// <param name="Image">The page image, when the chat model takes it.</param>
/// <param name="ImageTokens">Tokens the image occupies in the prompt.</param>
internal sealed record AnswerPassage(string Label, string Text, ImageContent? Image = null, int ImageTokens = 0);
