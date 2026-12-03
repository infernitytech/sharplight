using System.Globalization;

namespace Sharplight.Studio.ViewModels.Settings;

/// <summary>A resident model <i>Settings &gt; Coding tools</i> offers: it generates text, calls tools and has the context the tools need.</summary>
/// <param name="Id">Its id on the server (what the tools send).</param>
/// <param name="ContextLength">The context it is loaded with, in tokens.</param>
internal sealed record CodingModelChoice(string Id, int ContextLength)
{
    /// <summary>What the dropdown shows.</summary>
    public string Label => string.Create(CultureInfo.CurrentCulture, $"{Id} · {ContextLength:N0} tokens context");
}
