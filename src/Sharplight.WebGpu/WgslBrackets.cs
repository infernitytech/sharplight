namespace Sharplight.WebGpu;

/// <summary>Bracket matching for the WGSL source rewriters (grid fold, slot specialization, switch lowering).</summary>
internal static class WgslBrackets
{
    /// <summary>The matching ')' of the parenthesis at <paramref name="open"/>, or -1.</summary>
    public static int ClosingParenthesis(string text, int open) => Closing(text, open, '(', ')');

    /// <summary>The matching '}' of the brace at <paramref name="open"/>, or -1.</summary>
    public static int ClosingBrace(string text, int open) => Closing(text, open, '{', '}');

    private static int Closing(string text, int open, char opening, char closing)
    {
        int depth = 0;
        for (int i = open; i < text.Length; i++)
        {
            if (text[i] == opening)
            {
                depth++;
            }
            else if (text[i] == closing && --depth == 0)
            {
                return i;
            }
        }

        return -1;
    }
}
