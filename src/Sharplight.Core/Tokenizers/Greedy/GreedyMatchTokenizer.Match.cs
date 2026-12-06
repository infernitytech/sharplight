namespace Sharplight.Tokenizers.Greedy;

internal sealed partial class GreedyMatchTokenizer
{
    // Which vocabulary entries a trie walk accepts.
    private enum Match
    {
        Any,
        Normal,
        Special,
    }
}
