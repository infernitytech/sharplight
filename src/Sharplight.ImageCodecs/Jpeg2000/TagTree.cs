namespace Sharplight.ImageCodecs.Jpeg2000;

/// <summary>A tag tree (T.800 B.10.2) decoded incrementally against growing thresholds.</summary>
internal sealed class TagTree
{
    private const int Unknown = 999;

    private readonly int[] parents;
    private readonly int[] values;
    private readonly int[] lows;
    private readonly int[] path;

    /// <summary>Builds the tree over a <paramref name="width"/> x <paramref name="height"/> leaf grid.</summary>
    public TagTree(int width, int height)
    {
        var levelWidths = new List<int>();
        var levelHeights = new List<int>();
        int w = width;
        int h = height;
        int nodeCount = 0;
        while (true)
        {
            levelWidths.Add(w);
            levelHeights.Add(h);
            nodeCount += w * h;
            if (w <= 1 && h <= 1)
            {
                break;
            }

            w = (w + 1) / 2;
            h = (h + 1) / 2;
        }

        parents = new int[nodeCount];
        values = new int[nodeCount];
        lows = new int[nodeCount];
        path = new int[levelWidths.Count];
        Array.Fill(values, Unknown);
        int levelStart = 0;
        for (int level = 0; level < levelWidths.Count; level++)
        {
            int levelWidth = levelWidths[level];
            int levelSize = levelWidth * levelHeights[level];
            int parentStart = levelStart + levelSize;
            for (int i = 0; i < levelSize; i++)
            {
                bool isRoot = level == levelWidths.Count - 1;
                int parentWidth = isRoot ? 0 : levelWidths[level + 1];
                parents[levelStart + i] = isRoot ? -1 : parentStart + ((i / levelWidth / 2) * parentWidth) + (i % levelWidth / 2);
            }

            levelStart = parentStart;
        }
    }

    /// <summary>
    /// Reads bits until it is known whether the value of leaf <paramref name="leaf"/> is below <paramref name="threshold"/>,
    /// and returns that answer.
    /// </summary>
    public bool Decode(PacketHeaderReader reader, int leaf, int threshold)
    {
        int depth = 0;
        int node = leaf;
        while (parents[node] >= 0)
        {
            path[depth++] = node;
            node = parents[node];
        }

        int low = 0;
        while (true)
        {
            if (low > lows[node])
            {
                lows[node] = low;
            }
            else
            {
                low = lows[node];
            }

            while (low < threshold && low < values[node])
            {
                if (reader.ReadBit() != 0)
                {
                    values[node] = low;
                }
                else
                {
                    low++;
                }
            }

            lows[node] = low;
            if (depth == 0)
            {
                break;
            }

            node = path[--depth];
        }

        return values[node] < threshold;
    }
}
