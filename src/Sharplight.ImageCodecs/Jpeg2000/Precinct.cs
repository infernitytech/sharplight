namespace Sharplight.ImageCodecs.Jpeg2000;

/// <summary>The part of one sub-band that belongs to a precinct: its code-blocks and their inclusion / zero bit-plane tag trees.</summary>
internal sealed class Precinct
{
    /// <summary>Partitions the precinct area [x0, x1) x [y0, y1) (sub-band coordinates) into code-blocks.</summary>
    public Precinct(long x0, long y0, long x1, long y1, int codeBlockWidthExponent, int codeBlockHeightExponent)
    {
        long gridX0 = (x0 >> codeBlockWidthExponent) << codeBlockWidthExponent;
        long gridY0 = (y0 >> codeBlockHeightExponent) << codeBlockHeightExponent;
        long gridX1 = ((x1 + (1L << codeBlockWidthExponent) - 1) >> codeBlockWidthExponent) << codeBlockWidthExponent;
        long gridY1 = ((y1 + (1L << codeBlockHeightExponent) - 1) >> codeBlockHeightExponent) << codeBlockHeightExponent;
        BlocksWide = (int)Math.Max((gridX1 - gridX0) >> codeBlockWidthExponent, 0);
        BlocksHigh = (int)Math.Max((gridY1 - gridY0) >> codeBlockHeightExponent, 0);
        CodeBlocks = new CodeBlock[BlocksWide * BlocksHigh];
        for (int j = 0; j < BlocksHigh; j++)
        {
            for (int i = 0; i < BlocksWide; i++)
            {
                long blockX0 = gridX0 + ((long)i << codeBlockWidthExponent);
                long blockY0 = gridY0 + ((long)j << codeBlockHeightExponent);
                long blockX1 = blockX0 + (1L << codeBlockWidthExponent);
                long blockY1 = blockY0 + (1L << codeBlockHeightExponent);
                CodeBlocks[(j * BlocksWide) + i] = new CodeBlock(
                    (int)Math.Max(blockX0, x0),
                    (int)Math.Max(blockY0, y0),
                    (int)Math.Min(blockX1, x1),
                    (int)Math.Min(blockY1, y1));
            }
        }

        InclusionTree = new TagTree(BlocksWide, BlocksHigh);
        ZeroBitPlaneTree = new TagTree(BlocksWide, BlocksHigh);
    }

    /// <summary>Number of code-block columns.</summary>
    public int BlocksWide { get; }

    /// <summary>Number of code-block rows.</summary>
    public int BlocksHigh { get; }

    /// <summary>The code-blocks in raster order.</summary>
    public CodeBlock[] CodeBlocks { get; }

    /// <summary>Tag tree of the first layer in which each code-block is included.</summary>
    public TagTree InclusionTree { get; }

    /// <summary>Tag tree of the number of missing most significant bit-planes of each code-block.</summary>
    public TagTree ZeroBitPlaneTree { get; }
}
