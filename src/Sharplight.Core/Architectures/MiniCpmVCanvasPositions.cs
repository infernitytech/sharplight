using Sharplight.Vision;

namespace Sharplight.Architectures;

/// <summary>
/// MiniCPM-V 4.7's canvas M-RoPE positions (<see cref="VisionParameters.CanvasImagePositions"/>; transformers' <c>MiniCPMV4_7Model.get_rope_index</c>,
/// laid out over the prompt's tokens the same way). Text takes the next position on every axis. Each image (a frame: the overview, then its slices,
/// framed by <c>&lt;image&gt;</c> / <c>&lt;/image&gt;</c> and <c>&lt;slice&gt;</c> / <c>&lt;/slice&gt;</c>) has the origin o = the position its
/// <c>&lt;image&gt;</c> token would take as text and a canvas of the slice grid's size in output rows (the overview's own grid without slices). Every row
/// of the frame has time o. The overview is stretched over the whole canvas (row r of h at o + round(linspace(0, canvas − 1, h))[r], in float32 as
/// torch computes it, ties to even), a slice fills its cell (o + its offset + its row / column); <c>&lt;image&gt;</c> sits at (o, o − 1, o − 1),
/// <c>&lt;/image&gt;</c> at the canvas' far corner, <c>&lt;slice&gt;</c> / <c>&lt;/slice&gt;</c> at their slice's first / last cell, the newline ending a
/// slice row just past that row's right edge; other marker tokens of the frame, including the markers right after its last crop (a newline the
/// chat template puts after the image), stay at (o, o, o). The text after the frame continues at o + max(canvas height, width) + 1. Frames separated by
/// marker tokens only share a group: the gap's tokens take text positions and the next frame starts one position later.
/// </summary>
internal static class MiniCpmVCanvasPositions
{
    /// <summary>
    /// Writes the positions of <paramref name="tokens"/> (image rows: <paramref name="imageIndex"/> ≥ 0, their views' grids in
    /// <see cref="PreprocessedImage.ViewGrids"/>) on the first three of <paramref name="axes"/> axes (time, row, column) and returns the next position.
    /// </summary>
    public static int Assign(IReadOnlyList<int> tokens, IReadOnlyList<int> imageIndex, IReadOnlyList<PreprocessedImage> images, MultimodalContext context,
        int startPosition, int axes, int[] positions)
    {
        int imageStart = context.RequireToken("<image>");
        int imageEnd = context.RequireToken("</image>");
        int sliceStart = context.RequireToken("<slice>");
        int sliceEnd = context.RequireToken("</slice>");
        int newline = context.RequireToken("\n");
        bool IsMarker(int t) => t == sliceStart || t == sliceEnd || t == imageStart || t == imageEnd || t == newline;

        int n = tokens.Count;
        void Set(int i, int t, int h, int w)
        {
            positions[i * axes] = t;
            positions[i * axes + 1] = h;
            positions[i * axes + 2] = w;
        }

        // The views' grids in crop order (target_sizes).
        var grids = new List<(int H, int W)>();
        foreach (var im in images)
        {
            for (int v = 0; v < im.ViewGrids.Length / 2; v++)
            {
                grids.Add((im.ViewGrids[2 * v], im.ViewGrids[2 * v + 1]));
            }
        }

        var groups = Groups(tokens, imageIndex, sliceStart, IsMarker);
        int nextGrid = 0;
        int pos = startPosition;
        int idx = 0;
        foreach (var (groupStart, groupEnd, frames) in groups)
        {
            for (; idx < groupStart; idx++, pos++)
            {
                Set(idx, pos, pos, pos);
            }

            int cursor = groupStart;
            foreach (var (thumbStart, thumbEnd, frameEndUnclamped, slices) in frames)
            {
                var thumb = grids[nextGrid++];
                int frameStart = thumbStart - 1;
                if (frameStart > cursor)
                {
                    for (int i = cursor; i < frameStart; i++, pos++)
                    {
                        Set(i, pos, pos, pos);
                    }

                    pos++;
                }

                int frameEnd = Math.Min(frameEndUnclamped, groupEnd);
                int o = pos;
                int canvasH = thumb.H;
                int canvasW = thumb.W;
                int cols = 0;
                (int H, int W) first = default;
                if (slices.Count > 0)
                {
                    // Slices are laid out in raster order; a gap wider than </slice><slice> is the newline that ends a row.
                    cols = slices.Count;
                    for (int k = 0; k < slices.Count - 1; k++)
                    {
                        if (slices[k + 1].Start - slices[k].End > 2)
                        {
                            cols = k + 1;
                            break;
                        }
                    }

                    int rows = slices.Count / cols;
                    if (rows * cols != slices.Count)
                    {
                        (rows, cols) = (1, slices.Count);
                    }

                    first = grids[nextGrid];
                    canvasH = rows * first.H;
                    canvasW = cols * first.W;
                }

                for (int i = frameStart; i < frameEnd; i++)
                {
                    Set(i, o, o, o);
                }

                int halo = Math.Max(o - 1, 0);
                Set(frameStart, o, halo, halo);
                if (thumbEnd < frameEnd)
                {
                    Set(thumbEnd, o, o + canvasH, o + canvasW);
                }

                Grid(thumbStart, thumb, canvasH, canvasW, 0, 0);
                for (int k = 0; k < slices.Count; k++)
                {
                    var (start, end) = slices[k];
                    int hOff = k / cols * first.H;
                    int wOff = k % cols * first.W;
                    var grid = grids[nextGrid++];
                    if (start - 1 >= frameStart)
                    {
                        Set(start - 1, o, o + hOff, o + wOff);
                    }

                    if (end < frameEnd)
                    {
                        Set(end, o, o + hOff + grid.H - 1, o + wOff + grid.W - 1);
                    }

                    Grid(start, grid, 0, 0, hOff, wOff);
                }

                for (int k = 0; k < slices.Count - 1; k++)
                {
                    int gapStart = slices[k].End;
                    int gapEnd = slices[k + 1].Start;
                    if (gapEnd - gapStart <= 2)
                    {
                        continue;
                    }

                    int boundary = (k / cols + 1) * first.H - 1;
                    for (int i = gapStart + 1; i < gapEnd - 1; i++)
                    {
                        Set(i, o, o + boundary, o + cols * first.W);
                    }
                }

                pos = o + Math.Max(canvasH, canvasW) + 1;
                cursor = frameEnd;

                // The rows of one crop: (o, o + h, o + w) on the canvas, the overview's resampled over it, a slice's offset into its cell.
                void Grid(int startRow, (int H, int W) g, int ch, int cw, int hOff, int wOff)
                {
                    for (int r = 0; r < g.H; r++)
                    {
                        for (int c = 0; c < g.W; c++)
                        {
                            Set(startRow + r * g.W + c, o, o + hOff + Linspace(r, g.H, ch == 0 ? g.H : ch), o + wOff + Linspace(c, g.W, cw == 0 ? g.W : cw));
                        }
                    }
                }
            }

            for (int i = cursor; i < groupEnd; i++, pos++)
            {
                Set(i, pos, pos, pos);
            }

            idx = groupEnd;
        }

        for (; idx < n; idx++, pos++)
        {
            Set(idx, pos, pos, pos);
        }

        if (nextGrid != grids.Count)
        {
            throw new InvalidOperationException($"MiniCPM-V canvas: the prompt has {nextGrid} image crops but the images have {grids.Count} views.");
        }

        return pos;
    }

    /// <summary>
    /// round(torch.linspace(0, canvas − 1, count))[i]: float32 as torch's CPU kernel (start + step·i in the first half, end − step·(count − 1 − i) in
    /// the second), rounded half to even.
    /// </summary>
    internal static int Linspace(int i, int count, int canvas)
    {
        if (count == 1)
        {
            return 0;
        }

        float end = canvas - 1;
        float step = end / (count - 1);
        float v = i < count / 2 ? step * i : end - step * (count - 1 - i);
        return (int)MathF.Round(v, MidpointRounding.ToEven);
    }

    /// <summary>
    /// The frames of the prompt (transformers' <c>_group_visual_frames</c>): every maximal run of image rows is a crop, a slice when <c>&lt;slice&gt;</c>
    /// is right before it, else the overview opening a new frame; a frame joins the previous group when only marker tokens lie between them. Per group:
    /// its first row (the <c>&lt;image&gt;</c> before the first crop), one past its last and its frames (overview rows, one past them, one past the
    /// markers closing the frame, the slices' rows).
    /// </summary>
    private static List<(int Start, int End, List<(int ThumbStart, int ThumbEnd, int FrameEnd, List<(int Start, int End)> Slices)> Frames)> Groups(
        IReadOnlyList<int> tokens, IReadOnlyList<int> imageIndex, int sliceStart, Func<int, bool> isMarker)
    {
        var raw = new List<(int Start, List<(int ThumbStart, int ThumbEnd, List<(int Start, int End)> Slices)> Frames)>();
        List<(int Start, int End)>? open = null;
        int previousEnd = 0;
        int n = tokens.Count;
        for (int i = 0; i < n;)
        {
            if (imageIndex[i] < 0)
            {
                i++;
                continue;
            }

            int start = i;
            while (i < n && imageIndex[i] >= 0)
            {
                i++;
            }

            if (open is not null && start > 0 && tokens[start - 1] == sliceStart)
            {
                open.Add((start, i));
            }
            else
            {
                open = [];
                bool adjacent = raw.Count > 0;
                for (int j = previousEnd; adjacent && j < start - 1; j++)
                {
                    adjacent = isMarker(tokens[j]);
                }

                if (adjacent)
                {
                    raw[^1].Frames.Add((start, i, open));
                }
                else
                {
                    raw.Add((start - 1, [(start, i, open)]));
                }
            }

            previousEnd = i;
        }

        var groups = new List<(int, int, List<(int, int, int, List<(int, int)>)>)>();
        foreach (var (groupStart, frames) in raw)
        {
            var closed = new List<(int, int, int, List<(int, int)>)>();
            foreach (var (thumbStart, thumbEnd, slices) in frames)
            {
                int end = slices.Count > 0 ? slices[^1].End : thumbEnd;
                while (end < n && isMarker(tokens[end]))
                {
                    end++;
                }

                closed.Add((thumbStart, thumbEnd, end, slices));
            }

            groups.Add((groupStart, closed[^1].Item3, closed));
        }

        return groups;
    }
}
