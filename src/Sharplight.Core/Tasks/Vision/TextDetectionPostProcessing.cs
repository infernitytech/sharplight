namespace Sharplight.Vision;

/// <summary>
/// Host-side post-processing for DB text detectors (PaddleOCR / transformers <c>PPOCRV5ServerDetImageProcessor</c>): probability map to
/// text quads, and the perspective crop of a quad out of the source image. Float32 arithmetic mirrors numpy / OpenCV so results agree with them.
/// </summary>
internal static class TextDetectionPostProcessing
{
    /// <summary>A point in source-image pixel coordinates (stand-in for System.Drawing.PointF).</summary>
    internal readonly record struct QuadPoint(float X, float Y);

    /// <summary>
    /// A detected text quad: corners in source-image pixels in the order top-left, top-right, bottom-right, bottom-left
    /// (as <c>_get_mini_boxes</c> orders them), and the mean probability inside it.
    /// </summary>
    internal readonly record struct TextQuad(QuadPoint[] Corners, float Score);

    /// <summary>Rotated rectangle as OpenCV reports it: centre, size and angle in degrees.</summary>
    internal readonly record struct RotatedRect(float CenterX, float CenterY, float Width, float Height, float Angle);

    /// <summary>
    /// Extracts text quads from a probability map, following <c>post_process_object_detection</c> / <c>_boxes_from_bitmap</c>.
    /// </summary>
    /// <param name="probabilities">Row-major probability map, <paramref name="mapWidth"/> x <paramref name="mapHeight"/>.</param>
    /// <param name="mapWidth">Map width in pixels.</param>
    /// <param name="mapHeight">Map height in pixels.</param>
    /// <param name="sourceWidth">Width of the image the quads are expressed in.</param>
    /// <param name="sourceHeight">Height of the image the quads are expressed in.</param>
    /// <param name="threshold">Binarisation threshold (<c>p &gt; threshold</c>).</param>
    /// <param name="boxThreshold">Minimum mean probability inside a quad.</param>
    /// <param name="unclipRatio">Polygon expansion ratio.</param>
    /// <param name="minSize">Minimum short side of the raw box (the unclipped-then-fitted box needs <c>minSize + 2</c>).</param>
    /// <param name="maxCandidates">Maximum number of contours examined.</param>
    /// <returns>Quads with integer corners, in cv2's contour order (reverse raster order of each component's first pixel).</returns>
    public static List<TextQuad> Boxes(ReadOnlySpan<float> probabilities, int mapWidth, int mapHeight, int sourceWidth, int sourceHeight,
        float threshold = 0.3f, float boxThreshold = 0.6f, float unclipRatio = 1.5f, int minSize = 3, int maxCandidates = 1000)
    {
        if (mapWidth <= 0 || mapHeight <= 0 || probabilities.Length < (long)mapWidth * mapHeight)
        {
            throw new ArgumentException("Probability map does not match its dimensions.");
        }

        var result = new List<TextQuad>();
        var hulls = ComponentHulls(probabilities, mapWidth, mapHeight, threshold);
        float widthScale = (float)((double)sourceWidth / mapWidth);
        float heightScale = (float)((double)sourceHeight / mapHeight);
        int count = Math.Min(hulls.Count, maxCandidates);
        for (int index = 0; index < count; index++)
        {
            var (box, shortSide) = MiniBox(MinAreaRect(hulls[hulls.Count - 1 - index]));
            if (shortSide < minSize)
            {
                continue;
            }

            float score = BoxScore(probabilities, mapWidth, mapHeight, box);
            if (boxThreshold > score)
            {
                continue;
            }

            var unclipped = Unclip(box, unclipRatio);
            (box, shortSide) = MiniBox(MinAreaRect(ConvexHull(unclipped)));
            if (shortSide < minSize + 2)
            {
                continue;
            }

            var corners = new QuadPoint[4];
            for (int i = 0; i < 4; i++)
            {
                // Python round() is banker's rounding; the product is float32 like the numpy array it comes from.
                float x = MathF.Round(box[i].X * widthScale, MidpointRounding.ToEven);
                float y = MathF.Round(box[i].Y * heightScale, MidpointRounding.ToEven);
                corners[i] = new QuadPoint(Math.Clamp(x, 0, sourceWidth), Math.Clamp(y, 0, sourceHeight));
            }

            result.Add(new TextQuad(corners, score));
        }

        return result;
    }

    /// <summary>
    /// Cuts the quad out of the image as an upright crop (the model card's <c>CropByQuadPoints</c>): min-area rectangle, perspective warp
    /// with bicubic sampling and replicated borders, then a counter-clockwise quarter turn when the result is at least 1.5x taller than wide.
    /// </summary>
    /// <param name="image">Source image.</param>
    /// <param name="quad">Quad whose corners are truncated to integers first.</param>
    /// <returns>Interleaved RGB bytes with the crop's width and height.</returns>
    public static (byte[] Rgb, int Width, int Height) Crop(ImageInput image, TextQuad quad)
    {
        image.Validate();
        var truncated = new QuadPoint[quad.Corners.Length];
        for (int i = 0; i < truncated.Length; i++)
        {
            truncated[i] = new QuadPoint((int)quad.Corners[i].X, (int)quad.Corners[i].Y);
        }

        var points = BoxPoints(MinAreaRect(ConvexHull(truncated)));
        for (int i = 1; i < 4; i++)
        {
            // Stable insertion sort by x, like Python's sorted(key=x[0]).
            var p = points[i];
            int j = i - 1;
            while (j >= 0 && points[j].X > p.X)
            {
                points[j + 1] = points[j];
                j--;
            }

            points[j + 1] = p;
        }

        int a = points[1].Y > points[0].Y ? 0 : 1;
        int d = points[1].Y > points[0].Y ? 1 : 0;
        int b = points[3].Y > points[2].Y ? 2 : 3;
        int c = points[3].Y > points[2].Y ? 3 : 2;
        QuadPoint[] box = [points[a], points[b], points[c], points[d]];

        int width = Math.Max(1, (int)Math.Max(Distance(box[0], box[1]), Distance(box[2], box[3])));
        int height = Math.Max(1, (int)Math.Max(Distance(box[0], box[3]), Distance(box[1], box[2])));

        var warped = Warp(image, box, width, height);
        if ((float)height / width >= 1.5f)
        {
            // np.rot90: counter-clockwise, new[i, j] = old[j, width - 1 - i]; the result is height wide and width tall.
            var rotated = new byte[warped.Length];
            for (int i = 0; i < width; i++)
            {
                for (int j = 0; j < height; j++)
                {
                    Array.Copy(warped, 3 * (j * width + (width - 1 - i)), rotated, 3 * (i * height + j), 3);
                }
            }

            return (rotated, height, width);
        }

        return (warped, width, height);
    }

    // ---- connected components ----

    /// <summary>
    /// Convex hulls of the 8-connected components of <c>p &gt; threshold</c>, in raster order of each component's first pixel. The hull of a
    /// component's pixels equals the hull of its outer contour. cv2.findContours(RETR_LIST) would also list the contours of holes; they are
    /// ignored here (they are small and never pass the size and score checks of a text region anyway).
    /// </summary>
    private static List<QuadPoint[]> ComponentHulls(ReadOnlySpan<float> prob, int w, int h, float threshold)
    {
        var visited = new bool[w * h];
        var stack = new int[w * h];
        var rowMin = new int[h];
        var rowMax = new int[h];
        var hulls = new List<QuadPoint[]>();
        for (int start = 0; start < visited.Length; start++)
        {
            if (visited[start] || !(prob[start] > threshold))
            {
                continue;
            }

            int top = start / w, bottom = top;
            Array.Fill(rowMin, int.MaxValue, top, h - top);
            Array.Fill(rowMax, int.MinValue, top, h - top);
            int sp = 0;
            stack[sp++] = start;
            visited[start] = true;
            while (sp > 0)
            {
                int p = stack[--sp];
                int y = p / w, x = p - y * w;
                if (x < rowMin[y])
                {
                    rowMin[y] = x;
                }
                if (x > rowMax[y])
                {
                    rowMax[y] = x;
                }
                if (y > bottom)
                {
                    bottom = y;
                }
                for (int ny = Math.Max(0, y - 1); ny <= Math.Min(h - 1, y + 1); ny++)
                {
                    for (int nx = Math.Max(0, x - 1); nx <= Math.Min(w - 1, x + 1); nx++)
                    {
                        int q = ny * w + nx;
                        if (!visited[q] && prob[q] > threshold)
                        {
                            visited[q] = true;
                            stack[sp++] = q;
                        }
                    }
                }
            }

            var extremes = new List<QuadPoint>();
            for (int y = top; y <= bottom; y++)
            {
                if (rowMin[y] != int.MaxValue)
                {
                    extremes.Add(new QuadPoint(rowMin[y], y));
                    extremes.Add(new QuadPoint(rowMax[y], y));
                }
            }

            hulls.Add(ConvexHull(extremes.ToArray()));
        }

        return hulls;
    }

    /// <summary>Andrew's monotone chain; output starts at the smallest (x, y) point and turns left in raw coordinates, like cv2.convexHull(clockwise: false).</summary>
    internal static QuadPoint[] ConvexHull(QuadPoint[] points)
    {
        var sorted = (QuadPoint[])points.Clone();
        Array.Sort(sorted, static (p, q) => p.X != q.X ? p.X.CompareTo(q.X) : p.Y.CompareTo(q.Y));
        int n = 0;
        for (int i = 0; i < sorted.Length; i++)
        {
            if (n == 0 || sorted[i] != sorted[n - 1])
            {
                sorted[n++] = sorted[i];
            }
        }

        if (n < 3)
        {
            return sorted[..n];
        }

        var hull = new QuadPoint[2 * n];
        int k = 0;
        for (int i = 0; i < n; i++)
        {
            while (k >= 2 && Cross(hull[k - 2], hull[k - 1], sorted[i]) <= 0)
            {
                k--;
            }
            hull[k++] = sorted[i];
        }

        for (int i = n - 2, t = k + 1; i >= 0; i--)
        {
            while (k >= t && Cross(hull[k - 2], hull[k - 1], sorted[i]) <= 0)
            {
                k--;
            }
            hull[k++] = sorted[i];
        }

        return hull[..(k - 1)];
    }

    private static double Cross(QuadPoint o, QuadPoint a, QuadPoint b) =>
        ((double)a.X - o.X) * ((double)b.Y - o.Y) - ((double)a.Y - o.Y) * ((double)b.X - o.X);

    // ---- min-area rectangle ----

    /// <summary>
    /// cv2.minAreaRect for a convex hull (as produced by <see cref="ConvexHull"/>): rotating calipers in float32, so the rectangle (and with
    /// <see cref="BoxPoints"/> its corner order) matches OpenCV including ties between equal-area orientations.
    /// </summary>
    internal static RotatedRect MinAreaRect(QuadPoint[] hull)
    {
        int n = hull.Length;
        if (n == 0)
        {
            return default;
        }

        if (n == 1)
        {
            return new RotatedRect(hull[0].X, hull[0].Y, 0, 0, 0);
        }

        if (n == 2)
        {
            double dx = hull[1].X - hull[0].X, dy = hull[1].Y - hull[0].Y;
            float angle2 = (float)Math.Atan2(dy, dx);
            return new RotatedRect((hull[0].X + hull[1].X) * 0.5f, (hull[0].Y + hull[1].Y) * 0.5f,
                (float)Math.Sqrt(dx * dx + dy * dy), 0, (float)(angle2 * 180 / Math.PI));
        }

        var vect = new QuadPoint[n];
        var invLength = new float[n];
        int left = 0, bottom = 0, right = 0, top = 0;
        float leftX = hull[0].X, rightX = hull[0].X, topY = hull[0].Y, bottomY = hull[0].Y;
        for (int i = 0; i < n; i++)
        {
            var p0 = hull[i];
            if (p0.X < leftX)
            {
                leftX = p0.X;
                left = i;
            }
            if (p0.X > rightX)
            {
                rightX = p0.X;
                right = i;
            }
            if (p0.Y > topY)
            {
                topY = p0.Y;
                top = i;
            }
            if (p0.Y < bottomY)
            {
                bottomY = p0.Y;
                bottom = i;
            }
            var p1 = hull[(i + 1) % n];
            double dx = (double)p1.X - p0.X, dy = (double)p1.Y - p0.Y;
            vect[i] = new QuadPoint((float)dx, (float)dy);
            invLength[i] = (float)(1.0 / Math.Sqrt(dx * dx + dy * dy));
        }

        float orientation = 0;
        {
            double ax = vect[n - 1].X, ay = vect[n - 1].Y;
            for (int i = 0; i < n; i++)
            {
                double bx = vect[i].X, by = vect[i].Y;
                double convexity = ax * by - ay * bx;
                if (convexity != 0)
                {
                    orientation = convexity > 0 ? 1f : -1f;
                    break;
                }

                ax = bx;
                ay = by;
            }
        }

        float baseA = orientation, baseB = 0;
        Span<int> seq = [bottom, right, top, left];
        float minArea = float.MaxValue;
        int bestLeft = 0, bestBottom = 0;
        float bestA = 0, bestB = 0, bestWidth = 0, bestHeight = 0;
        for (int k = 0; k < n; k++)
        {
            // Caliper directions: the base vector rotated in quarter turns.
            Span<float> rx = [baseA, -baseB, -baseA, baseB];
            Span<float> ry = [baseB, baseA, -baseB, -baseA];
            int main = 0;
            float maxCos = -float.MaxValue;
            for (int i = 0; i < 4; i++)
            {
                var v = vect[seq[i]];
                float cos = (rx[i] * v.X + ry[i] * v.Y) * invLength[seq[i]];
                if (cos > maxCos)
                {
                    maxCos = cos;
                    main = i;
                }
            }

            int pindex = seq[main];
            float leadX = vect[pindex].X * invLength[pindex];
            float leadY = vect[pindex].Y * invLength[pindex];
            switch (main)
            {
                case 0: baseA = leadX; baseB = leadY; break;
                case 1: baseA = leadY; baseB = -leadX; break;
                case 2: baseA = -leadX; baseB = -leadY; break;
                default: baseA = -leadY; baseB = leadX; break;
            }

            seq[main] = seq[main] + 1 == n ? 0 : seq[main] + 1;

            float dxw = hull[seq[1]].X - hull[seq[3]].X;
            float dyw = hull[seq[1]].Y - hull[seq[3]].Y;
            float width = dxw * baseA + dyw * baseB;
            float dxh = hull[seq[2]].X - hull[seq[0]].X;
            float dyh = hull[seq[2]].Y - hull[seq[0]].Y;
            float height = -dxh * baseB + dyh * baseA;
            float area = width * height;
            if (area <= minArea)
            {
                minArea = area;
                bestLeft = seq[3];
                bestBottom = seq[0];
                bestA = baseA;
                bestB = baseB;
                bestWidth = width;
                bestHeight = height;
            }
        }

        float a1 = bestA, b1 = bestB, a2 = -bestB, b2 = bestA;
        float c1 = a1 * hull[bestLeft].X + hull[bestLeft].Y * b1;
        float c2 = a2 * hull[bestBottom].X + hull[bestBottom].Y * b2;
        float idet = 1f / (a1 * b2 - a2 * b1);
        float px = (c1 * b2 - c2 * b1) * idet;
        float py = (a1 * c2 - a2 * c1) * idet;
        float o1x = a1 * bestWidth, o1y = b1 * bestWidth;
        float o2x = a2 * bestHeight, o2y = b2 * bestHeight;
        float cx = px + (o1x + o2x) * 0.5f;
        float cy = py + (o1y + o2y) * 0.5f;
        float w = (float)Math.Sqrt((double)o1x * o1x + (double)o1y * o1y);
        float hh = (float)Math.Sqrt((double)o2x * o2x + (double)o2y * o2y);
        float degrees = (float)((float)Math.Atan2(o1y, o1x) * 180 / Math.PI);

        // OpenCV reports the angle in [-90, 0); a quarter turn swaps width and height.
        while (degrees >= 0)
        {
            degrees -= 90;
            (w, hh) = (hh, w);
        }

        while (degrees < -90)
        {
            degrees += 90;
            (w, hh) = (hh, w);
        }

        return new RotatedRect(cx, cy, w, hh, degrees);
    }

    /// <summary>cv2.boxPoints: the four corners of a rotated rectangle, in OpenCV's order.</summary>
    internal static QuadPoint[] BoxPoints(RotatedRect r)
    {
        float angle = r.Angle * (float)(Math.PI / 180);
        float b = (float)Math.Cos(angle) * 0.5f;
        float a = (float)Math.Sin(angle) * 0.5f;
        float x0 = r.CenterX - a * r.Height - b * r.Width;
        float y0 = r.CenterY + b * r.Height - a * r.Width;
        float x1 = r.CenterX + a * r.Height - b * r.Width;
        float y1 = r.CenterY - b * r.Height - a * r.Width;
        return
        [
            new QuadPoint(x0, y0),
            new QuadPoint(x1, y1),
            new QuadPoint(2 * r.CenterX - x0, 2 * r.CenterY - y0),
            new QuadPoint(2 * r.CenterX - x1, 2 * r.CenterY - y1),
        ];
    }

    /// <summary><c>_get_mini_boxes</c>: the rectangle's corners ordered top-left, top-right, bottom-right, bottom-left, and its short side.</summary>
    private static (QuadPoint[] Box, float ShortSide) MiniBox(RotatedRect rect)
    {
        var points = BoxPoints(rect);
        for (int i = 1; i < 4; i++)
        {
            var p = points[i];
            int j = i - 1;
            while (j >= 0 && points[j].X > p.X)
            {
                points[j + 1] = points[j];
                j--;
            }

            points[j + 1] = p;
        }

        int i1 = points[1].Y > points[0].Y ? 0 : 1;
        int i4 = points[1].Y > points[0].Y ? 1 : 0;
        int i2 = points[3].Y > points[2].Y ? 2 : 3;
        int i3 = points[3].Y > points[2].Y ? 3 : 2;
        return ([points[i1], points[i2], points[i3], points[i4]], Math.Min(rect.Width, rect.Height));
    }

    // ---- scoring and unclipping ----

    /// <summary>
    /// <c>_get_box_score</c>: mean probability inside the quad, rasterised like cv2.fillPoly on int32-truncated points (boundary pixels included)
    /// within the quad's clamped bounding box.
    /// </summary>
    private static float BoxScore(ReadOnlySpan<float> prob, int w, int h, QuadPoint[] box)
    {
        float minX = box.Min(p => p.X), maxX = box.Max(p => p.X), minY = box.Min(p => p.Y), maxY = box.Max(p => p.Y);
        int x0 = Math.Clamp((int)Math.Floor(minX), 0, w - 1);
        int x1 = Math.Clamp((int)Math.Ceiling(maxX), 0, w - 1);
        int y0 = Math.Clamp((int)Math.Floor(minY), 0, h - 1);
        int y1 = Math.Clamp((int)Math.Ceiling(maxY), 0, h - 1);
        int mh = y1 - y0 + 1, mw = x1 - x0 + 1;
        var lo = new int[mh];
        var hi = new int[mh];
        Array.Fill(lo, int.MaxValue);
        Array.Fill(hi, int.MinValue);
        var pts = new (int X, int Y)[4];
        for (int i = 0; i < 4; i++)
        {
            pts[i] = ((int)(box[i].X - x0), (int)(box[i].Y - y0));
        }

        for (int i = 0; i < 4; i++)
        {
            Bresenham(pts[i], pts[(i + 1) % 4], mh, lo, hi);
        }

        double sum = 0;
        long count = 0;
        for (int y = 0; y < mh; y++)
        {
            if (lo[y] > hi[y])
            {
                continue;
            }

            int from = Math.Max(0, lo[y]), to = Math.Min(mw - 1, hi[y]);
            for (int x = from; x <= to; x++)
            {
                sum += prob[(y0 + y) * w + x0 + x];
                count++;
            }
        }

        return count == 0 ? 0 : (float)(sum / count);
    }

    private static void Bresenham((int X, int Y) a, (int X, int Y) b, int rows, int[] lo, int[] hi)
    {
        int dx = Math.Abs(b.X - a.X), dy = Math.Abs(b.Y - a.Y);
        int sx = a.X < b.X ? 1 : -1, sy = a.Y < b.Y ? 1 : -1;
        int err = dx - dy, x = a.X, y = a.Y;
        while (true)
        {
            if ((uint)y < (uint)rows)
            {
                if (x < lo[y])
                {
                    lo[y] = x;
                }
                if (x > hi[y])
                {
                    hi[y] = x;
                }
            }

            if (x == b.X && y == b.Y)
            {
                break;
            }

            int e2 = 2 * err;
            if (e2 > -dy)
            {
                err -= dy;
                x += sx;
            }
            if (e2 < dx)
            {
                err += dx;
                y += sy;
            }
        }
    }

    /// <summary><c>_unclip</c>: offsets every edge outwards by <c>area * ratio / perimeter</c> and intersects neighbouring shifted edges.</summary>
    private static QuadPoint[] Unclip(QuadPoint[] polygon, float ratio)
    {
        int n = polygon.Length;
        double perimeter = 0, area2 = 0;
        for (int i = 0; i < n; i++)
        {
            var p = polygon[i];
            var q = polygon[(i + 1) % n];
            double dx = (double)q.X - p.X, dy = (double)q.Y - p.Y;
            perimeter += Math.Sqrt(dx * dx + dy * dy);
            area2 += (double)p.X * q.Y - (double)q.X * p.Y;
        }

        float offset = (float)(Math.Abs(area2) * 0.5 * ratio / perimeter);
        bool counterClockwise = area2 > 0;

        var dir = new QuadPoint[n];
        var normal = new QuadPoint[n];
        var shifted = new QuadPoint[n];
        for (int i = 0; i < n; i++)
        {
            var p = polygon[i];
            var q = polygon[(i + 1) % n];
            float ex = q.X - p.X, ey = q.Y - p.Y;
            float length = MathF.Sqrt(ex * ex + ey * ey);
            float inv = Math.Max(length, 1e-6f);
            dir[i] = new QuadPoint(ex / inv, ey / inv);
            normal[i] = counterClockwise ? new QuadPoint(dir[i].Y, -dir[i].X) : new QuadPoint(-dir[i].Y, dir[i].X);
            shifted[i] = new QuadPoint(p.X + offset * normal[i].X, p.Y + offset * normal[i].Y);
        }

        var result = new QuadPoint[n];
        for (int i = 0; i < n; i++)
        {
            int prev = (i + n - 1) % n;
            float cross = dir[prev].X * dir[i].Y - dir[prev].Y * dir[i].X;
            if (MathF.Abs(cross) < 1e-6f)
            {
                result[i] = new QuadPoint(
                    polygon[i].X + 0.5f * offset * (normal[prev].X + normal[i].X),
                    polygon[i].Y + 0.5f * offset * (normal[prev].Y + normal[i].Y));
                continue;
            }

            float vx = shifted[i].X - shifted[prev].X, vy = shifted[i].Y - shifted[prev].Y;
            float t = (vx * dir[i].Y - vy * dir[i].X) / cross;
            result[i] = new QuadPoint(shifted[prev].X + dir[prev].X * t, shifted[prev].Y + dir[prev].Y * t);
        }

        return result;
    }

    // ---- perspective crop ----

    private static float Distance(QuadPoint a, QuadPoint b)
    {
        float dx = a.X - b.X, dy = a.Y - b.Y;
        return MathF.Sqrt(dx * dx + dy * dy);
    }

    /// <summary>cv2.getPerspectiveTransform + warpPerspective(INTER_CUBIC, BORDER_REPLICATE) of the quad onto a width x height rectangle.</summary>
    private static byte[] Warp(ImageInput image, QuadPoint[] box, int width, int height)
    {
        double[] dstX = [0, width, width, 0];
        double[] dstY = [0, 0, height, height];
        var m = new double[8, 9];
        for (int i = 0; i < 4; i++)
        {
            double x = box[i].X, y = box[i].Y;
            double[] row0 = [x, y, 1, 0, 0, 0, -dstX[i] * x, -dstX[i] * y, dstX[i]];
            double[] row1 = [0, 0, 0, x, y, 1, -dstY[i] * x, -dstY[i] * y, dstY[i]];
            for (int j = 0; j < 9; j++)
            {
                m[i, j] = row0[j];
                m[i + 4, j] = row1[j];
            }
        }

        var h = SolveLinear(m);
        double[] fwd = [h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1];
        var inv = Invert3x3(fwd);

        var output = new byte[3 * width * height];
        var src = image.Rgb.Span;
        const double A = -0.75;
        Span<double> wx = stackalloc double[4];
        Span<double> wy = stackalloc double[4];
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                double den = inv[6] * x + inv[7] * y + inv[8];
                den = den != 0 ? 1.0 / den : 0;
                double sx = (inv[0] * x + inv[1] * y + inv[2]) * den;
                double sy = (inv[3] * x + inv[4] * y + inv[5]) * den;
                // OpenCV quantises source coordinates to 1/32 pixel.
                long qx = (long)Math.Round(sx * 32), qy = (long)Math.Round(sy * 32);
                int ix = (int)Math.Floor(qx / 32.0), iy = (int)Math.Floor(qy / 32.0);
                double fx = (qx - 32L * ix) / 32.0, fy = (qy - 32L * iy) / 32.0;
                CubicWeights(fx, A, wx);
                CubicWeights(fy, A, wy);
                for (int ch = 0; ch < 3; ch++)
                {
                    double acc = 0;
                    for (int j = 0; j < 4; j++)
                    {
                        int yy = Math.Clamp(iy - 1 + j, 0, image.Height - 1);
                        double rowAcc = 0;
                        for (int i = 0; i < 4; i++)
                        {
                            int xx = Math.Clamp(ix - 1 + i, 0, image.Width - 1);
                            rowAcc += wx[i] * src[3 * (yy * image.Width + xx) + ch];
                        }

                        acc += wy[j] * rowAcc;
                    }

                    output[3 * (y * width + x) + ch] = (byte)Math.Clamp((int)Math.Round(acc), 0, 255);
                }
            }
        }

        return output;
    }

    private static void CubicWeights(double t, double a, Span<double> w)
    {
        w[0] = ((a * (t + 1) - 5 * a) * (t + 1) + 8 * a) * (t + 1) - 4 * a;
        w[1] = ((a + 2) * t - (a + 3)) * t * t + 1;
        w[2] = ((a + 2) * (1 - t) - (a + 3)) * (1 - t) * (1 - t) + 1;
        w[3] = 1 - w[0] - w[1] - w[2];
    }

    private static double[] SolveLinear(double[,] m)
    {
        const int N = 8;
        for (int col = 0; col < N; col++)
        {
            int pivot = col;
            for (int r = col + 1; r < N; r++)
            {
                if (Math.Abs(m[r, col]) > Math.Abs(m[pivot, col]))
                {
                    pivot = r;
                }
            }

            if (pivot != col)
            {
                for (int j = 0; j <= N; j++)
                {
                    (m[col, j], m[pivot, j]) = (m[pivot, j], m[col, j]);
                }
            }

            double diag = m[col, col];
            if (diag == 0)
            {
                continue;
            }

            for (int r = 0; r < N; r++)
            {
                if (r == col)
                {
                    continue;
                }
                double f = m[r, col] / diag;
                for (int j = col; j <= N; j++)
                {
                    m[r, j] -= f * m[col, j];
                }
            }
        }

        var x = new double[N];
        for (int i = 0; i < N; i++)
        {
            x[i] = m[i, i] != 0 ? m[i, N] / m[i, i] : 0;
        }

        return x;
    }

    private static double[] Invert3x3(double[] a)
    {
        double c00 = a[4] * a[8] - a[5] * a[7], c01 = a[5] * a[6] - a[3] * a[8], c02 = a[3] * a[7] - a[4] * a[6];
        double det = a[0] * c00 + a[1] * c01 + a[2] * c02;
        double s = det != 0 ? 1 / det : 0;
        return
        [
            c00 * s, (a[2] * a[7] - a[1] * a[8]) * s, (a[1] * a[5] - a[2] * a[4]) * s,
            c01 * s, (a[0] * a[8] - a[2] * a[6]) * s, (a[2] * a[3] - a[0] * a[5]) * s,
            c02 * s, (a[1] * a[6] - a[0] * a[7]) * s, (a[0] * a[4] - a[1] * a[3]) * s,
        ];
    }
}
