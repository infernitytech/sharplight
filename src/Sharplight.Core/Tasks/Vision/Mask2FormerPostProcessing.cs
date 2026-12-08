namespace Sharplight.Vision;

/// <summary>
/// Host-side instance and panoptic post-processing of mask-classification outputs, a port of transformers' Mask2Former image processor
/// (<c>post_process_instance_segmentation</c>, <c>post_process_panoptic_segmentation</c> with <c>compute_segments</c>). transformers resamples the mask logits to
/// 384 x 384, the size of every released processor; here that is the model's (square) input size. OneFormer's processor (<see cref="QueryOutputs.Direct"/>, #970)
/// resamples the masks from their own resolution straight to the target size and gives instances as non-overlapping segments (<see cref="OneFormerInstances"/>).
/// </summary>
internal static class Mask2FormerPostProcessing
{
    /// <summary>The outputs of one run of <c>segment_queries</c>.</summary>
    /// <param name="Queries">Number of queries Q.</param>
    /// <param name="Classes">Number of real classes K (the logits have K + 1 columns, the last "no object").</param>
    /// <param name="ClassLogits">[Q, K + 1].</param>
    /// <param name="MaskLogits">[Q, MaskHeight, MaskWidth].</param>
    /// <param name="MaskWidth">Width of the mask logits.</param>
    /// <param name="MaskHeight">Height of the mask logits.</param>
    /// <param name="InputSize">The side of the square the masks are first resampled to (Mask2Former: the square input size, transformers' 384).</param>
    /// <param name="Direct">OneFormer: the masks go from their own resolution (not square for an aspect-preserving input, #1863) to the target size, without
    /// the resample to the input size.</param>
    public sealed record QueryOutputs(int Queries, int Classes, float[] ClassLogits, float[] MaskLogits, int MaskWidth, int MaskHeight, int InputSize, bool Direct = false)
    {
        /// <summary>The width of the maps that are resampled to the target size: the input size, or the mask width for <see cref="Direct"/>.</summary>
        public int SourceWidth => Direct ? MaskWidth : InputSize;

        /// <summary>The height of the maps that are resampled to the target size: the input size, or the mask height for <see cref="Direct"/>.</summary>
        public int SourceHeight => Direct ? MaskHeight : InputSize;
    }

    /// <summary><c>post_process_instance_segmentation</c> with the image size as target size, best score first.</summary>
    public static ObjectDetectionResult Instances(QueryOutputs o, int width, int height, ObjectDetectionOptions options, IReadOnlyList<string> names, BufferPool? pool = null)
    {
        pool ??= BufferPool.Shared;
        int k = o.Classes;
        var probs = new float[o.Queries * k];
        for (int q = 0; q < o.Queries; q++)
        {
            Softmax(o.ClassLogits.AsSpan(q * (k + 1), k + 1), out var row);
            row.AsSpan(0, k).CopyTo(probs.AsSpan(q * k, k));
        }

        // scores.flatten().topk(num_queries): the best (query, class) pairs, a query possibly more than once.
        int take = Math.Min(o.Queries, probs.Length);
        var order = Enumerable.Range(0, probs.Length).OrderByDescending(i => probs[i]).ThenBy(i => i).Take(take).ToArray();
        int side = o.InputSize;
        var masks = new Dictionary<int, (bool[] Pixels, float MaskScore)>();
        foreach (int q in order.Select(i => i / k).Distinct())
        {
            masks[q] = default;
        }

        Parallel.ForEach(masks.Keys.ToArray(), q =>
        {
            var up = Upsample(o, q);
            var binary = new bool[up.Length];
            double sum = 0;
            int count = 0;
            for (int i = 0; i < up.Length; i++)
            {
                if (up[i] > 0)
                {
                    binary[i] = true;
                    sum += Sigmoid(up[i]);
                    count++;
                }
            }

            lock (masks)
            {
                masks[q] = (binary, (float)(sum / (count + 1e-6)));
            }
        });

        var objects = new List<DetectedObject>();
        var xs = NearestIndices(side, width);
        var ys = NearestIndices(side, height);
        foreach (int index in order)
        {
            int q = index / k;
            int label = index % k;
            var (binary, maskScore) = masks[q];
            float score = probs[index] * maskScore;
            if (score < (options.ScoreThreshold ?? ObjectDetectionOptions.DefaultScoreThreshold))
            {
                continue;
            }

            // The mask at the image size (nearest), its box; transformers drops masks that are empty there.
            var mask = pool.Rent<bool>(width * height);
            var pixels = mask.Span;
            pixels.Clear();
            int x1 = int.MaxValue, y1 = int.MaxValue, x2 = -1, y2 = -1;
            for (int y = 0; y < height; y++)
            {
                int row = ys[y] * side;
                for (int x = 0; x < width; x++)
                {
                    if (binary[row + xs[x]])
                    {
                        pixels[y * width + x] = true;
                        x1 = Math.Min(x1, x);
                        x2 = Math.Max(x2, x);
                        y1 = Math.Min(y1, y);
                        y2 = Math.Max(y2, y);
                    }
                }
            }

            if (x2 < 0 || !options.IncludeMasks)
            {
                mask.Dispose();
            }

            if (x2 < 0)
            {
                continue;
            }

            var box = new BoundingBox(x1, y1, x2 + 1, y2 + 1);
            objects.Add(new DetectedObject(label, NameOf(names, label), score, box, options.IncludeMasks ? new SegmentMask(width, height, mask, score) : null));
        }

        objects.Sort((a, b) => b.Score.CompareTo(a.Score));
        int maxDetections = options.MaxDetections ?? ObjectDetectionOptions.DefaultMaxDetections;
        if (maxDetections > 0 && objects.Count > maxDetections)
        {
            foreach (var dropped in objects.Skip(maxDetections))
            {
                dropped.Mask?.Dispose();
            }

            objects.RemoveRange(maxDetections, objects.Count - maxDetections);
        }

        return new ObjectDetectionResult(objects);
    }

    /// <summary><c>post_process_panoptic_segmentation</c> with a target size of <paramref name="width"/> x <paramref name="height"/>.</summary>
    public static PanopticSegmentationResult Panoptic(QueryOutputs o, int width, int height, PanopticSegmentationOptions options, IReadOnlyList<string> names, BufferPool? pool = null)
    {
        pool ??= BufferPool.Shared;
        int k = o.Classes;

        // remove_low_and_no_objects: the queries whose best class (null class included) is real and scores above the threshold.
        var kept = new List<(int Query, int Label, float Score)>();
        for (int q = 0; q < o.Queries; q++)
        {
            Softmax(o.ClassLogits.AsSpan(q * (k + 1), k + 1), out var row);
            int best = 0;
            for (int c = 1; c <= k; c++)
            {
                if (row[c] > row[best])
                {
                    best = c;
                }
            }

            if (best != k && row[best] > (options.ScoreThreshold ?? PanopticSegmentationOptions.DefaultScoreThreshold))
            {
                kept.Add((q, best, row[best]));
            }
        }

        var probs = new float[kept.Count][];
        Parallel.For(0, kept.Count, j =>
        {
            var up = SourceMap(o, kept[j].Query);
            for (int i = 0; i < up.Length; i++)
            {
                up[i] = Sigmoid(up[i]);
            }

            probs[j] = up;
        });

        var (ids, segments) = ComputeSegments(probs, o.SourceWidth, o.SourceHeight, [.. kept.Select(e => (e.Label, e.Score))], width, height, options.MaskThreshold ?? PanopticSegmentationOptions.DefaultMaskThreshold,
            options.OverlapThreshold ?? PanopticSegmentationOptions.DefaultOverlapThreshold, options.FuseClasses, names, pool);
        return new PanopticSegmentationResult(width, height, ids, segments, names);
    }

    /// <summary>
    /// OneFormer's <c>post_process_instance_segmentation</c> (task "instance", demo mode): the best (query, class) pairs as in <see cref="Instances"/>, those
    /// above <see cref="ObjectDetectionOptions.ScoreThreshold"/>, turned into non-overlapping segments by <c>compute_segments</c> over the mask logits (mask
    /// threshold 0.5, overlap 0.8, nothing fused); each segment is an instance with its class probability as score, its mask and the box around it.
    /// </summary>
    public static ObjectDetectionResult OneFormerInstances(QueryOutputs o, int width, int height, ObjectDetectionOptions options, IReadOnlyList<string> names, BufferPool? pool = null)
    {
        pool ??= BufferPool.Shared;
        int k = o.Classes;
        var probs = new float[o.Queries * k];
        for (int q = 0; q < o.Queries; q++)
        {
            Softmax(o.ClassLogits.AsSpan(q * (k + 1), k + 1), out var row);
            row.AsSpan(0, k).CopyTo(probs.AsSpan(q * k, k));
        }

        // topk(num_queries) of the flattened scores; compute_segments then visits them in that (descending) order.
        var order = Enumerable.Range(0, probs.Length).OrderByDescending(i => probs[i]).ThenBy(i => i).Take(Math.Min(o.Queries, probs.Length))
            .Where(i => probs[i] > (options.ScoreThreshold ?? ObjectDetectionOptions.DefaultScoreThreshold)).ToArray();
        if (order.Length == 0)
        {
            return new ObjectDetectionResult([]);
        }

        var logits = new Dictionary<int, float[]>();
        foreach (int q in order.Select(i => i / k).Distinct())
        {
            logits[q] = SourceMap(o, q);
        }

        // The mask logits (not probabilities) are what transformers passes to compute_segments here.
        var maps = order.Select(i => logits[i / k]).ToArray();
        var (ids, segments) = ComputeSegments(maps, o.SourceWidth, o.SourceHeight, [.. order.Select(i => (i % k, probs[i]))], width, height, 0.5f, 0.8f, [], names, pool);
        using var idOwner = ids;
        var idMap = ids.Span;
        var boxes = segments.ToDictionary(s => s.Id, _ => (X1: int.MaxValue, Y1: int.MaxValue, X2: -1, Y2: -1));
        for (int y = 0; y < height; y++)
        {
            for (int x = 0; x < width; x++)
            {
                int id = idMap[y * width + x];
                if (id != 0)
                {
                    var b = boxes[id];
                    boxes[id] = (Math.Min(b.X1, x), Math.Min(b.Y1, y), Math.Max(b.X2, x), Math.Max(b.Y2, y));
                }
            }
        }

        var objects = new List<DetectedObject>();
        foreach (var segment in segments)
        {
            var b = boxes[segment.Id];
            SegmentMask? mask = null;
            if (options.IncludeMasks)
            {
                var owner = pool.Rent<bool>(width * height);
                var pixels = owner.Span;
                for (int i = 0; i < pixels.Length; i++)
                {
                    pixels[i] = idMap[i] == segment.Id;
                }

                mask = new SegmentMask(width, height, owner, segment.Score);
            }

            objects.Add(new DetectedObject(segment.ClassIndex, segment.Label, segment.Score, new BoundingBox(b.X1, b.Y1, b.X2 + 1, b.Y2 + 1), mask));
        }

        objects.Sort((a, b) => b.Score.CompareTo(a.Score));
        int maxDetections = options.MaxDetections ?? ObjectDetectionOptions.DefaultMaxDetections;
        if (maxDetections > 0 && objects.Count > maxDetections)
        {
            foreach (var dropped in objects.Skip(maxDetections))
            {
                dropped.Mask?.Dispose();
            }

            objects.RemoveRange(maxDetections, objects.Count - maxDetections);
        }

        return new ObjectDetectionResult(objects);
    }

    // compute_segments: the maps [sourceHeight x sourceWidth] resampled bilinearly to the target size, times the entry's score; every pixel goes to the entry with the highest
    // product. Computed row by row (the target-size maps of all entries would not fit for large images). Returns the segment id per pixel and the segments.
    private static (PooledBuffer<int> Ids, List<PanopticSegment> Segments) ComputeSegments(float[][] maps, int sourceWidth, int sourceHeight, (int Label, float Score)[] kept, int width, int height,
        float maskThreshold, float overlapThreshold, IReadOnlyCollection<int> fuseClasses, IReadOnlyList<string> names, BufferPool pool)
    {
        var idOwner = pool.Rent<int>(width * height);
        if (kept.Length == 0)
        {
            idOwner.Span.Clear();
            return (idOwner, []);
        }

        var ids = idOwner.Span;

        var (x0, x1, wx) = BilinearTaps(sourceWidth, width);
        var (y0, y1, wy) = BilinearTaps(sourceHeight, height);
        using var winnerOwner = pool.Rent<int>(width * height);
        var winner = MemoryArrays.Indexable(winnerOwner.Memory);
        var original = new long[kept.Length];
        Parallel.For(0, height, () => new long[kept.Length], (y, _, counts) =>
        {
            int r0 = y0[y] * sourceWidth;
            int r1 = y1[y] * sourceWidth;
            float fy = wy[y];
            for (int x = 0; x < width; x++)
            {
                float best = float.NegativeInfinity;
                int at = 0;
                for (int j = 0; j < maps.Length; j++)
                {
                    var p = maps[j];
                    float top = p[r0 + x0[x]] * (1 - wx[x]) + p[r0 + x1[x]] * wx[x];
                    float bottom = p[r1 + x0[x]] * (1 - wx[x]) + p[r1 + x1[x]] * wx[x];
                    float v = (top * (1 - fy) + bottom * fy) * kept[j].Score;
                    if (v >= maskThreshold)
                    {
                        counts[j]++;
                    }

                    if (v > best)
                    {
                        best = v;
                        at = j;
                    }
                }

                winner[y * width + x] = at;
            }

            return counts;
        }, counts =>
        {
            lock (original)
            {
                for (int j = 0; j < counts.Length; j++)
                {
                    original[j] += counts[j];
                }
            }
        });

        var won = new long[kept.Length];
        foreach (int j in winnerOwner.Span)
        {
            won[j]++;
        }

        // check_segment_validity and the id assignment, including transformers' reuse of a fused class's id (later new ids continue from that id).
        var segmentOf = new int[kept.Length];
        var entries = new List<(int Id, int Label, float Score, bool Fused)>();
        var fused = new Dictionary<int, int>();
        int current = 0;
        for (int j = 0; j < kept.Length; j++)
        {
            bool exists = won[j] > 0 && original[j] > 0 && (double)won[j] / original[j] > overlapThreshold;
            if (!exists)
            {
                continue;
            }

            int label = kept[j].Label;
            bool fuse = fuseClasses.Contains(label);
            current = fused.TryGetValue(label, out int id) ? id : current + 1;
            segmentOf[j] = current;
            entries.Add((current, label, kept[j].Score, fuse));
            if (fuse)
            {
                fused[label] = current;
            }
        }

        // segmentation[mask_k] = id in query order: a later query's id wins only on its own pixels, which are disjoint, so the order does not matter.
        var areas = new Dictionary<int, int>();
        for (int i = 0; i < ids.Length; i++)
        {
            int id = segmentOf[winner[i]];
            ids[i] = id;
            if (id != 0)
            {
                areas[id] = areas.GetValueOrDefault(id) + 1;
            }
        }

        return (idOwner, [.. entries.Select(e => new PanopticSegment(e.Id, e.Label, NameOf(names, e.Label), e.Score, e.Fused, areas.GetValueOrDefault(e.Id)))]);
    }

    private static string NameOf(IReadOnlyList<string> names, int label) => label < names.Count ? names[label] : $"class {label}";

    private static float Sigmoid(float x) => 1f / (1f + MathF.Exp(-x));

    // A query's mask logits as the map compute_segments resamples: at the input size, or as they are for OneFormer.
    private static float[] SourceMap(QueryOutputs o, int query)
    {
        int plane = o.MaskWidth * o.MaskHeight;
        return o.Direct ? o.MaskLogits.AsSpan(query * plane, plane).ToArray() : Upsample(o, query);
    }

    // A query's mask logits resampled to the input size (bilinear, half-pixel centers).
    private static float[] Upsample(QueryOutputs o, int query)
    {
        int plane = o.MaskWidth * o.MaskHeight;
        return PlaneResampling.Bilinear(o.MaskLogits.AsSpan(query * plane, plane).ToArray(), o.MaskWidth, o.MaskHeight, o.InputSize, o.InputSize);
    }

    private static void Softmax(ReadOnlySpan<float> logits, out float[] probs)
    {
        float max = float.NegativeInfinity;
        foreach (float v in logits)
        {
            max = Math.Max(max, v);
        }

        probs = new float[logits.Length];
        double sum = 0;
        for (int i = 0; i < logits.Length; i++)
        {
            probs[i] = MathF.Exp(logits[i] - max);
            sum += probs[i];
        }

        for (int i = 0; i < probs.Length; i++)
        {
            probs[i] = (float)(probs[i] / sum);
        }
    }

    // PyTorch's legacy "nearest": source index min(floor(i · in / out), in - 1).
    private static int[] NearestIndices(int source, int target)
    {
        var result = new int[target];
        float scale = (float)source / target;
        for (int i = 0; i < target; i++)
        {
            result[i] = Math.Min((int)MathF.Floor(i * scale), source - 1);
        }

        return result;
    }

    private static (int[] Low, int[] High, float[] Weight) BilinearTaps(int source, int target)
    {
        var low = new int[target];
        var high = new int[target];
        var weight = new float[target];
        float scale = (float)source / target;
        for (int i = 0; i < target; i++)
        {
            float f = Math.Max(0, (i + 0.5f) * scale - 0.5f);
            low[i] = Math.Min((int)f, source - 1);
            high[i] = Math.Min(low[i] + 1, source - 1);
            weight[i] = f - low[i];
        }

        return (low, high, weight);
    }
}
