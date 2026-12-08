using System.Buffers;
using System.IO.Compression;
using Sharplight.Imaging;
using Sharplight.Runtime;
using Sharplight.Tests;
using Sharplight.ThreeD;
using Sharplight.Video;
using Sharplight.Vision;
using Xunit;

namespace Sharplight.Core.Tests.Buffers;

/// <summary>
/// Buffer ownership of the vision / image / video / 3D area (#1514, docs/api/buffers/vision-image.md): the owner results return their pooled buffers on
/// <c>Dispose</c>, their views throw afterwards, results over caller memory own nothing, and image preprocessing (the area's hottest path) allocates no
/// image-sized arrays.
/// </summary>
public sealed class VisionBufferTests
{
    private static readonly ImageProcessorConfig Clip = new()
    {
        ResizeMode = ImageResizeMode.ShortestEdge,
        ShortestEdge = 224,
        CropWidth = 224,
        CropHeight = 224,
        Filter = ImageResampleFilter.Bicubic,
        Mean = [0.48145466f, 0.4578275f, 0.40821073f],
        Std = [0.26862954f, 0.26130258f, 0.27577711f],
    };

    [Fact]
    public void Preprocessed_planes_and_patches_go_back_to_the_pool()
    {
        var pool = new CountingBufferPool();
        var image = Gradient(64, 48);
        var processor = new ImageProcessor(Clip);
        var unpooled = processor.Process(image, new ArrayBufferPool());
        using (var processed = processor.Process(image, pool))
        {
            // The resized intermediate already went back; the planes are the result's.
            Assert.Equal(1, pool.Outstanding);
            Assert.Equal(unpooled.Planes.ToArray(), processed.Planes.ToArray());
            using (var patches = processed.Patchify(14, pool))
            {
                Assert.Equal(processed.GetPatchifyLength(14), patches.Length);
                var into = new float[patches.Length];
                Assert.Equal(patches.Length, processed.Patchify(14, into));
                Assert.Equal(into, patches.ToArray());
                Assert.Equal(2, pool.Outstanding);
            }

            Assert.Equal(1, pool.Outstanding);
            processed.Dispose();
            Assert.Throws<ObjectDisposedException>(() => processed.Planes);
        }

        Assert.Equal(0, pool.Outstanding);
    }

    [Fact]
    public void Images_from_planes_own_pooled_pixels_and_images_over_arrays_own_nothing()
    {
        var pool = new CountingBufferPool();
        var planes = Enumerable.Range(0, 3 * 4 * 2).Select(i => (i % 7) / 7f).ToArray();
        var image = RgbImage.FromPlanar(planes, 4, 2, 0f, 1f, pool);
        Assert.True(image.OwnsPixels);
        Assert.Equal(1, pool.Outstanding);
        var copy = image with { };
        image.Dispose();
        image.Dispose();
        Assert.Equal(0, pool.Outstanding);
        Assert.Throws<ObjectDisposedException>(() => image.Rgb);
        Assert.Throws<ObjectDisposedException>(() => copy.Rgb);

        var plain = new RgbImage(1, 1, new byte[] { 1, 2, 3 });
        Assert.False(plain.OwnsPixels);
        plain.Dispose();
        Assert.Equal([1, 2, 3], plain.Rgb.ToArray());
    }

    [Fact]
    public void Png_encoding_returns_an_owner_and_writes_into_a_caller_writer()
    {
        var pool = new CountingBufferPool();
        var image = Gradient(17, 9);
        byte[] reference;
        using (var stream = new MemoryStream())
        {
            PngCodec.Write(stream, image, CompressionLevel.Fastest);
            reference = stream.ToArray();
        }

        using (var png = PngCodec.Encode(image, CompressionLevel.Fastest, pool))
        {
            Assert.Equal(reference, png.ToArray());
            Assert.Equal(1, pool.Outstanding);
            using var decoded = PngCodec.Decode(png.Span);
            Assert.Equal(image.Rgb.ToArray(), decoded.Rgb.ToArray());
        }

        Assert.Equal(0, pool.Outstanding);
        var writer = new ArrayBufferWriter<byte>();
        PngCodec.Encode(image, writer, CompressionLevel.Fastest);
        Assert.Equal(reference, writer.WrittenSpan.ToArray());

        var alpha = Enumerable.Range(0, 17 * 9).Select(i => (byte)(i * 3)).ToArray();
        using (var rgba = PngCodec.EncodeRgba(image, alpha, CompressionLevel.Fastest, pool))
        {
            using var decoded = PngCodec.Decode(rgba.Span, out byte[]? decodedAlpha);
            Assert.Equal(image.Rgb.ToArray(), decoded.Rgb.ToArray());
            Assert.Equal(alpha, decodedAlpha);
        }

        Assert.Equal(0, pool.Outstanding);
    }

    [Fact]
    public void Maps_and_masks_go_back_to_the_pool()
    {
        var pool = new CountingBufferPool();
        var values = pool.Rent<float>(4);
        new[] { 0f, 1f, 2f, 4f }.CopyTo(values.Span);
        var depth = new DepthMap(2, 2, values);
        using (var gray = depth.ToGrayscale(pool))
        {
            Assert.Equal(new byte[] { 0, 64, 128, 255 }, gray.ToArray());
            Span<byte> into = stackalloc byte[4];
            Assert.Equal(4, depth.ToGrayscale(into));
            Assert.Equal(gray.ToArray(), into.ToArray());
        }

        depth.Dispose();
        Assert.Throws<ObjectDisposedException>(() => depth.Values);

        var labels = pool.Rent<int>(4);
        new[] { 0, 1, 1, 2 }.CopyTo(labels.Span);
        var semantic = new SemanticSegmentationResult(2, 2, labels, ["a", "b", "c"]);
        var logits = pool.Rent<float>(3);
        semantic = semantic with { Logits = logits.Memory };
        semantic.Adopt(logits);
        using (var mask = semantic.Mask(1, pool))
        {
            Assert.Equal(new byte[] { 0, 255, 255, 0 }, mask.ToArray());
        }

        Assert.Equal(2, pool.Outstanding);
        semantic.Dispose();
        Assert.Equal(0, pool.Outstanding);

        var ids = pool.Rent<int>(2);
        ids.Span.Fill(5);
        using (var panoptic = new PanopticSegmentationResult(2, 1, ids, [], []))
        {
            Span<byte> mask = stackalloc byte[2];
            panoptic.Mask(5, mask);
            Assert.Equal(new byte[] { 255, 255 }, mask.ToArray());
        }

        var pixels = pool.Rent<bool>(2);
        pixels.Span.Fill(true);
        var segmentation = new ImageSegmentationResult([new SegmentMask(2, 1, pixels, 0.9f)], 1f);
        Assert.Equal(2, segmentation.Best.Area);
        segmentation.Dispose();
        Assert.Equal(0, pool.Outstanding);
    }

    [Fact]
    public void Meshes_embeddings_frames_and_decoded_images_return_their_buffers()
    {
        var pool = new CountingBufferPool();
        var positions = pool.RentCopy<float>([0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f, 0f]);
        var indices = pool.RentCopy<int>([0, 1, 2]);
        var mesh = new Mesh3D(positions, indices).WithNormals(pool);
        Assert.Equal(new[] { 0f, 0f, 1f }, mesh.Normals.Span[..3].ToArray());
        Assert.Equal(3, pool.Outstanding);
        mesh.Dispose();
        Assert.Equal(0, pool.Outstanding);
        Assert.Throws<ObjectDisposedException>(() => mesh.Positions);

        new ImageEmbeddingResult(pool.Rent<float>(8)).Dispose();
        Assert.Equal(0, pool.Outstanding);

        var frame = VideoFrame.Create(0, TimeSpan.Zero, 1, 1, VideoFrameFormat.Rgb24, pool.RentCopy<byte>([7, 8, 9]));
        using (var image = frame.DetachImage())
        {
            Assert.Throws<ObjectDisposedException>(() => frame.Data);
            Assert.Equal([7, 8, 9], image.Rgb.ToArray());
            Assert.Equal(1, pool.Outstanding);
        }

        Assert.Equal(0, pool.Outstanding);
        var decoded = new ImageDecodeResult(1, 1, 3, pool.RentCopy<byte>([1, 2, 3]));
        using (var image = new FakeDecoder(decoded).DecodeRgb([0]))
        {
            Assert.Equal([1, 2, 3], image.Rgb.ToArray());
            Assert.Equal(1, pool.Outstanding);
        }

        Assert.Equal(0, pool.Outstanding);
    }

    /// <summary>
    /// Allocation check of the area's hottest path (#1514): preprocessing a 640x480 image for a 224 px CLIP-style encoder (shortest-edge bicubic
    /// resize, center crop, normalization). The 602 KB of planes, the 200 KB resized image and the 1.7 MB float intermediate of the resize come from
    /// the pool (before #1514 each call allocated all three); what is left per call (~80 KB on fedora-blackwell) are the resampling coefficients of
    /// both axes and <c>Parallel.For</c>'s bookkeeping. Each call is measured on its own and the median is checked (#1551): the pool is
    /// <see cref="System.Buffers.ArrayPool{T}.Shared"/>, which drops its cached arrays on a gen-2 GC under memory pressure (a loaded machine
    /// running the full suite), so one call in a run may legitimately reallocate all three (~3.3 MB) — averaged over 10 calls that read as
    /// ~400 KB per call.
    /// </summary>
    [Fact]
    public void Pooled_preprocessing_allocates_no_image_sized_arrays()
    {
        var processor = new ImageProcessor(Clip);
        var image = Gradient(640, 480);
        for (int i = 0; i < 3; i++)
        {
            processor.Process(image).Dispose();
        }

        const int Runs = 11;
        var pooled = new long[Runs];
        var copied = new long[Runs];
        for (int i = 0; i < Runs; i++)
        {
            long before = GC.GetAllocatedBytesForCurrentThread();
            processor.Process(image).Dispose();
            pooled[i] = GC.GetAllocatedBytesForCurrentThread() - before;
        }

        for (int i = 0; i < Runs; i++)
        {
            long before = GC.GetAllocatedBytesForCurrentThread();
            using (var processed = processor.Process(image))
            {
                _ = processed.Planes.ToArray();
            }

            copied[i] = GC.GetAllocatedBytesForCurrentThread() - before;
        }

        Array.Sort(pooled);
        Array.Sort(copied);
        long pooledMedian = pooled[Runs / 2];
        long copiedMedian = copied[Runs / 2];
        TestContext.Current.SendDiagnosticMessage(
            $"CLIP preprocessing of 640x480: pooled median {pooledMedian} B / call (min {pooled[0]}, max {pooled[^1]}), with an array copy of the planes {copiedMedian} B / call");
        Assert.True(pooledMedian < 128 * 1024, $"pooled preprocessing allocated {pooledMedian} B per call (median of {Runs}; per call: {string.Join(", ", pooled)})");
        Assert.True(copiedMedian >= 3 * 224 * 224 * sizeof(float), $"the array copy allocated {copiedMedian} B per call");
    }

    private static RgbImage Gradient(int width, int height)
    {
        var rgb = new byte[3 * width * height];
        for (int i = 0; i < rgb.Length; i++)
        {
            rgb[i] = (byte)((i * 7) + (i / (3 * width)));
        }

        return new RgbImage(width, height, rgb);
    }

    private sealed class FakeDecoder(ImageDecodeResult result) : IImageDecoder
    {
        public ImageDecodeResult Decode(ReadOnlySpan<byte> encoded, string pixelFormat, long maxPixels) => result;
    }
}
