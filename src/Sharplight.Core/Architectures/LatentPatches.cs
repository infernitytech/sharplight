using Sharplight.Graph;

namespace Sharplight.Architectures;

/// <summary>Latent patchify / unpatchify of the diffusion transformer graph builders (one image, a fixed batch of 1).</summary>
internal static class LatentPatches
{
    extension(GraphBuilder b)
    {
        /// <summary>
        /// Latents [1, C, h, w] → patch rows [h/p · w/p, C·p·p], features ordered (channel, row in patch, column in patch); <paramref name="rows"/>
        /// and <paramref name="columns"/> are the patch grid (h/p, w/p).
        /// </summary>
        public Value PatchifyChannelsFirst(Value latent, int channels, int patchSize, long rows, long columns)
        {
            int p = patchSize;
            var split = b.Reshape(latent, channels, rows, p, columns, p);
            var ordered = b.Contiguous(b.Permute(split, 1, 3, 0, 2, 4));
            return b.Reshape(ordered, rows * columns, (long)channels * p * p);
        }

        /// <summary>Patch rows [h/p · w/p, C·p·p] (channel first) → latents [1, C, h, w] (the inverse of <see cref="PatchifyChannelsFirst"/>).</summary>
        public Value UnpatchifyChannelsFirst(Value patches, int channels, int patchSize, long latentHeight, long latentWidth)
        {
            int p = patchSize;
            long rows = latentHeight / p;
            long columns = latentWidth / p;
            var split = b.Reshape(patches, rows, columns, channels, p, p);
            var ordered = b.Contiguous(b.Permute(split, 2, 0, 3, 1, 4));
            return b.Reshape(ordered, 1, channels, latentHeight, latentWidth);
        }

        /// <summary>Patch rows [h/p · w/p, p·p·C] (features ordered (row in patch, column in patch, channel)) → latents [1, C, h, w].</summary>
        public Value UnpatchifyChannelsLast(Value patches, int channels, int patchSize, long latentHeight, long latentWidth)
        {
            int p = patchSize;
            long rows = latentHeight / p;
            long columns = latentWidth / p;
            var split = b.Reshape(patches, rows, columns, p, p, channels);
            var ordered = b.Contiguous(b.Permute(split, 4, 0, 2, 1, 3));
            return b.Reshape(ordered, 1, channels, latentHeight, latentWidth);
        }
    }
}
