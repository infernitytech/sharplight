using Sharplight.Graph;

namespace Sharplight.Architectures;

/// <summary>Frame concatenation shared by the video VAE graph builders.</summary>
internal static class VideoFrames
{
    extension(GraphBuilder b)
    {
        /// <summary>Concatenates frame groups along the frames, in rounds of at most 64 inputs (the op's limit).</summary>
        public Value ConcatFrames(List<Value> parts)
        {
            while (parts.Count > 1)
            {
                parts = [.. parts.Chunk(64).Select(chunk => chunk.Length == 1 ? chunk[0] : b.Concat(0, chunk))];
            }

            return parts[0];
        }
    }
}
