using Sharplight.Graph;

namespace Sharplight.Architectures;

/// <summary>The detection heads' plain MLP, shared by the DETR-family graph builders.</summary>
internal static class ReluMlp
{
    extension(GraphBuilder b)
    {
        /// <summary>Linear layers <c>{prefix}{i}.weight|bias</c> with ReLU between them (none after the last).</summary>
        public Value Mlp(Value x, string prefix, int layers)
        {
            for (int i = 0; i < layers; i++)
            {
                x = b.Linear(x, $"{prefix}{i}.weight", $"{prefix}{i}.bias");
                if (i < layers - 1)
                {
                    x = b.Unary("Relu", x);
                }
            }

            return x;
        }
    }
}
