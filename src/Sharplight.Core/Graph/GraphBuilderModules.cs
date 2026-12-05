using Sharplight.Models;
using Sharplight.Tensors;

namespace Sharplight.Graph;

/// <summary>
/// The small PyTorch-module blocks that graph builders emit from checkpoint weights named <c>{module}.weight</c> / <c>{module}.bias</c>
/// (Linear, LayerNorm, Conv1d, Conv2d, ConvTranspose2d) and f32 constants from float arrays, shared by the builders in <c>Sharplight.Architectures</c> (#1534).
/// </summary>
internal static class GraphBuilderModules
{
    extension(GraphBuilder b)
    {
        /// <summary><c>nn.Linear</c>: the product with <c>{module}.weight</c> plus <c>{module}.bias</c> when the model has it.</summary>
        /// <param name="x">The input rows.</param>
        /// <param name="module">The module name (weight prefix without the trailing dot).</param>
        /// <param name="name">Output name of the product, or <see langword="null"/>.</param>
        public Value LinearModule(Value x, string module, string? name = null) => b.Linear(x, module + ".weight", module + ".bias", name);

        /// <summary><c>nn.LayerNorm</c> over the last axis with <c>{module}.weight</c> and, when the model has it, <c>{module}.bias</c>.</summary>
        /// <param name="x">The input.</param>
        /// <param name="module">The module name.</param>
        /// <param name="eps">The variance epsilon.</param>
        /// <param name="name">Output name, or <see langword="null"/>.</param>
        public Value LayerNormModule(Value x, string module, float eps, string? name = null)
        {
            var weight = b.Weight(module + ".weight");
            return b.Emit1("LayerNorm", b.TryWeight(module + ".bias") is { } bias ? [x, weight, bias] : [x, weight], Attributes.From(("eps", eps)), name);
        }

        /// <summary>
        /// <c>nn.Conv1d</c> over a time-major signal <c>[T, C]</c> with <c>{module}.weight</c> <c>[O, C/groups, K]</c> and, unless
        /// <paramref name="bias"/> is false, <c>{module}.bias</c> when the model has it. <c>stride</c>, <c>dilation</c>, <c>pad_left</c> and
        /// <c>pad_right</c> are always set; <c>groups</c> and <c>pad_mode</c> only when they differ from 1 / "zeros".
        /// </summary>
        /// <param name="x">The signal <c>[T, C]</c>.</param>
        /// <param name="module">The module name.</param>
        /// <param name="padLeft">Padding before the signal.</param>
        /// <param name="padRight">Padding after the signal, or <see langword="null"/> for <paramref name="padLeft"/> (symmetric).</param>
        /// <param name="stride">The stride.</param>
        /// <param name="dilation">The dilation.</param>
        /// <param name="groups">The groups.</param>
        /// <param name="bias">False to leave out the bias even when the model has one.</param>
        /// <param name="padMode">"zeros" or "reflect".</param>
        /// <param name="name">Output name, or <see langword="null"/>.</param>
        public Value Conv1dModule(Value x, string module, long padLeft, long? padRight = null, long stride = 1, long dilation = 1, long groups = 1, bool bias = true,
            string padMode = "zeros", string? name = null)
        {
            var weight = b.Weight(module + ".weight");
            Value[] inputs = bias && b.TryWeight(module + ".bias") is { } biasValue ? [x, weight, biasValue] : [x, weight];
            var attributes = Attributes.From(("stride", stride), ("dilation", dilation), ("pad_left", padLeft), ("pad_right", padRight ?? padLeft));
            if (groups != 1)
            {
                attributes = attributes.With("groups", groups);
            }

            if (padMode != "zeros")
            {
                attributes = attributes.With("pad_mode", padMode);
            }

            return b.Emit1("Conv1d", inputs, attributes, name);
        }

        /// <summary>
        /// <c>nn.Conv2d</c> on <c>[N, C, H, W]</c> with <c>{module}.weight</c> <c>[O, C/groups, K, K]</c> and, when the model has it, <c>{module}.bias</c>:
        /// the same stride and zero padding on both axes and every side; <c>groups</c> is set only when it differs from 1.
        /// </summary>
        /// <param name="x">The input <c>[N, C, H, W]</c>.</param>
        /// <param name="module">The module name.</param>
        /// <param name="stride">The stride of both axes.</param>
        /// <param name="pad">The padding of every side.</param>
        /// <param name="groups">The groups.</param>
        public Value Conv2dModule(Value x, string module, long stride, long pad, long groups = 1)
        {
            var weight = b.Weight(module + ".weight");
            Value[] inputs = b.TryWeight(module + ".bias") is { } bias ? [x, weight, bias] : [x, weight];
            var attributes = Attributes.From(("strides", new[] { stride, stride }), ("pads", new[] { pad, pad, pad, pad }));
            return b.Emit1("Conv", inputs, groups == 1 ? attributes : attributes.With("groups", groups));
        }

        /// <summary><c>nn.ConvTranspose2d</c> without padding, the same stride on both axes, with <c>{module}.weight</c> and <c>{module}.bias</c> (when present).</summary>
        /// <param name="x">The input <c>[N, C, H, W]</c>.</param>
        /// <param name="module">The module name.</param>
        /// <param name="stride">The stride of both axes.</param>
        public Value ConvTranspose2dModule(Value x, string module, long stride)
        {
            var weight = b.Weight(module + ".weight");
            Value[] inputs = b.TryWeight(module + ".bias") is { } bias ? [x, weight, bias] : [x, weight];
            return b.Emit1("ConvTranspose", inputs, Attributes.From(("strides", new[] { stride, stride }), ("pads", new long[] { 0, 0, 0, 0 })));
        }

        /// <summary>An f32 constant holding <paramref name="values"/>.</summary>
        /// <param name="name">Display name.</param>
        /// <param name="shape">Fully static shape with <c>values.Length</c> elements.</param>
        /// <param name="values">The values.</param>
        public Value Constant(string name, Shape shape, ReadOnlySpan<float> values) => b.Constant(name, DataType.F32, shape, WeightValues.ToBytes(values));
    }
}
