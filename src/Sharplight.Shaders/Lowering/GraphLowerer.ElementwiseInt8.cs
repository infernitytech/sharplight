using System.Text;
using Sharplight.Graph;
using Sharplight.Tensors;

namespace Sharplight.Shaders.Lowering;

internal sealed partial class GraphLowerer
{
    /// <summary>
    /// Lowers a fused elementwise group whose output <paramref name="outputs"/> holds the codes an int8 convolution reads (<see cref="UseConvInt8"/>,
    /// #1722: the image's QDQ before a stem, the QDQ after a max pool, the residual Add + ReLU + QDQ of a ResNet stage's first block) into a
    /// generated kernel that also writes the value's int8 channels-last form [N][H][W][CP] (space-to-depth where <see cref="Int8SpaceToDepth"/>,
    /// #1790 / #1904; registered in <see cref="_int8Staged"/>), so the
    /// readers skip <c>conv_int8_stage</c>. One element per thread as the plain kernel, but 4 lanes per pixel (4 channels) and 8 pixels per
    /// warp, so the lanes of a pixel join their codes into one 32-bit word by shuffles (32-lane warps: CUDA, and Vulkan with 32-lane subgroups, as the readers); channels
    /// past C are 0. The per-element expressions and f32 stores are those of the plain kernel, so every stored value is the same. The codes' own f32 store is
    /// left out where only int8 convolutions read them outside the group. False (nothing emitted) when no output qualifies.
    /// <paramref name="codes"/>: a group value that is not among <paramref name="outputs"/> (no f32 store) and its expression, whose int8
    /// form goes to its registered tensor (the int8 convolution's codes epilogue for the other batches, <see cref="LowerConvInt8WithCodes"/>).
    /// <paramref name="inlineLoads"/>: statements defining <c>a{i}</c> for inputs not read at the element's own offset (a folded max pool's
    /// window maximum, <see cref="PoolWindowMax"/>, #1735); <paramref name="poolHead"/> is that pool, implemented by this launch too.
    /// </summary>
    private bool TryLowerElementwiseInt8(string name, List<Node> group, long[] shape, string? symbol, List<TensorRef> inputs,
        List<Value> outputValues, List<(TensorRef Ref, string Expr)> outputs, List<string> statements, (Value Value, string Expr)? codes = null,
        IReadOnlyDictionary<int, string>? inlineLoads = null, Node? poolHead = null)
    {
        if (!DiagnosticSwitches.ConvInt8Producers || (!DiagnosticSwitches.ConvInt8Elementwise && codes is null) || _int8ConvInputs.Count == 0
            || shape.Length != 4 || shape.Any(d => d == 0) || inputs.Any(r => IsIntLocal(r.Type)))
        {
            return false;
        }

        bool Fits(Value v) => _int8ConvInputs.ContainsKey(v) && v.Rank == 4 && !v.Shape.Dims.Skip(1).Any(d => d.IsSymbolic)
                              && v.Shape.Dims.Skip(1).Select(d => d.Fixed).SequenceEqual(shape.Skip(1)) && v.Shape[0].Symbol == symbol;

        int index = codes is null
            ? outputValues.FindIndex(v => Fits(v) && !_int8Staged.ContainsKey(v) && outputs[outputValues.IndexOf(v)].Ref.Type == DataType.F32)
            : -1;
        if (codes is { } given ? !Fits(given.Value) : index < 0)
        {
            return false;
        }

        var value = codes?.Value ?? outputValues[index];
        string codeExpr = codes?.Expr ?? outputs[index].Expr;
        long c = shape[1], h = shape[2], w = shape[3], hw = h * w;
        long cp = ConvInt8Channels(c).Channels;
        long quads = cp / 4;
        bool s2d = Int8SpaceToDepth(value);
        if (!_int8Staged.TryGetValue(value, out var y8))
        {
            y8 = RootScratch(DataType.I8, s2d ? [shape[0], h / 2, w / 2, 4 * cp] : [shape[0], h, w, cp], symbol, value);
            _int8Staged[value] = y8;
        }

        // The codes' f32 store only where something besides the group's own nodes and the int8 convolutions reads them.
        int groupReads = group.Sum(n => n.Inputs.Count(i => i == value));
        bool only = codes is { } pair ? !outputValues.Contains(pair.Value) : (!_segmentOutputs.Contains(value) && RootOf(value) == value
                                          && _int8ConvInputReads.GetValueOrDefault(value) - groupReads == _int8ConvInputs[value].Count);
        var stored = outputs.Where((_, i) => !(only && i == index)).ToList();

        // One element per thread: 4 lanes per pixel (its 4 channels of a 32-bit word of codes), 8 consecutive pixels per warp (pixels fast,
        // so a warp's f32 loads and stores cover 4 full 32-byte runs). The lanes of a pixel join their codes by two shuffles; the first
        // stores the word. Every lane takes part in the shuffles (no early return), the ones past the end with code 0.
        var sb = new StringBuilder();
        sb.AppendLine("#include \"math_ext.slang\"");
        sb.AppendLine("struct Params {");
        for (int i = 0; i < inputs.Count; i++)
        {
            // An int8 input (a folded pool's codes, #1735) is read as 32-bit words.
            sb.AppendLine($"  {(inputs[i].Type == DataType.I8 ? "uint" : ElementwiseCodegen.PointerType(inputs[i].Type))}* in{i};");
        }

        for (int i = 0; i < stored.Count; i++)
        {
            sb.AppendLine($"  {ElementwiseCodegen.PointerType(stored[i].Ref.Type)}* out{i};");
        }

        sb.AppendLine("  uint* y8;");
        sb.AppendLine("  uint n;");
        sb.AppendLine("};");
        sb.AppendLine("[shader(\"compute\")] [numthreads(256, 1, 1)]");
        sb.AppendLine("void main(uint3 dtid : SV_DispatchThreadID, uniform Params p) {");
        sb.AppendLine("  uint idx = dtid.x;");
        sb.AppendLine("  uint j = idx & 3u;");
        // A pool over int8 channels-last codes (#1735): the warps of a workgroup take the next channel quads of the same 8 pixels, so the
        // 32-byte runs of a pixel's codes are loaded once per workgroup (L1) instead of once per quad.
        bool pixelGroups = inputs.Any(r => r.Type == DataType.I8);
        long groups = (hw + 7) / 8;
        if (pixelGroups)
        {
            sb.AppendLine($"  uint g = (idx >> 5) / {quads}u;");
            sb.AppendLine($"  uint cq = (idx >> 5) % {quads}u;");
            sb.AppendLine($"  uint hw = (g % {groups}u) * 8u + ((idx >> 2) & 7u);");
            sb.AppendLine($"  uint d0 = g / {groups}u;");
            sb.AppendLine($"  bool inside = idx < p.n && hw < {hw}u;");
        }
        else
        {
            sb.AppendLine("  uint t = idx >> 2;");
            sb.AppendLine($"  uint hw = t % {hw}u;");
            sb.AppendLine($"  uint cq = (t / {hw}u) % {quads}u;");
            sb.AppendLine($"  uint d0 = t / {hw * quads}u;");
            sb.AppendLine("  bool inside = idx < p.n;");
        }

        if (s2d)
        {
            // Space-to-depth (#1790): hw counts pixels in the int8 form's order (2 x 2 blocks, (dy, dx) inside), so the 8 pixels of a warp's
            // lane group fill 2 whole items = one 32-byte sector; in image order they wrote 8 bytes into each of 4 items, partial sectors that the
            // reading convolution then waited on.
            sb.AppendLine("  uint blk = hw >> 2;");
            sb.AppendLine($"  uint d2 = (blk / {w / 2}u) * 2u + ((hw >> 1) & 1u);");
            sb.AppendLine($"  uint d3 = (blk % {w / 2}u) * 2u + (hw & 1u);");
        }
        else
        {
            sb.AppendLine($"  uint d2 = hw / {w}u;");
            sb.AppendLine($"  uint d3 = hw % {w}u;");
        }

        sb.AppendLine("  uint d1 = cq * 4u + j;");
        sb.AppendLine("  uint code = 0u;");
        sb.AppendLine($"  if (inside && d1 < {c}u) {{");
        for (int i = 0; i < inputs.Count; i++)
        {
            sb.AppendLine(inlineLoads?.GetValueOrDefault(i) is { } inline ? "    " + inline : $"    float a{i} = {ElementwiseCodegen.Load(inputs[i], i, shape)};");
        }

        foreach (var statement in statements)
        {
            sb.AppendLine("    " + statement);
        }

        for (int i = 0; i < stored.Count; i++)
        {
            sb.AppendLine($"    p.out{i}[{ElementwiseCodegen.Offset(stored[i].Ref, shape)}] = {ElementwiseCodegen.Store(stored[i].Ref.Type, stored[i].Expr)};");
        }

        sb.AppendLine($"    code = (uint(int(clamp(round({codeExpr}), -128.0, 127.0))) & 255u) << (8u * j);");
        sb.AppendLine("  }");
        sb.AppendLine("  uint lane = idx & 31u;");
        sb.AppendLine("  code |= WaveReadLaneAt(code, lane ^ 1u);");
        sb.AppendLine("  code |= WaveReadLaneAt(code, lane ^ 2u);");
        sb.AppendLine("  if (inside && j == 0u) {");
        sb.AppendLine($"    p.y8[(d0 * {hw}u + hw) * {quads}u + cq] = code;");
        sb.AppendLine("  }");
        sb.AppendLine("}");

        var kernel = _compiler.Compile("elementwise.slang", sb.ToString(), "main", _opt.Target, Macros(), _opt.Cache, cancellationToken: _opt.Compile.CancellationToken);
        long perBatch = pixelGroups ? groups * quads * 32 : hw * quads * 4;
        KernelArg count = symbol is null ? new UIntArg((uint)(shape[0] * perBatch)) : new SymbolArg(symbol, perBatch);
        TensorRef[] writes = [.. stored.Select(o => o.Ref), y8];
        Emit($"{name} {(only ? "int8 out only" : "+int8 out")}", poolHead is null ? group : [poolHead, .. group],
            [Always(kernel, b => new Grid(Grid.Div((symbol is not null ? b[symbol] : shape[0]) * perBatch, 256)))],
            [.. inputs.Select(r => (KernelArg)Pointer(r)), .. writes.Select(o => (KernelArg)Pointer(o)), count],
            inputs, writes);
        return true;
    }
}
