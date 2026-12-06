using System.Text.Json;
using Sharplight.Models;

namespace Sharplight.Architectures;

/// <summary>
/// MiniVLA's VQ action decoder (#1911; openvla-mini's <c>VQActionTokenizer.decode_token_ids_to_actions</c> over vq_bet's <c>VqVae</c>): one code per
/// residual-VQ group; the latent is the sum of the groups' code vectors (<c>ResidualVQ.get_codes_from_indices</c>, summed), and a three-layer MLP
/// (Linear, ReLU, Linear, ReLU, Linear: <c>EncoderMLP</c>) maps it to a chunk of <c>horizon × actionDim</c> normalized actions, times the VQ-VAE's
/// action scale. It runs on the host in float32 (a few hundred thousand multiply-adds), as the reference does on the CPU.
/// </summary>
internal sealed class ResidualVqActionDecoder
{
    private readonly float[] _codebooks;
    private readonly int _latent;
    private readonly (float[] Weight, float[] Bias, int Rows, int Columns)[] _layers;
    private readonly float _scale;

    /// <summary>Reads the decoder's shape (<see cref="OpenVlaAdapter.ActionVqKey"/>) and weights from a loaded model.</summary>
    /// <param name="definition">The model's definition (weights <c>action_vq.*</c>).</param>
    /// <param name="config">The <see cref="OpenVlaAdapter.ActionVqKey"/> object.</param>
    public ResidualVqActionDecoder(ModelDefinition definition, JsonElement config)
    {
        Groups = config.GetProperty("groups").GetInt32();
        CodebookSize = config.GetProperty("codebookSize").GetInt32();
        Horizon = config.GetProperty("horizon").GetInt32();
        ActionDim = config.GetProperty("actionDim").GetInt32();
        _scale = config.TryGetProperty("scale", out var scale) ? scale.GetSingle() : 1f;
        var codebooks = Weight(definition, "action_vq.codebooks");
        _latent = (int)codebooks.Shape[2].Fixed;
        if (codebooks.Shape[0].Fixed != Groups || codebooks.Shape[1].Fixed != CodebookSize)
        {
            throw new InvalidDataException($"openvla: the VQ codebooks [{codebooks.Shape}] do not match {Groups} groups of {CodebookSize} codes.");
        }

        _codebooks = WeightValues.ReadFloats(codebooks);
        _layers = new (float[], float[], int, int)[3];
        for (int i = 0; i < _layers.Length; i++)
        {
            var weight = Weight(definition, $"action_vq.decoder.{i}.weight");
            _layers[i] = (WeightValues.ReadFloats(weight), WeightValues.ReadFloats(Weight(definition, $"action_vq.decoder.{i}.bias")),
                (int)weight.Shape[0].Fixed, (int)weight.Shape[1].Fixed);
        }

        if (_layers[0].Columns != _latent || _layers[^1].Rows != Horizon * ActionDim)
        {
            throw new InvalidDataException($"openvla: the VQ decoder maps {_layers[0].Columns} to {_layers[^1].Rows} values, not {_latent} to {Horizon} x {ActionDim}.");
        }
    }

    /// <summary>The residual-VQ groups: the tokens one prediction generates.</summary>
    public int Groups { get; }

    /// <summary>The codes per group.</summary>
    public int CodebookSize { get; }

    /// <summary>The actions of one decoded chunk.</summary>
    public int Horizon { get; }

    /// <summary>The values per action.</summary>
    public int ActionDim { get; }

    /// <summary>The group codes of generated tokens: <c>clamp(vocab - 1 - t, 0, codebookSize - 1)</c>.</summary>
    /// <param name="tokens">The generated tokens, one per group.</param>
    /// <param name="vocab">The action tokenizer's vocabulary length.</param>
    public int[] Codes(ReadOnlySpan<int> tokens, int vocab)
    {
        var codes = new int[tokens.Length];
        for (int i = 0; i < codes.Length; i++)
        {
            codes[i] = Math.Clamp(vocab - 1 - tokens[i], 0, CodebookSize - 1);
        }

        return codes;
    }

    /// <summary>The normalized chunk [horizon, actionDim] of one code per group.</summary>
    /// <param name="codes">The codes, <see cref="Groups"/> of them.</param>
    public float[] Decode(ReadOnlySpan<int> codes)
    {
        if (codes.Length != Groups)
        {
            throw new ArgumentException($"{codes.Length} codes for {Groups} groups.", nameof(codes));
        }

        var x = new float[_latent];
        for (int g = 0; g < Groups; g++)
        {
            var code = _codebooks.AsSpan(((g * CodebookSize) + codes[g]) * _latent, _latent);
            for (int i = 0; i < _latent; i++)
            {
                x[i] += code[i];
            }
        }

        for (int l = 0; l < _layers.Length; l++)
        {
            var (weight, bias, rows, columns) = _layers[l];
            var y = new float[rows];
            for (int r = 0; r < rows; r++)
            {
                float sum = 0;
                var row = weight.AsSpan(r * columns, columns);
                for (int c = 0; c < columns; c++)
                {
                    sum += row[c] * x[c];
                }

                sum += bias[r];
                y[r] = l + 1 < _layers.Length ? Math.Max(sum, 0f) : sum * _scale;
            }

            x = y;
        }

        return x;
    }

    private static WeightInfo Weight(ModelDefinition definition, string name)
        => definition.Weights.TryGetValue(name, out var weight) ? weight : throw new InvalidDataException($"openvla: the weight '{name}' is missing.");
}
