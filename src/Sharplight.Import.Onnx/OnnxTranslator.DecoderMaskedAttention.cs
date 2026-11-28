using Sharplight.Graph;
using Sharplight.Tensors;

namespace Sharplight.Import.Onnx;

// com.microsoft DecoderMaskedMultiHeadAttention (onnxruntime's one-token decoder attention of the beam-search / Whisper / T5 exports).
internal sealed partial class OnnxTranslator
{
    /// <summary>
    /// DecoderMaskedMultiHeadAttention: one query token [B, 1, H·D]. Self attention writes the new key/value [B, 1, H·D] into row p =
    /// past_sequence_length of the shared past buffers [B, H, M, D] (present = past with that row replaced, the other rows kept) and
    /// attends to rows 0..p; cross attention reads key/value already in heads [B, H, L, D] without a past. A raw key mask [B, p + 1] and an
    /// attention_bias [B or 1, H, 1, p + 1] (both padded with hidden keys to the buffer length) and a packed q/k/v bias are supported.
    /// Beam search (cache_indirection [B / beam, beam, M]): self attention reads key/value row t &lt; p of query b from beam
    /// cache_indirection[b / beam, b % beam, t] of the same batch entry, and its attention_bias rows are per batch entry (row b / beam), as
    /// onnxruntime's CPU kernel does; present keeps the unpermuted buffers, cross attention ignores the indirection. The qk output (the
    /// scaled scores with mask and bias added, before the softmax) is supported for cross attention; for self attention its width p + 1
    /// is a runtime value. do_rotary is not an attribute of this op's schema (only DecoderMaskedSelfAttention has it) and is rejected.
    /// </summary>
    private void DecoderMaskedMultiHeadAttention(OnnxNode n, TranslatedTensor?[] ins)
    {
        if (n.Int("do_rotary", 0) != 0)
        {
            throw new NotSupportedException("DecoderMaskedMultiHeadAttention with do_rotary (not in onnxruntime's schema of the op)");
        }

        CheckUnusedOutputs(n, 4);
        string name = Nm(n);
        int heads = (int)n.Int("num_heads", 1);
        var q = X(ins, 0);
        if (q.Shape[1].Fixed != 1)
        {
            throw new NotSupportedException($"DecoderMaskedMultiHeadAttention with {q.Shape[1].Fixed} query tokens (one is decoded at a time)");
        }

        long hidden = q.Shape[2].Fixed;
        var key = X(ins, 1);
        bool cross = key.Rank == 4;
        Value k = key;
        Value v = X(ins, 2);
        if (Opt(ins, 10) is not null)
        {
            var bias = X(ins, 10);
            q = _b.Add(q, _b.Slice(bias, 0, 0, hidden));
            if (!cross)
            {
                k = _b.Add(k, _b.Slice(bias, 0, hidden, hidden));
                v = _b.Add(v, _b.Slice(bias, 0, 2 * hidden, v.Shape[2].Fixed));
            }
        }

        var qh = SplitHeads(q, heads);
        Value kh, vh;
        Value? visible = null;
        long beam = 1;
        Value? beamRows = null;
        if (cross)
        {
            (kh, vh) = (k, v);
        }
        else
        {
            if (Opt(ins, 5) is null || Opt(ins, 6) is null || Opt(ins, 7) is null)
            {
                throw new NotSupportedException("DecoderMaskedMultiHeadAttention self attention needs past_key, past_value and past_sequence_length");
            }

            var pastKey = X(ins, 5);
            long t = pastKey.Shape[2].Fixed;
            var rows = F32Const([.. Enumerable.Range(0, (int)t).Select(j => (float)j)], name + ".rows");
            var p = Rs(AsValue(ins[7]!), 1, 1, 1, 1);
            var at = Rs(_b.Binary("Equal", rows, p), 1, 1, t, 1);   // [1, 1, T, 1]: the row the new token goes to
            Value Write(Value past, Value fresh)
                => _b.Add(_b.Mul(past, _b.Scale(at, -1f, 1f)), _b.Mul(at, SplitHeads(fresh, heads)));
            var pastValue = X(ins, 6);
            kh = Write(pastKey, k);
            vh = Write(pastValue, v);
            visible = Rs(_b.Binary("LessEqual", rows, p), 1, 1, 1, t);   // keys 0..p
            SetPresent(kh, vh);
            if (Opt(ins, 9) is not null)
            {
                (beam, var source) = BeamSourceRows(q.Shape[0], ins[9]!, heads, t, pastKey.Shape[3].Fixed, pastValue.Shape[3].Fixed, name);
                if (source is { } gather)
                {
                    // Rows 0..p - 1 from the beam each token came from, row p is this beam's new token.
                    kh = Write(Emit("GatherElements", [pastKey, gather.Key], Attributes.From(("axis", 0L))), k);
                    vh = Write(Emit("GatherElements", [pastValue, gather.Value], Attributes.From(("axis", 0L))), v);
                    long batch = q.Shape[0].Fixed;
                    beamRows = I32Const([.. Enumerable.Range(0, (int)batch).Select(b => (long)(b / beam))], name + ".beam_rows");
                }
            }
        }

        if (cross)
        {
            SetPresent(kh, vh);
        }

        bool qkRequested = n.Outputs.Count > 3 && n.Outputs[3] != "";
        if (qkRequested && !cross)
        {
            throw new NotSupportedException("DecoderMaskedMultiHeadAttention qk output of self attention (its width past_sequence_length + 1 is a runtime value)");
        }

        long keys = kh.Shape[2].Fixed;
        Value? additive = null;
        if (visible is not null)
        {
            // (1 - visible) · MinValue
            additive = _b.Scale(visible, -float.MinValue, float.MinValue);
        }

        if (Opt(ins, 3) is not null)
        {
            // A raw 0/1 key mask [B, p + 1]; the keys behind it (not written yet) are hidden.
            var mask = X(ins, 3);
            long width = mask.Shape[1].Fixed;
            if (mask.Rank != 2 || width > keys)
            {
                throw new NotSupportedException($"DecoderMaskedMultiHeadAttention mask_index of shape {mask.Shape} over {keys} keys");
            }

            if (width < keys)
            {
                mask = Emit("Pad", [mask], Attributes.From(("pads", L(0, 0, 0, keys - width)), ("mode", "constant"), ("value", 0f)));
            }

            float filter = n.Float("mask_filter_value", -10000f);
            var maskBias = _b.Scale(Rs(mask, 0, 1, 1, keys), -filter, filter);
            additive = additive is null ? maskBias : _b.Add(additive, maskBias);
        }

        if (Opt(ins, 4) is not null)
        {
            // [B or 1, H, 1, p + 1]: keys past the bias width are hidden anyway.
            var attentionBias = X(ins, 4);
            long width = attentionBias.Shape[3].Fixed;
            if (width < keys)
            {
                attentionBias = Emit("Pad", [attentionBias], Attributes.From(("pads", L(0, 0, 0, 0, 0, 0, 0, keys - width)), ("mode", "constant"), ("value", 0f)));
            }

            if (beamRows is not null && attentionBias.Shape[0] is var rowsDim && (rowsDim.IsSymbolic || rowsDim.Fixed != 1))
            {
                // Under beam search the bias has a row per batch entry, shared by its beams.
                attentionBias = Emit("GatherAxis", [attentionBias, beamRows], Attributes.From(("axis", 0L)));
            }

            additive = additive is null ? attentionBias : _b.Add(additive, attentionBias);
        }

        float scale = n.Float("scale", 0f) is var sc && sc != 0 ? sc : 1f / MathF.Sqrt(qh.Shape[3].Fixed);
        var (y, scores, _) = MultiHeadCore(qh, kh, vh, scale, additive, 0f, null, name, needScores: qkRequested);
        SetDyn(n, 0, MergeHeads(y, name));
        if (qkRequested)
        {
            SetDyn(n, 3, additive is null ? scores : _b.Add(scores, additive));
        }

        void SetPresent(Value presentKey, Value presentValue)
        {
            if (n.Outputs.Count > 1 && n.Outputs[1] != "")
            {
                SetDyn(n, 1, presentKey);
            }

            if (n.Outputs.Count > 2 && n.Outputs[2] != "")
            {
                SetDyn(n, 2, presentValue);
            }
        }
    }

    /// <summary>
    /// The beam width of a cache_indirection [B / beam, beam, M] and, for a width above 1, GatherElements indices (axis 0) into the past
    /// key / value buffers [B, H, T, D]: element (b, h, t, d) reads batch row (b / beam)·beam + cache_indirection[b / beam, b % beam, t].
    /// The batch and beam extents must be fixed (pin them with <see cref="OnnxImportOptions.InputShapes"/>).
    /// </summary>
    private (long Beam, (Value Key, Value Value)? Indices) BeamSourceRows(Dim batchDim, TranslatedTensor indirection, int heads, long t, long keyWidth,
        long valueWidth, string name)
    {
        var ci = AsValue(indirection);
        if (ci.Rank != 3 || ci.Shape.Dims.Any(d => d.IsSymbolic) || batchDim.IsSymbolic)
        {
            throw new NotSupportedException($"DecoderMaskedMultiHeadAttention cache_indirection of shape {ci.Shape} for batch {batchDim} (beam search needs fixed batch and beam extents)");
        }

        long beam = ci.Shape[1].Fixed;
        long batch = batchDim.Fixed;
        long width = ci.Shape[2].Fixed;
        if (ci.Shape[0].Fixed * beam != batch || width < t)
        {
            throw new NotSupportedException($"DecoderMaskedMultiHeadAttention cache_indirection of shape {ci.Shape} for {batch} queries over {t} past rows");
        }

        if (beam == 1)
        {
            return (1, null);
        }

        var flat = Rs(ci, batch, width);
        if (width > t)
        {
            flat = _b.Slice(flat, 1, 0, t);
        }

        var first = F32Const([.. Enumerable.Range(0, (int)batch).Select(b => (float)(b / beam * beam))], name + ".beam_base");
        var source = Rs(_b.Add(flat, Rs(first, batch, 1)), batch, 1, t, 1);   // [B, 1, T, 1]: the batch row each past row comes from
        Value Spread(long d) => _b.Emit1("Cast", [_b.Add(source, Rs(F32Const(new float[heads * d], name + $".beam_zeros{d}"), 1, heads, 1, d))],
            Attributes.From(("type", "i32")));
        var keyIndex = Spread(keyWidth);
        return (beam, (keyIndex, valueWidth == keyWidth ? keyIndex : Spread(valueWidth)));
    }
}
