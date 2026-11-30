using Sharplight.Runtime;
using Sharplight.Runtime.Experts;

namespace Sharplight.Cpu;

/// <summary>
/// A next-layer expert prediction (<c>ExpertPrefetch</c>): passes the distinct predicted experts of a decode-sized pass to the expert store,
/// which reads ahead those its cache lacks. A row admits its best ranks by <see cref="ExpertPrediction.Admission"/>: a fixed count, or as many
/// as the router's normalized top-k scores need to reach a share of the row's weight; without an explicit admission every rank where the store
/// found a drive bound by a latency per read (<see cref="ExpertStore.PredictsAllRanks"/>). A pass predicted to select more experts than a chunk
/// of the cache (prefill with a cache of a few layers' experts) reads its experts chunk by chunk in id order; for it the op predicts the first
/// chunk, the lowest predicted ids, which the store reads into the room the current layer's chunks leave (<see cref="ExpertStore.Predict"/>;
/// <c>SHARPLIGHT_EXPERT_PREDICT_CHUNKS=0</c> predicts nothing there, as before #264).
/// </summary>
internal sealed unsafe class ExpertPrefetchOp : CpuOp
{
    private readonly TRef _ids;
    private readonly TRef? _scores;
    private readonly ExpertStore _store;
    private readonly DiskExpertTensor[] _tensors;
    private readonly string _group;
    private readonly bool _readAhead;
    private readonly bool[] _seen;
    private readonly int[] _experts;
    /// <summary>Per distinct predicted expert, its largest normalized score over the pass's rows (for the trace).</summary>
    private readonly float[] _weights;
    /// <summary>The scores handed to the store, in <c>_experts</c>' order.</summary>
    private readonly float[] _predictedWeights;
    private float[] _row = [];
    private readonly ExpertAdmission _admission;

    public ExpertPrefetchOp(TRef ids, TRef? scores, ExpertStore store, DiskExpertTensor[] tensors, string group, bool readAhead, ExpertAdmission admission)
    {
        _admission = readAhead ? admission : ExpertAdmission.All;
        _ids = ids;
        _scores = scores;
        _store = store;
        _tensors = tensors;
        _group = group;
        _readAhead = readAhead;
        _seen = new bool[tensors[0].Experts];
        _experts = new int[tensors[0].Experts];
        _weights = new float[tensors[0].Experts];
        _predictedWeights = new float[tensors[0].Experts];
    }

    /// <summary>Whether passes predicted to be chunked predict their first chunk (<c>SHARPLIGHT_EXPERT_PREDICT_CHUNKS</c>, default on).</summary>
    private static readonly bool PredictsChunks = Environment.GetEnvironmentVariable("SHARPLIGHT_EXPERT_PREDICT_CHUNKS") is not ("0" or "off" or "false");

    public override string Name => "ExpertPrefetch";

    public override void Run(RunParameters p)
    {
        var d = OpHelpers.Dims(_ids, p);
        long rows = d[0];
        int k = (int)d[1];
        if (_row.Length < k)
        {
            _row = new float[k];
        }

        // Traced predictions keep every rank (for the replay); read-ahead admits the best ones, or every rank where the store's probe found a
        // drive with a latency per read and bandwidth to spare (ExpertReadTuning; ChunkExperts lays the cache out, probe included).
        int limit = _store.ChunkExperts(_tensors[0]);
        var admission = _admission is { MaxRanks: <= 0, Mass: <= 0 } && _store.PredictsAllRanks ? ExpertAdmission.All : _admission;
        int* ids = (int*)_ids.P;
        float* scores = _scores is null ? null : (float*)_scores.P;
        int count = 0;
        // Row by row, best-scored first (top-k sorts): the trace keeps the ranks of a single row.
        bool chunks = PredictsChunks && _readAhead;
        for (long r = 0; r < rows && (chunks || count <= limit); r++)
        {
            int ranks;
            if (scores is not null)
            {
                Normalize(scores + r * k, k);
                ranks = admission.Ranks(_row.AsSpan(0, k));
            }
            else
            {
                _row.AsSpan(0, k).Clear();
                ranks = admission.Ranks(k);
            }

            for (int j = 0; j < ranks; j++)
            {
                int e = ids[r * k + j];
                if ((uint)e >= (uint)_seen.Length)
                {
                    continue;
                }

                if (!_seen[e])
                {
                    _seen[e] = true;
                    _weights[e] = 0;
                    _experts[count++] = e;
                }

                _weights[e] = Math.Max(_weights[e], _row[j]);
            }
        }

        for (int i = 0; i < count; i++)
        {
            _seen[_experts[i]] = false;
        }

        bool firstChunk = count > limit;
        if (firstChunk && chunks)
        {
            // The predicted pass is chunked in id order: its first chunk is the lowest ids (the store reads as many as each weight's chunk holds).
            new Span<int>(_experts, 0, count).Sort();
        }

        if (count > 0 && (count <= limit || chunks))
        {
            var weights = scores is null ? default : new Span<float>(_predictedWeights, 0, count);
            for (int i = 0; i < weights.Length; i++)
            {
                weights[i] = _weights[_experts[i]];
            }

            _store.Predict(_tensors, _group, new Span<int>(_experts, 0, count), weights, _readAhead, firstChunk);
        }
    }

    /// <summary>
    /// A row's top-k values as shares of the row's weight, in <c>_row</c>: values that are all non-negative (probabilities, sigmoid scores)
    /// divided by their sum, else (logits) their softmax.
    /// </summary>
    private void Normalize(float* v, int k)
    {
        bool negative = false;
        float max = float.NegativeInfinity;
        for (int j = 0; j < k; j++)
        {
            negative |= v[j] < 0;
            max = Math.Max(max, v[j]);
        }

        float sum = 0;
        for (int j = 0; j < k; j++)
        {
            float x = negative ? MathF.Exp(v[j] - max) : v[j];
            _row[j] = float.IsFinite(x) ? x : 0;
            sum += _row[j];
        }

        for (int j = 0; j < k; j++)
        {
            _row[j] = sum > 0 ? _row[j] / sum : 1f / k;
        }
    }
}
