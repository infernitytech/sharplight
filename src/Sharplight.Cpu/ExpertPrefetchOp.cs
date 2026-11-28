using Sharplight.Runtime;
using Sharplight.Runtime.Experts;

namespace Sharplight.Cpu;

/// <summary>
/// A next-layer expert prediction (<c>ExpertPrefetch</c>): passes the distinct predicted experts of a decode-sized pass (the best
/// <see cref="ExpertPrediction.Ranks"/> of each row's top-k) to the expert store, which reads ahead those its cache lacks. Passes that
/// select more experts than a chunk of the cache (prefill) predict nothing: they read their experts chunk by chunk anyway.
/// </summary>
internal sealed unsafe class ExpertPrefetchOp : CpuOp
{
    private readonly TRef _ids;
    private readonly ExpertStore _store;
    private readonly DiskExpertTensor[] _tensors;
    private readonly string _group;
    private readonly bool _readAhead;
    private readonly bool[] _seen;
    private readonly int[] _experts;
    private int _ranks = -1;

    public ExpertPrefetchOp(TRef ids, ExpertStore store, DiskExpertTensor[] tensors, string group, bool readAhead)
    {
        _ids = ids;
        _store = store;
        _tensors = tensors;
        _group = group;
        _readAhead = readAhead;
        _seen = new bool[tensors[0].Experts];
        _experts = new int[tensors[0].Experts];
    }

    public override string Name => "ExpertPrefetch";

    public override void Run(RunParameters p)
    {
        var d = OpHelpers.Dims(_ids, p);
        long rows = d[0];
        int k = (int)d[1];
        // Traced predictions keep every rank (for the replay); read-ahead takes the best ones.
        if (_ranks < 0)
        {
            _ranks = _readAhead ? ExpertPrediction.Ranks(k) : k;
        }

        int ranks = Math.Min(_ranks, k);
        int limit = _store.ChunkExperts(_tensors[0]);
        int* ids = (int*)_ids.P;
        int count = 0;
        // Row by row, best-scored first (top-k sorts): the trace keeps the ranks of a single row.
        for (long i = 0; i < rows * ranks && count <= limit; i++)
        {
            int e = ids[i / ranks * k + i % ranks];
            if ((uint)e < (uint)_seen.Length && !_seen[e])
            {
                _seen[e] = true;
                _experts[count++] = e;
            }
        }

        for (int i = 0; i < count; i++)
        {
            _seen[_experts[i]] = false;
        }

        if (count > 0 && count <= limit)
        {
            _store.Predict(_tensors, _group, new Span<int>(_experts, 0, count), _readAhead);
        }
    }
}
