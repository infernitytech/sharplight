using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Microsoft.AspNetCore.Routing;
using Microsoft.Extensions.DependencyInjection;
using Sharplight.Bio;
using Sharplight.Tasks;

namespace Sharplight.AspNetCore;

/// <summary>
/// Biological sequence models (kind <c>bio-sequence</c>, <see cref="IBioSequenceModel"/>: ESM-2) over HTTP; there is no OpenAI convention for them.
/// <list type="bullet">
/// <item><c>POST /v1/bio/embeddings</c> <c>{ "model", "sequences": [...], "residues": false }</c> → <c>{ "object": "list", "data": [{ "object": "bio.embedding", "index",
/// "embedding": [mean over the residues], "residues": [[per residue], ...] }], "usage": { "tokens" } }</c> (a single string is one sequence).</item>
/// <item><c>POST /v1/bio/predict</c> <c>{ "model", "sequence", "top_k": 5, "all_positions": false }</c> → <c>{ "object": "bio.prediction", "sequence": the filled sequence,
/// "positions": [{ "position" (1-based), "residue", "masked", "top": [{ "residue", "probability", "logprob" }] }], "usage" }</c>: the masked positions, or every
/// position with <c>all_positions</c> (or when the sequence has no mask token).</item>
/// <item><c>POST /v1/bio/variants</c> <c>{ "model", "sequence", "variants": ["K2R", "A4G:Y5F"], "method": "masked_marginal" | "wild_type_marginal" | "log_likelihood_ratio" }</c> (default: the model's own; causal models such as Evo score log-likelihood ratios) →
/// <c>{ "object": "bio.variants", "method", "scores": [{ "index", "variant", "score" }], "usage" }</c>.</item>
/// <item><c>POST /v1/bio/contacts</c> <c>{ "model", "sequence", "map": true, "top": 0, "min_separation": 6 }</c> → <c>{ "object": "bio.contacts", "length",
/// "contacts": [[L × L probabilities, row i = residue i]], "top": [{ "i", "j" (1-based, i &lt; j), "probability" }], "usage" }</c>: residue contact
/// probabilities of a model with a contact head (<see cref="IBioSequenceModel.PredictsContacts"/>; 400 otherwise). <c>top</c> lists the K most likely
/// pairs at least <c>min_separation</c> apart (the contact-precision convention: 6), <c>"map": false</c> leaves the full map out.</item>
/// <item><c>POST /v1/bio/likelihood</c> <c>{ "model", "sequences": [...] }</c> → <c>{ "object": "bio.likelihood", "data": [{ "index",
/// "log_likelihood", "mean_log_likelihood", "scored_tokens" }], "usage": { "tokens" } }</c>: per sequence Σ log p(token | the tokens before it) over every
/// token but the first (natural log) and its mean, under a causal model (<see cref="IBioSequenceModel.IsCausal"/>: Evo; 400 for masked language models,
/// which in turn are the only ones <c>/v1/bio/predict</c> and <c>/v1/bio/contacts</c> serve).</item>
/// <item><c>POST /v1/bio/structure</c> <c>{ "model", "sequence", "recycles": null, "pae": false }</c> → <c>{ "object": "bio.structure", "length", "sequence",
/// "recycles", "pdb", "mean_plddt", "ptm", "plddt": [per residue, 0-100], "pae": [[L × L Å, row i = aligned on residue i]], "usage" }</c>: the structure of a
/// protein structure predictor (kind <c>protein-structure</c>, <see cref="IProteinStructurePredictor"/>: ESMFold) as PDB text with the pLDDT as B-factor,
/// the per-residue pLDDT (the Cα atom's), the pTM score and, with <c>"pae": true</c>, the predicted aligned error.</item>
/// </list>
/// The models come from the server's <c>ModelHost</c> (task kinds <c>bio-sequence</c> and <c>protein-structure</c>) when <see cref="SharplightServerOptions.ServeHostModels"/> is on
/// (<c>sharplight serve --model esm=PATH,task=bio-sequence</c>); limits in <see cref="BioSequenceApiOptions"/>.
/// </summary>
internal static class BioSequenceApi
{
    extension(IEndpointRouteBuilder routes)
    {
        /// <summary>Maps the <c>/v1/bio/*</c> endpoints when the server serves its host's models (<see cref="SharplightServerOptions.ServeHostModels"/>); nothing otherwise.</summary>
        internal IEndpointRouteBuilder MapSharplightBio()
        {
            ArgumentNullException.ThrowIfNull(routes);
            if (!HostTaskModels.Enabled(routes.ServiceProvider))
            {
                return routes;
            }

            var limits = routes.ServiceProvider.GetService<BioSequenceApiOptions>() ?? new BioSequenceApiOptions();
            routes.MapPost("/v1/bio/embeddings", http => Handle(http, () => Embeddings(http, limits)));
            routes.MapPost("/v1/bio/predict", http => Handle(http, () => Predict(http, limits)));
            routes.MapPost("/v1/bio/variants", http => Handle(http, () => Variants(http, limits)));
            routes.MapPost("/v1/bio/contacts", http => Handle(http, () => Contacts(http, limits)));
            routes.MapPost("/v1/bio/likelihood", http => Handle(http, () => Likelihood(http, limits)));
            routes.MapPost("/v1/bio/structure", http => Handle(http, () => Structure(http, limits)));
            return routes;
        }
    }

    private static async Task Handle(HttpContext http, Func<Task> body)
    {
        try
        {
            await body();
        }
        catch (ApiException ex)
        {
            await ApiErrors.WriteAsync(http, ex);
        }
        catch (Exception ex) when (ex is ArgumentException or FormatException or NotSupportedException)
        {
            // Too long sequences, malformed variants, wild-type letters that differ from the sequence.
            string? code = ex.Message.Contains("at most", StringComparison.Ordinal) ? "context_length_exceeded" : null;
            await ApiErrors.WriteAsync(http, 400, "invalid_request_error", ex.Message, code);
        }
    }

    private static async Task Embeddings(HttpContext http, BioSequenceApiOptions limits)
    {
        using var document = await HttpJson.ReadBodyAsync(http, limits.MaxRequestBodyBytes);
        var body = Body(document);
        var sequences = Sequences(body, limits.MaxSequences);
        bool residues = body.Bool("residues") ?? false;
        using var leased = await Pick(http, body.Str("model"));
        using var result = await leased.Client.EmbedAsync(sequences, new BioSequenceEmbeddingOptions { IncludeResidues = residues }, http.RequestAborted);
        long tokens = 0;
        var data = new JsonArray();
        for (int i = 0; i < result.Embeddings.Count; i++)
        {
            var embedding = result.Embeddings[i];
            tokens += embedding.TokenIds.Count;
            var item = new JsonObject
            {
                ["object"] = "bio.embedding",
                ["index"] = i,
                ["embedding"] = Floats(embedding.Vector.Span),
            };
            if (residues)
            {
                var rows = new JsonArray();
                var all = embedding.Residues.Span;
                for (int r = 0; r < embedding.TokenIds.Count; r++)
                {
                    rows.Add((JsonNode)Floats(all.Slice(r * embedding.Dimensions, embedding.Dimensions)));
                }

                item["residues"] = rows;
            }

            data.Add((JsonNode)item);
        }

        SharplightRequestFeature.Of(http)?.AddInput(tokens);
        await HttpJson.WriteAsync(http, new JsonObject
        {
            ["object"] = "list",
            ["model"] = leased.Name,
            ["data"] = data,
            ["usage"] = new JsonObject { ["tokens"] = tokens },
        });
    }

    private static async Task Predict(HttpContext http, BioSequenceApiOptions limits)
    {
        using var document = await HttpJson.ReadBodyAsync(http, limits.MaxRequestBodyBytes);
        var body = Body(document);
        string sequence = Sequence(body);
        int topK = body.Int("top_k") ?? 5;
        if (topK < 1 || topK > limits.MaxTopK)
        {
            throw ApiException.BadRequest($"'top_k' must be between 1 and {limits.MaxTopK}.", "top_k");
        }

        bool allPositions = body.Bool("all_positions") ?? false;
        using var leased = await Pick(http, body.Str("model"));
        var model = leased.Client;
        if (model.IsCausal)
        {
            throw ApiException.BadRequest($"The model '{leased.Name}' is a causal language model without a masked-LM head: it predicts no residues. Score whole sequences with /v1/bio/likelihood or variants with /v1/bio/variants.", "model");
        }

        using var prediction = await model.PredictAsync(sequence, http.RequestAborted);
        var vocabulary = prediction.Vocabulary;

        // The candidates are the residue letters (single-letter entries), as in MostLikelySequence; token ids index the vocabulary.
        var letters = Enumerable.Range(0, vocabulary.Count).Where(v => vocabulary[v].Length == 1 && char.IsLetter(vocabulary[v][0])).ToArray();
        bool Masked(int p) => prediction.TokenIds[p] < vocabulary.Count && vocabulary[prediction.TokenIds[p]] == model.MaskToken;
        bool anyMasked = Enumerable.Range(0, prediction.Length).Any(Masked);
        var positions = new JsonArray();
        for (int p = 0; p < prediction.Length; p++)
        {
            bool masked = Masked(p);
            if (!masked && anyMasked && !allPositions)
            {
                continue;
            }

            var row = prediction.Position(p).ToArray();
            var top = new JsonArray();
            foreach (int v in letters.OrderByDescending(v => row[v]).Take(topK).ToArray())
            {
                top.Add((JsonNode)new JsonObject
                {
                    ["residue"] = vocabulary[v],
                    ["probability"] = Math.Exp(row[v]),
                    ["logprob"] = Number(row[v]),
                });
            }

            int token = prediction.TokenIds[p];
            positions.Add((JsonNode)new JsonObject
            {
                ["position"] = p + 1,
                ["residue"] = token < vocabulary.Count ? vocabulary[token] : null,
                ["masked"] = masked,
                ["top"] = top,
            });
        }

        SharplightRequestFeature.Of(http)?.AddInput(prediction.Length);
        await HttpJson.WriteAsync(http, new JsonObject
        {
            ["object"] = "bio.prediction",
            ["model"] = leased.Name,
            ["sequence"] = prediction.MostLikelySequence(),
            ["positions"] = positions,
            ["usage"] = new JsonObject { ["tokens"] = prediction.Length },
        });
    }

    private static async Task Variants(HttpContext http, BioSequenceApiOptions limits)
    {
        using var document = await HttpJson.ReadBodyAsync(http, limits.MaxRequestBodyBytes);
        var body = Body(document);
        string sequence = Sequence(body);
        var variants = body.Arr("variants").Select(v => v.ValueKind == JsonValueKind.String ? v.GetString()! : throw ApiException.BadRequest("Every variant must be a string such as \"K2R\" or \"A4G:Y5F\".", "variants")).ToList();
        if (variants.Count == 0)
        {
            throw ApiException.BadRequest("'variants' is required: an array of variants such as \"K2R\" or \"A4G:Y5F\".", "variants");
        }

        if (variants.Count > limits.MaxVariants)
        {
            throw ApiException.BadRequest($"'variants' has {variants.Count} variants; at most {limits.MaxVariants} are accepted.", "variants");
        }

        BioVariantScoring? requested = body.Str("method") switch
        {
            null => null,
            "masked_marginal" => BioVariantScoring.MaskedMarginal,
            "wild_type_marginal" => BioVariantScoring.WildTypeMarginal,
            "log_likelihood_ratio" => BioVariantScoring.LogLikelihoodRatio,
            _ => throw ApiException.BadRequest("'method' must be \"masked_marginal\", \"wild_type_marginal\" or \"log_likelihood_ratio\".", "method"),
        };
        using var leased = await Pick(http, body.Str("model"));
        // The model's default: masked marginals, or the log-likelihood ratio for causal models (Evo).
        var method = requested ?? (leased.Client.IsCausal ? BioVariantScoring.LogLikelihoodRatio : BioVariantScoring.MaskedMarginal);
        if (leased.Client.IsCausal != (method == BioVariantScoring.LogLikelihoodRatio))
        {
            throw ApiException.BadRequest(leased.Client.IsCausal
                ? "This model is causal: its variant scores are log-likelihood ratios ('method' \"log_likelihood_ratio\")."
                : "'log_likelihood_ratio' needs a causal model; this one is a masked language model.", "method");
        }

        var scores = await leased.Client.ScoreVariantsAsync(sequence, variants, new BioVariantScoringOptions { Method = method }, http.RequestAborted);
        var data = new JsonArray();
        for (int i = 0; i < scores.Count; i++)
        {
            data.Add((JsonNode)new JsonObject { ["index"] = i, ["variant"] = scores[i].Variant, ["score"] = Number(scores[i].Score) });
        }

        // One token per residue letter (variant scoring requires it): the sequence's residues are the metered input.
        long residues = sequence.Count(c => !char.IsWhiteSpace(c));
        SharplightRequestFeature.Of(http)?.AddInput(residues);
        await HttpJson.WriteAsync(http, new JsonObject
        {
            ["object"] = "bio.variants",
            ["model"] = leased.Name,
            ["method"] = method switch
            {
                BioVariantScoring.MaskedMarginal => "masked_marginal",
                BioVariantScoring.WildTypeMarginal => "wild_type_marginal",
                _ => "log_likelihood_ratio",
            },
            ["scores"] = data,
            ["usage"] = new JsonObject { ["tokens"] = residues, ["variants"] = variants.Count },
        });
    }

    private static async Task Contacts(HttpContext http, BioSequenceApiOptions limits)
    {
        using var document = await HttpJson.ReadBodyAsync(http, limits.MaxRequestBodyBytes);
        var body = Body(document);
        string sequence = Sequence(body);
        bool includeMap = body.Bool("map") ?? true;
        int top = body.Int("top") ?? 0;
        if (top < 0 || top > limits.MaxTopContacts)
        {
            throw ApiException.BadRequest($"'top' must be between 0 and {limits.MaxTopContacts}.", "top");
        }

        int separation = body.Int("min_separation") ?? 6;
        if (separation < 1)
        {
            throw ApiException.BadRequest("'min_separation' must be at least 1.", "min_separation");
        }

        if (!includeMap && top == 0)
        {
            throw ApiException.BadRequest("Nothing to return: ask for the map (\"map\": true) or the most likely pairs (\"top\" > 0).", "top");
        }

        using var leased = await Pick(http, body.Str("model"));
        if (leased.Client.IsCausal)
        {
            throw ApiException.BadRequest($"The model '{leased.Name}' is a causal language model: it has no contact-prediction head.", "model");
        }

        if (!leased.Client.PredictsContacts)
        {
            throw ApiException.BadRequest($"The model '{leased.Name}' has no contact-prediction head (ESM-2 and ESM-1b checkpoints have one).", "model");
        }

        using var map = await leased.Client.PredictContactsAsync(sequence, http.RequestAborted);
        int length = map.Length;
        var response = new JsonObject
        {
            ["object"] = "bio.contacts",
            ["model"] = leased.Name,
            ["length"] = length,
        };
        if (includeMap)
        {
            var rows = new JsonArray();
            for (int i = 0; i < length; i++)
            {
                rows.Add((JsonNode)Floats(map.Row(i)));
            }

            response["contacts"] = rows;
        }

        if (top > 0)
        {
            var pairs = new JsonArray();
            foreach (var (i, j, probability) in TopContacts(map, top, separation))
            {
                pairs.Add((JsonNode)new JsonObject { ["i"] = i + 1, ["j"] = j + 1, ["probability"] = probability });
            }

            response["top"] = pairs;
        }

        response["usage"] = new JsonObject { ["tokens"] = length };
        SharplightRequestFeature.Of(http)?.AddInput(length);
        await HttpJson.WriteAsync(http, response);
    }

    private static async Task Likelihood(HttpContext http, BioSequenceApiOptions limits)
    {
        using var document = await HttpJson.ReadBodyAsync(http, limits.MaxRequestBodyBytes);
        var body = Body(document);
        var sequences = Sequences(body, limits.MaxSequences);
        using var leased = await Pick(http, body.Str("model"));
        if (!leased.Client.IsCausal)
        {
            throw ApiException.BadRequest($"The model '{leased.Name}' is a masked language model: it has no sequence likelihood. /v1/bio/likelihood needs a causal model such as Evo; score variants with /v1/bio/variants.", "model");
        }

        var likelihoods = await leased.Client.ScoreSequencesAsync(sequences, http.RequestAborted);
        long tokens = 0;
        var data = new JsonArray();
        for (int i = 0; i < likelihoods.Count; i++)
        {
            var likelihood = likelihoods[i];
            // Every token of the sequence runs through the model; the first one is not scored (it has no context).
            tokens += likelihood.ScoredTokens + 1;
            data.Add((JsonNode)new JsonObject
            {
                ["index"] = i,
                ["log_likelihood"] = Number(likelihood.LogLikelihood),
                ["mean_log_likelihood"] = Number(likelihood.MeanLogLikelihood),
                ["scored_tokens"] = likelihood.ScoredTokens,
            });
        }

        SharplightRequestFeature.Of(http)?.AddInput(tokens);
        await HttpJson.WriteAsync(http, new JsonObject
        {
            ["object"] = "bio.likelihood",
            ["model"] = leased.Name,
            ["data"] = data,
            ["usage"] = new JsonObject { ["tokens"] = tokens },
        });
    }

    private static async Task Structure(HttpContext http, BioSequenceApiOptions limits)
    {
        using var document = await HttpJson.ReadBodyAsync(http, limits.MaxRequestBodyBytes);
        var body = Body(document);
        string sequence = Sequence(body);
        int residues = sequence.Count(c => !char.IsWhiteSpace(c));
        if (residues > limits.MaxStructureResidues)
        {
            throw new ApiException(400, "invalid_request_error", $"The sequence has {residues} residues; this server folds at most {limits.MaxStructureResidues}.", "context_length_exceeded", "sequence");
        }

        int? recycles = body.Int("recycles");
        if (recycles is { } r && (r < 0 || r > limits.MaxRecycles))
        {
            throw ApiException.BadRequest($"'recycles' must be between 0 and {limits.MaxRecycles}.", "recycles");
        }

        bool includePae = body.Bool("pae") ?? false;
        using var leased = await Pick<IProteinStructurePredictor>(http, body.Str("model"), "protein structure");
        using var structure = await leased.Client.PredictStructureAsync(sequence, new ProteinStructureOptions { Recycles = recycles }, http.RequestAborted);
        int length = structure.Length;
        var plddt = new JsonArray();
        for (int i = 0; i < length; i++)
        {
            plddt.Add((JsonNode?)Number(structure.ResiduePlddt(i)));
        }

        var response = new JsonObject
        {
            ["object"] = "bio.structure",
            ["model"] = leased.Name,
            ["length"] = length,
            ["sequence"] = structure.Sequence,
            ["recycles"] = recycles ?? leased.Client.DefaultRecycles,
            ["pdb"] = structure.ToPdb(),
            ["mean_plddt"] = Number(structure.MeanPlddt),
            ["ptm"] = Number(structure.Ptm),
            ["plddt"] = plddt,
        };
        if (includePae)
        {
            var rows = new JsonArray();
            var pae = structure.PredictedAlignedError.Span;
            for (int i = 0; i < length; i++)
            {
                rows.Add((JsonNode)Floats(pae.Slice(i * length, length)));
            }

            response["pae"] = rows;
        }

        response["usage"] = new JsonObject { ["tokens"] = length };
        SharplightRequestFeature.Of(http)?.AddInput(length);
        await HttpJson.WriteAsync(http, response);
    }

    /// <summary>The <paramref name="count"/> most likely pairs i &lt; j with j − i ≥ <paramref name="separation"/> (0-based), most likely first, ties by position.</summary>
    internal static List<(int I, int J, float Probability)> TopContacts(BioContactMap map, int count, int separation)
    {
        // A bounded min-heap over the upper triangle: L²/2 candidates, count kept.
        var heap = new PriorityQueue<(int I, int J, float P), (float P, int I, int J)>(Comparer<(float P, int I, int J)>.Create((a, b) =>
        {
            int c = a.P.CompareTo(b.P);
            // Among equal probabilities the later pair is "smaller", so the earlier pair survives.
            return c != 0 ? c : (b.I, b.J).CompareTo((a.I, a.J));
        }));
        for (int i = 0; i < map.Length; i++)
        {
            var row = map.Row(i);
            for (int j = i + separation; j < map.Length; j++)
            {
                float p = row[j];
                if (!float.IsFinite(p))
                {
                    continue;
                }

                if (heap.Count < count)
                {
                    heap.Enqueue((i, j, p), (p, i, j));
                }
                else if (heap.TryPeek(out _, out var least) && (p > least.P || (p == least.P && (i, j).CompareTo((least.I, least.J)) < 0)))
                {
                    heap.EnqueueDequeue((i, j, p), (p, i, j));
                }
            }
        }

        var result = new List<(int I, int J, float Probability)>(heap.Count);
        while (heap.TryDequeue(out var pair, out _))
        {
            result.Add((pair.I, pair.J, pair.P));
        }

        result.Reverse();
        return result;
    }

    private static JsonElement Body(JsonDocument document)
        => document.RootElement.ValueKind == JsonValueKind.Object ? document.RootElement : throw ApiException.BadRequest("The request body must be a JSON object.");

    private static string Sequence(JsonElement body)
        => body.Str("sequence") is { Length: > 0 } sequence ? sequence : throw ApiException.BadRequest("'sequence' is required: a non-empty string of residue letters.", "sequence");

    /// <summary><c>sequences</c>: an array of strings, or one string.</summary>
    private static List<string> Sequences(JsonElement body, int maxSequences)
    {
        const string Shape = "'sequences' must be a non-empty array of sequences (strings of residue letters) or a single string.";
        List<string> result = body.Get("sequences") switch
        {
            { ValueKind: JsonValueKind.String } one => [one.GetString()!],
            { ValueKind: JsonValueKind.Array } many => [.. many.EnumerateArray().Select(s => s.ValueKind == JsonValueKind.String ? s.GetString()! : throw ApiException.BadRequest(Shape, "sequences"))],
            _ => throw ApiException.BadRequest(Shape, "sequences"),
        };
        if (result.Count == 0 || result.Any(s => s.Length == 0))
        {
            throw ApiException.BadRequest(Shape, "sequences");
        }

        return result.Count <= maxSequences ? result
            : throw ApiException.BadRequest($"'sequences' has {result.Count} sequences; at most {maxSequences} are accepted.", "sequences");
    }

    private static JsonArray Floats(ReadOnlySpan<float> values)
    {
        var array = new JsonArray();
        foreach (float value in values)
        {
            array.Add((JsonNode?)(float.IsFinite(value) ? JsonValue.Create(value) : null));
        }

        return array;
    }

    // Non-finite numbers (a log-probability of -inf) become null, which JSON can carry.
    private static JsonValue? Number(double value) => double.IsFinite(value) ? JsonValue.Create(value) : null;

    private static Task<Leased<IBioSequenceModel>> Pick(HttpContext http, string? requested) => Pick<IBioSequenceModel>(http, requested, "biological sequence");

    private static async Task<Leased<TClient>> Pick<TClient>(HttpContext http, string? requested, string what)
        where TClient : class, ITaskClient
    {
        if (requested is null)
        {
            throw ApiException.BadRequest($"'model' is required: name the {what} model.", "model");
        }

        if (await HostTaskModels.TryAcquireAsync<TClient>(http, requested, what) is { } hosted)
        {
            return new Leased<TClient>(hosted.Client, hosted.Lease, requested);
        }

        throw ApiException.ModelNotFound($"The {what} model '{requested}' does not exist.", ApiErrors.IsAnthropic(http));
    }

    private readonly record struct Leased<TClient>(TClient Client, IDisposable Lease, string Name) : IDisposable
    {
        public void Dispose() => Lease.Dispose();
    }
}
