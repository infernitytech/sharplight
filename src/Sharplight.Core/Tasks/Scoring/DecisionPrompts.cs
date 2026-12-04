using System.Globalization;
using System.Text.Json.Nodes;

namespace Sharplight.Scoring;

/// <summary>
/// Renders typed decision questions (<see cref="DecisionRequest"/>, llama.cpp's <c>/v1/systemone</c> request) into span scoring prompts in a
/// model's own format (<see cref="DecisionPromptFormat"/>) and turns the option scores back into answers. The prompts follow the models'
/// reference encoders and the "systemone" templates llama.cpp's converter writes for them (pieces tokenized one by one; a value that is not
/// a string becomes compact JSON with sorted keys). <see cref="SpanScorerDecisions.DecideAsync"/> runs the whole request on an
/// <see cref="ISpanScorer"/>.
/// </summary>
public static class DecisionPrompts
{
    /// <summary>Most options of one question.</summary>
    public const int MaxOptionsPerQuestion = 255;

    /// <summary>Most levels of a score question (and at least 2).</summary>
    public const int MaxScoreLevels = 10;

    /// <summary>Most images of one request (llama.cpp's <c>DECISION_MAX_IMAGES</c>).</summary>
    public const int MaxImages = 8;

    /// <summary>Clef's marker of one image (Clef's <c>IMAGE_PLACEHOLDER</c>, the Qwen3.5-VL processor's image placeholder).</summary>
    public const string ClefImageMarker = "<|vision_start|><|image_pad|><|vision_end|>";

    private const string ClefSystemPrompt =
        "Read the complete state and schema. Decide every field jointly. Each answer must be exactly one of that field's allowed options.";

    /// <summary>The prompt format of a span head type (<see cref="Models.WellKnown.SpanHeadType"/>), or <see langword="null"/> for an unknown one.</summary>
    /// <param name="spanHeadType">The head type: "joint_schema" (Clef) or "endpoint" (Decision 2.0).</param>
    /// <returns>The format.</returns>
    public static DecisionPromptFormat? ForSpanHead(string? spanHeadType) => spanHeadType switch
    {
        "joint_schema" => DecisionPromptFormat.Clef,
        "endpoint" => DecisionPromptFormat.VllmDecision2,
        _ => null,
    };

    /// <summary>The llama.cpp name of a question kind: "choice", "score" or "noul".</summary>
    /// <param name="kind">The kind.</param>
    /// <returns>The name.</returns>
    public static string KindName(QuestionKind kind) => kind switch
    {
        QuestionKind.Binary => "noul",
        QuestionKind.Score => "score",
        _ => "choice",
    };

    /// <summary>
    /// Checks <paramref name="request"/> as llama.cpp does for the format: a state, at least one question with unique ids, instructions, a
    /// non-empty choice with unique keys, 2 to <see cref="MaxScoreLevels"/> levels, at most <see cref="MaxOptionsPerQuestion"/> options;
    /// Decision 2.0 also wants the state, instructions and descriptions as text, an object or an array, at least 2 options per choice and
    /// only "true" / "false" described for yes/no (other formats ignore other keys).
    /// </summary>
    /// <param name="format">The prompt format.</param>
    /// <param name="request">The request.</param>
    /// <exception cref="ArgumentException">The request is invalid; the message names the field (<c>questions.&lt;id&gt;: ...</c>).</exception>
    /// <exception cref="NotSupportedException">The request has images and the format takes none (Decision 2.0).</exception>
    public static void Validate(DecisionPromptFormat format, DecisionRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        bool strict = format == DecisionPromptFormat.VllmDecision2;
        if (request.State is null)
        {
            throw new ArgumentException("\"state\" must be provided.");
        }

        if (strict && !DecisionJson.IsPayload(request.State))
        {
            throw new ArgumentException("\"state\" must be text, an object or an array.");
        }

        if (request.Questions is not { Count: > 0 })
        {
            throw new ArgumentException("\"questions\" must be a non-empty object.");
        }

        if (request.Images is { Count: > 0 } images)
        {
            if (format != DecisionPromptFormat.Clef)
            {
                throw new NotSupportedException("Decision 2.0 prompts take no images.");
            }

            if (images.Count > MaxImages)
            {
                throw new ArgumentException($"\"images\": too many images, the maximum is {MaxImages}.");
            }

            foreach (var image in images)
            {
                ArgumentNullException.ThrowIfNull(image, nameof(request));
            }
        }

        var ids = new HashSet<string>(StringComparer.Ordinal);
        foreach (var q in request.Questions)
        {
            ArgumentNullException.ThrowIfNull(q, nameof(request));
            if (!ids.Add(q.Id))
            {
                throw new ArgumentException($"questions.{q.Id}: the id is given twice.");
            }

            ArgumentException Error(string message) => new($"questions.{q.Id}: {message}");
            if (q.Instructions is null)
            {
                throw Error("\"instructions\" must be provided.");
            }

            if (strict && (!DecisionJson.IsPayload(q.Instructions) || DecisionJson.Text(q.Instructions).Length == 0))
            {
                throw Error("\"instructions\" must be non-empty text, an object or an array.");
            }

            if (format == DecisionPromptFormat.Clef && DecisionJson.Text(q.Instructions).Length == 0)
            {
                throw Error("the instructions of a question must not be empty.");
            }

            var criteria = q.Criteria ?? [];
            switch (q.Kind)
            {
                case QuestionKind.Choice:
                    if (criteria.Count == 0)
                    {
                        throw Error("\"criteria\" must be a non-empty object.");
                    }

                    if (criteria.Select(o => o.Key).Distinct(StringComparer.Ordinal).Count() != criteria.Count)
                    {
                        throw Error("option keys must be unique.");
                    }

                    if (strict && criteria.Any(o => o.Key.Length == 0 || !(o.Description is null || DecisionJson.IsPayload(o.Description))))
                    {
                        throw Error("option keys must be non-empty, descriptions must be null, text, an object or an array.");
                    }

                    if (strict && criteria.Count < 2)
                    {
                        throw Error("\"criteria\" must have at least 2 options.");
                    }

                    break;
                case QuestionKind.Score:
                    if (criteria.Count < 2 || criteria.Count > MaxScoreLevels)
                    {
                        throw Error($"\"criteria\" must be an array of 2 to {MaxScoreLevels} levels.");
                    }

                    if (strict && criteria.Any(o => !DecisionJson.IsPayload(o.Description)))
                    {
                        throw Error("level descriptions must be text, an object or an array.");
                    }

                    break;
                case QuestionKind.Binary:
                    // Other keys are ignored, except by Decision 2.0 (llama.cpp's strict payload rule).
                    if (strict && criteria.Any(o => o.Key is not ("true" or "false") || !DecisionJson.IsPayload(o.Description)))
                    {
                        throw Error("\"criteria\" may only describe \"false\" and \"true\" with text, an object or an array.");
                    }

                    break;
                default:
                    throw Error("\"type\" must be one of: choice, score, noul.");
            }

            if (criteria.Count > MaxOptionsPerQuestion)
            {
                throw Error($"too many options ({criteria.Count}), this model supports at most {MaxOptionsPerQuestion}.");
            }
        }
    }

    /// <summary>
    /// The options of <paramref name="question"/> in the order the model scores them: Clef sorts a choice by key and puts yes/no as
    /// [true, false]; Decision 2.0 keeps a choice in request order and puts yes/no as [false, true], or [true, false] when the criteria describe
    /// both with "true" first. Yes/no options without a description get none (the prompt fills in the format's default).
    /// </summary>
    /// <param name="format">The prompt format.</param>
    /// <param name="question">The question.</param>
    /// <returns>The options.</returns>
    public static IReadOnlyList<DecisionOption> Options(DecisionPromptFormat format, DecisionQuestion question)
    {
        ArgumentNullException.ThrowIfNull(question);
        var criteria = question.Criteria ?? [];
        switch (question.Kind)
        {
            case QuestionKind.Choice when format == DecisionPromptFormat.Clef:
                return [.. criteria.OrderBy(o => o.Key, StringComparer.Ordinal)];
            case QuestionKind.Binary:
                DecisionOption Described(string key) => criteria.FirstOrDefault(o => o.Key == key) ?? new DecisionOption(key);
                bool trueFirst = format == DecisionPromptFormat.Clef || (criteria.Count == 2 && criteria[0].Key == "true");
                return trueFirst ? [Described("true"), Described("false")] : [Described("false"), Described("true")];
            default:
                return criteria;
        }
    }

    /// <summary>
    /// Renders <paramref name="request"/> (validated first): one prompt with every question for <see cref="DecisionPromptFormat.Clef"/>, one prompt
    /// per question for <see cref="DecisionPromptFormat.VllmDecision2"/>.
    /// </summary>
    /// <param name="format">The prompt format.</param>
    /// <param name="request">The request.</param>
    /// <returns>The prompts.</returns>
    /// <exception cref="ArgumentException">The request is invalid (<see cref="Validate"/>).</exception>
    public static IReadOnlyList<DecisionPrompt> Render(DecisionPromptFormat format, DecisionRequest request)
    {
        Validate(format, request);
        return format switch
        {
            DecisionPromptFormat.Clef => [RenderClef(request)],
            DecisionPromptFormat.VllmDecision2 => [.. request.Questions.Select((q, i) => RenderDecision2(request.State, q, i))],
            _ => throw new ArgumentOutOfRangeException(nameof(format), format, "Unknown decision prompt format."),
        };
    }

    /// <summary>
    /// The answer to <paramref name="question"/> from the raw scores of its <paramref name="options"/> (model order): a softmax gives the
    /// probabilities, calibrated as llama.cpp does when <paramref name="calibration"/> is given (the score bias of a score question's level
    /// count is added to the scores first, then they are divided by the question's temperature); a choice answers the most probable key, a score the expected level; the confidence is the normalized entropy for
    /// Decision 2.0, else (p_max - 1/n) / (1 - 1/n) for a choice and 1 - (mean distance to the mode / that of a uniform distribution) for a score.
    /// </summary>
    /// <param name="format">The prompt format.</param>
    /// <param name="question">The question.</param>
    /// <param name="options">Its options in model order (<see cref="Options"/>).</param>
    /// <param name="scores">One raw score per option.</param>
    /// <param name="calibration">The model's calibration (<see cref="ISpanScorer.DecisionCalibration"/>), or <see langword="null"/> for none.</param>
    /// <returns>The answer.</returns>
    /// <exception cref="ArgumentException">The counts differ, or a score is NaN or +∞.</exception>
    public static DecisionAnswer Answer(DecisionPromptFormat format, DecisionQuestion question, IReadOnlyList<DecisionOption> options, IReadOnlyList<float> scores,
        DecisionCalibration? calibration = null)
    {
        ArgumentNullException.ThrowIfNull(question);
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(scores);
        int n = options.Count;
        if (scores.Count != n || n == 0)
        {
            throw new ArgumentException($"Question '{question.Id}' has {n} options but {scores.Count} scores.", nameof(scores));
        }

        if (scores.Any(s => float.IsNaN(s) || float.IsPositiveInfinity(s)))
        {
            throw new ArgumentException($"The model could not evaluate question '{question.Id}' (a score is NaN or infinite).", nameof(scores));
        }

        // llama.cpp format_answer: the score bias of the level count first, then the temperature.
        calibration ??= DecisionCalibration.None;
        var logits = scores.Select(s => (double)s).ToArray();
        if (question.Kind == QuestionKind.Score && calibration.ScoreBias(n) is { } bias)
        {
            for (int i = 0; i < n; i++)
            {
                logits[i] += bias[i];
            }
        }

        double temperature = calibration.Temperature(question.Kind, n);
        double max = logits.Max();
        var p = logits.Select(s => Math.Exp((s - max) / temperature)).ToArray();
        double sum = p.Sum();
        for (int i = 0; i < n; i++)
        {
            p[i] /= sum;
        }

        var probabilities = options.Select((o, i) => new KeyValuePair<string, double>(o.Key, p[i])).ToArray();
        switch (question.Kind)
        {
            case QuestionKind.Binary:
                int t = options.ToList().FindIndex(o => o.Key == "true");
                return new DecisionAnswer(question.Id, question.Kind, probabilities, ProbabilityTrue: t >= 0 ? p[t] : null);
            case QuestionKind.Choice:
                int best = Array.IndexOf(p, p.Max());
                double choiceConfidence = format == DecisionPromptFormat.VllmDecision2 ? Entropy(p) : ChoiceConfidence(p);
                return new DecisionAnswer(question.Id, question.Kind, probabilities, Choice: options[best].Key, Confidence: choiceConfidence);
            default:
                double expected = 0;
                for (int i = 0; i < n; i++)
                {
                    expected += i * p[i];
                }

                // Decision 2.0 (llama.cpp's canonical legend): a description that is not text is returned as its JSON text.
                var legend = options.Select(o => format == DecisionPromptFormat.VllmDecision2 && !(o.Description is JsonValue v && v.GetValueKind() == System.Text.Json.JsonValueKind.String)
                    ? o with { Description = JsonValue.Create(DecisionJson.Write(o.Description)) } : o).ToArray();
                double scoreConfidence = format == DecisionPromptFormat.VllmDecision2 ? Entropy(p) : ScoreConfidence(p);
                return new DecisionAnswer(question.Id, question.Kind, probabilities, Score: expected, Legend: legend, Confidence: scoreConfidence);
        }
    }

    private static double ChoiceConfidence(double[] p)
    {
        if (p.Length < 2)
        {
            return 1;
        }

        double uniform = 1.0 / p.Length;
        return Math.Max(0, (p.Max() - uniform) / (1 - uniform));
    }

    private static double ScoreConfidence(double[] p)
    {
        if (p.Length < 2)
        {
            return 1;
        }

        int n = p.Length;
        int mode = Array.IndexOf(p, p.Max());
        double dist = 0;
        double uniform = 0;
        for (int i = 0; i < n; i++)
        {
            dist += p[i] * Math.Abs(i - mode);
            uniform += Math.Abs(i - (n - 1) / 2.0) / n;
        }

        return Math.Max(0, 1 - dist / uniform);
    }

    private static double Entropy(double[] p)
    {
        if (p.Length < 2)
        {
            return 1;
        }

        double h = -p.Where(x => x > 0).Sum(x => x * Math.Log(x));
        return Math.Clamp(1 - h / Math.Log(p.Length), 0, 1);
    }

    /// <summary>
    /// Clef (cloudflare/clef-flash <c>encode_record</c>): ChatML with the images (<see cref="ClefImageMarker"/> each, then a newline), the state and
    /// every question as a schema field.
    /// </summary>
    private static DecisionPrompt RenderClef(DecisionRequest request)
    {
        var segments = new List<PromptSegment>
        {
            new($"<|im_start|>system\n{ClefSystemPrompt}<|im_end|>\n<|im_start|>user\nSTATE:\n"),
        };

        // Images (encode_record's _encode_media, llama.cpp's media markers): one marker per image and a newline, before the state text.
        int images = request.Images?.Count ?? 0;
        if (images > 0)
        {
            segments.Add(new(string.Concat(Enumerable.Repeat(ClefImageMarker, images)) + "\n", PromptSegmentRole.Media));
        }

        segments.Add(new(DecisionJson.Text(request.State)));
        segments.Add(new("\n\nSCHEMA FIELDS:\n"));
        var options = new List<IReadOnlyList<DecisionOption>>();
        for (int qi = 0; qi < request.Questions.Count; qi++)
        {
            var q = request.Questions[qi];
            segments.Add(new($"\nFIELD {(qi + 1).ToString(CultureInfo.InvariantCulture)}\nID: {q.Id}\nTYPE: {KindName(q.Kind)}\nINSTRUCTION: "));
            segments.Add(new(DecisionJson.Text(q.Instructions), PromptSegmentRole.Question, q.Kind));
            segments.Add(new("\nALLOWED OPTIONS:\n"));
            var ordered = Options(DecisionPromptFormat.Clef, q);
            for (int oi = 0; oi < ordered.Count; oi++)
            {
                var o = ordered[oi];
                var description = o.Description ?? (q.Kind == QuestionKind.Binary
                    ? JsonValue.Create(o.Key == "true" ? "The proposition is true or the answer is yes." : "The proposition is false or the answer is no.")
                    : null);
                var semantics = new JsonObject();
                if (description is not null)
                {
                    semantics["description"] = description.DeepClone();
                }

                semantics["option_id"] = o.Key;
                segments.Add(new($"OPTION {(oi + 1).ToString(CultureInfo.InvariantCulture)}: "));
                segments.Add(new(DecisionJson.Write(semantics), PromptSegmentRole.Option));
                segments.Add(new("\n"));
            }

            segments.Add(new("END FIELD\n"));
            options.Add(ordered);
        }

        segments.Add(new("\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:"));
        return new DecisionPrompt(segments, [.. Enumerable.Range(0, request.Questions.Count)], options);
    }

    /// <summary>
    /// Decision 2.0 (vllm-sr Decision-2.0 <c>decision_model.segments</c>): the context and question, each option as its own piece after an
    /// "&lt;option&gt;" piece (the head reads its last token), then the question span.
    /// </summary>
    private static DecisionPrompt RenderDecision2(JsonNode? state, DecisionQuestion q, int index)
    {
        var segments = new List<PromptSegment>
        {
            new($"Context:\n{DecisionJson.Text(state)}\n\nTask type: {KindName(q.Kind)}\nQuestion:\n{DecisionJson.Text(q.Instructions)}\nOptions:"),
        };
        var ordered = Options(DecisionPromptFormat.VllmDecision2, q);
        foreach (var o in ordered)
        {
            var description = o.Description ?? (q.Kind == QuestionKind.Binary ? JsonValue.Create(o.Key == "true" ? "Yes" : "No") : null);
            var option = new JsonObject { ["description"] = description?.DeepClone(), ["key"] = o.Key };
            segments.Add(new("\n<option>\n"));
            segments.Add(new(DecisionJson.Write(option) + "\n</option>", PromptSegmentRole.Option));
        }

        segments.Add(new("\n\nSelect the single option best supported by the context and instructions.\nDecision:", PromptSegmentRole.Question, q.Kind));
        return new DecisionPrompt(segments, [index], [ordered]);
    }
}
