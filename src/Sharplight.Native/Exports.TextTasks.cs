using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text.Json;
using System.Text.Json.Nodes;
using Sharplight.Classification;
using Sharplight.Embeddings;
using Sharplight.Models;
using Sharplight.Scoring;
using Sharplight.TimeSeries;
using Sharplight.Vision;

namespace Sharplight.Native;

/// <summary>
/// The text and retrieval task functions of <c>include/sharplight.h</c> (#1490): multi-vector and sparse embeddings, zero-shot classification,
/// token classification, entity extraction, span scoring (with images and typed decisions, #1497) and time series forecasting.
/// </summary>
internal static unsafe partial class Exports
{
    /// <summary>Flags <c>SHARPLIGHT_ZERO_SHOT_*</c>.</summary>
    private const uint ZeroShotMultiLabel = 1;
    private const uint ZeroShotNoTruncate = 2;

    /// <summary>Flags <c>SHARPLIGHT_ENTITIES_*</c>.</summary>
    private const uint EntitiesNested = 1;
    private const uint EntitiesMultiLabel = 2;

    /// <summary>Flag <c>SHARPLIGHT_SPANS_NO_SPECIAL_TOKENS</c>.</summary>
    private const uint SpansNoSpecialTokens = 1;

    /// <summary>Flags <c>SHARPLIGHT_DECISION_*</c>.</summary>
    private const uint DecisionJson = 1;
    private const uint DecisionNoSpecialTokens = 2;

    /// <summary>Flags <c>SHARPLIGHT_FORECAST_*</c>.</summary>
    private const uint ForecastSeed = 1;
    private const uint ForecastAutoPatch = 2;
    private const uint ForecastJoint = 4;

    /// <summary>Values of one series or covariate at most: a garbage length must not read through the host's memory.</summary>
    private const nuint MaxSeriesLength = 1 << 26;

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_embed_multi_vector", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelEmbedMultiVector(nint model, byte** texts, nuint count, void* options, nint* result, byte** error)
    {
        return Guard(error, result, "result", () =>
        {
            var started = Stopwatch.GetTimestamp();
            var inputs = ReadTexts(texts, count, "texts");
            var read = options == null ? default : ReadSized<NativeMultiVectorOptions>(options, *(uint*)options, "sharplight_multi_vector_options");
            var (inputType, truncate) = EmbedFlags(read.Flags);
            var embedding = new MultiVectorEmbeddingOptions { InputType = inputType, Truncate = truncate };
            var cancellation = Cancellation(read.Cancellation);
            var output = NativeOutput.Read(read.Output, "options.output");
            OnModel(model, (e, m) => *result = e.OnTask<IMultiVectorEmbedder, nint>(m, ModelKinds.MultiVectorEmbedding, cancellation, (embedder, token) =>
            {
                using var embeddings = embedder.EmbedAsync(inputs, embedding, token).GetAwaiter().GetResult();
                return (nint)NativeTextTaskResults.MultiVector(embeddings, embedder.Dimensions, Stopwatch.GetElapsedTime(started), output);
            }));
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_embed_sparse", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelEmbedSparse(nint model, byte** texts, nuint count, void* options, nint* result, byte** error)
    {
        return Guard(error, result, "result", () =>
        {
            var started = Stopwatch.GetTimestamp();
            var inputs = ReadTexts(texts, count, "texts");
            var read = options == null ? default : ReadSized<NativeSparseEmbeddingOptions>(options, *(uint*)options, "sharplight_sparse_embedding_options");
            if (read.Reserved != 0)
            {
                throw NativeApiException.InvalidArgument("options.reserved is not 0.");
            }

            var (inputType, truncate) = EmbedFlags(read.Flags);
            if (read.MaxEntries < 0)
            {
                throw NativeApiException.InvalidArgument($"options.max_entries {read.MaxEntries} is negative.");
            }

            var embedding = new SparseEmbeddingOptions
            {
                InputType = inputType,
                Truncate = truncate,
                MaxEntries = read.MaxEntries > 0 ? read.MaxEntries : null,
            };
            var cancellation = Cancellation(read.Cancellation);
            OnModel(model, (e, m) => *result = e.OnTask<ISparseEmbedder, nint>(m, ModelKinds.SparseEmbedding, cancellation, (embedder, token) =>
            {
                var embeddings = embedder.EmbedAsync(inputs, embedding, token).GetAwaiter().GetResult();
                return (nint)NativeTextTaskResults.Sparse(embeddings, embedder.VocabularySize, Stopwatch.GetElapsedTime(started));
            }));
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_classify_zero_shot", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelClassifyZeroShot(nint model, byte** texts, nuint count, byte** labels, nuint labelCount, void* options, nint* result, byte** error)
    {
        return Guard(error, result, "result", () =>
        {
            var started = Stopwatch.GetTimestamp();
            var inputs = ReadTexts(texts, count, "texts");
            var candidates = ReadLabels(labels, labelCount, "labels", "label_count");
            var read = options == null ? default : ReadSized<NativeZeroShotOptions>(options, *(uint*)options, "sharplight_zero_shot_options");
            if ((read.Flags & ~(ZeroShotMultiLabel | ZeroShotNoTruncate)) != 0)
            {
                throw NativeApiException.InvalidArgument($"options.flags 0x{read.Flags:x} has unknown flags.");
            }

            var template = Utf8.Read(read.HypothesisTemplate, "options.hypothesis_template");
            if (template is not null && !template.Contains("{}", StringComparison.Ordinal))
            {
                throw NativeApiException.InvalidArgument($"options.hypothesis_template \"{template}\" has no {{}} for the label.");
            }

            var classification = new ZeroShotClassificationOptions
            {
                HypothesisTemplate = template ?? ZeroShotClassificationOptions.DefaultHypothesisTemplate,
                MultiLabel = (read.Flags & ZeroShotMultiLabel) != 0,
                Truncate = (read.Flags & ZeroShotNoTruncate) == 0,
            };
            var cancellation = Cancellation(read.Cancellation);
            OnModel(model, (e, m) => *result = e.OnTask<IZeroShotTextClassifier, nint>(m, ModelKinds.ZeroShotClassification, cancellation, (classifier, token) =>
            {
                var classified = classifier.ClassifyAsync(inputs, candidates, classification, token).GetAwaiter().GetResult();
                return (nint)NativeTaskResults.Classification(classified, Stopwatch.GetElapsedTime(started));
            }));
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_classify_tokens", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelClassifyTokens(nint model, byte** texts, nuint count, void* options, nint* result, byte** error)
    {
        return Guard(error, result, "result", () =>
        {
            var started = Stopwatch.GetTimestamp();
            var inputs = ReadTexts(texts, count, "texts");
            var read = options == null ? default : ReadSized<NativeTokenClassificationOptions>(options, *(uint*)options, "sharplight_token_classification_options");
            var aggregation = read.Aggregation switch
            {
                0 or 2 => TokenAggregation.Simple,
                1 => TokenAggregation.None,
                3 => TokenAggregation.First,
                4 => TokenAggregation.Average,
                5 => TokenAggregation.Max,
                _ => throw NativeApiException.InvalidArgument($"options.aggregation {read.Aggregation} is not a sharplight_aggregation."),
            };
            var classification = new TokenClassificationOptions { Aggregation = aggregation };
            if (read.IgnoreLabels != null)
            {
                if (read.IgnoreLabelCount > MaxTexts)
                {
                    throw NativeApiException.InvalidArgument($"options.ignore_label_count {read.IgnoreLabelCount} is more than {MaxTexts}.");
                }

                var ignore = new string[(int)read.IgnoreLabelCount];
                for (int i = 0; i < ignore.Length; i++)
                {
                    ignore[i] = Utf8.Read(read.IgnoreLabels[i], $"options.ignore_labels[{i}]")
                        ?? throw NativeApiException.InvalidArgument($"options.ignore_labels[{i}] is NULL.");
                }

                classification = classification with { IgnoreLabels = ignore };
            }
            else if (read.IgnoreLabelCount != 0)
            {
                throw NativeApiException.InvalidArgument("options.ignore_labels is NULL but ignore_label_count is not 0.");
            }

            var cancellation = Cancellation(read.Cancellation);
            OnModel(model, (e, m) => *result = e.OnTask<ITokenClassifier, nint>(m, ModelKinds.TokenClassification, cancellation, (classifier, token) =>
            {
                var classified = classifier.ClassifyAsync(inputs, classification, token).GetAwaiter().GetResult();
                return (nint)NativeTextTaskResults.Entities(inputs, [.. classified.Select(text => (text.Entities, text.TokenCount))],
                    Stopwatch.GetElapsedTime(started));
            }));
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_extract_entities", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelExtractEntities(nint model, byte** texts, nuint count, byte** labels, nuint labelCount, void* options, nint* result, byte** error)
    {
        return Guard(error, result, "result", () =>
        {
            var started = Stopwatch.GetTimestamp();
            var inputs = ReadTexts(texts, count, "texts");
            var types = ReadLabels(labels, labelCount, "labels", "label_count");
            if (types.Any(string.IsNullOrWhiteSpace))
            {
                throw NativeApiException.InvalidArgument("labels has an empty entity type.");
            }

            var read = options == null ? default : ReadSized<NativeEntityOptions>(options, *(uint*)options, "sharplight_entity_options");
            if (read.Reserved != 0)
            {
                throw NativeApiException.InvalidArgument("options.reserved is not 0.");
            }

            if ((read.Flags & ~(EntitiesNested | EntitiesMultiLabel)) != 0)
            {
                throw NativeApiException.InvalidArgument($"options.flags 0x{read.Flags:x} has unknown flags.");
            }

            if (!(read.Threshold is >= 0f and < 1f))
            {
                throw NativeApiException.InvalidArgument($"options.threshold {read.Threshold} is not between 0 and 1 (0 = 0.5).");
            }

            var extraction = new EntityExtractionOptions
            {
                Threshold = read.Threshold > 0 ? read.Threshold : new EntityExtractionOptions().Threshold,
                Flat = (read.Flags & EntitiesNested) == 0,
                MultiLabel = (read.Flags & EntitiesMultiLabel) != 0,
            };
            var cancellation = Cancellation(read.Cancellation);
            OnModel(model, (e, m) => *result = e.OnTask<IEntityExtractor, nint>(m, ModelKinds.EntityExtraction, cancellation, (extractor, token) =>
            {
                if (types.Length > extractor.MaxEntityTypes)
                {
                    throw NativeApiException.InvalidArgument($"label_count {types.Length} is more than the model's {extractor.MaxEntityTypes} entity types per call.");
                }

                var extracted = extractor.ExtractAsync(inputs, types, extraction, token).GetAwaiter().GetResult();
                return (nint)NativeTextTaskResults.Entities(inputs, [.. extracted.Select(text => (text.Entities, text.TokenCount))],
                    Stopwatch.GetElapsedTime(started));
            }));
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_score_spans", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelScoreSpans(nint model, NativePromptSegment* segments, nuint segmentCount, void* options, nint* result, byte** error)
    {
        return Guard(error, result, "result", () =>
        {
            var started = Stopwatch.GetTimestamp();
            if (segmentCount == 0)
            {
                throw NativeApiException.InvalidArgument("segment_count is 0: the prompt is empty.");
            }

            if (segmentCount > MaxTexts)
            {
                throw NativeApiException.InvalidArgument($"segment_count {segmentCount} is more than {MaxTexts} segments in one prompt.");
            }

            if (segments == null)
            {
                throw NativeApiException.InvalidArgument("segments is NULL.");
            }

            var prompt = new PromptSegment[(int)segmentCount];
            for (int i = 0; i < prompt.Length; i++)
            {
                var text = Utf8.Read(segments[i].Text, $"segments[{i}].text") ?? throw NativeApiException.InvalidArgument($"segments[{i}].text is NULL.");
                var role = segments[i].Role switch
                {
                    0 => PromptSegmentRole.Text,
                    1 => PromptSegmentRole.Question,
                    2 => PromptSegmentRole.Option,
                    3 => PromptSegmentRole.Media,
                    _ => throw NativeApiException.InvalidArgument($"segments[{i}].role {segments[i].Role} is not a sharplight_segment_role."),
                };
                var kind = segments[i].Kind switch
                {
                    0 => QuestionKind.Choice,
                    1 => QuestionKind.Binary,
                    2 => QuestionKind.Score,
                    _ => throw NativeApiException.InvalidArgument($"segments[{i}].kind {segments[i].Kind} is not a sharplight_question_kind."),
                };
                if (role is PromptSegmentRole.Question or PromptSegmentRole.Option && text.Length == 0)
                {
                    throw NativeApiException.InvalidArgument($"segments[{i}] is an empty {(role == PromptSegmentRole.Question ? "question" : "option")}.");
                }

                prompt[i] = new PromptSegment(text, role, kind);
            }

            var read = options == null ? default : ReadSized<NativeSpanScoringOptions>(options, *(uint*)options, "sharplight_span_scoring_options");
            if ((read.Flags & ~SpansNoSpecialTokens) != 0)
            {
                throw NativeApiException.InvalidArgument($"options.flags 0x{read.Flags:x} has unknown flags.");
            }

            var images = ReadDecisionImages(read.Images, read.ImageCount, "options.images");
            var scoring = new SpanScoringOptions { ParseSpecialTokens = (read.Flags & SpansNoSpecialTokens) == 0 };
            int questions = prompt.Count(segment => segment.Role == PromptSegmentRole.Question);
            var cancellation = Cancellation(read.Cancellation);
            OnModel(model, (e, m) => *result = e.OnTask<ISpanScorer, nint>(m, ModelKinds.SpanScoring, cancellation, (scorer, token) =>
            {
                var scored = images.Length > 0
                    ? scorer.ScoreWithImagesAsync(prompt, images, scoring, token).GetAwaiter().GetResult()
                    : scorer.ScoreAsync(prompt, scoring, token).GetAwaiter().GetResult();
                return (nint)NativeTextTaskResults.Spans(scored, questions, Stopwatch.GetElapsedTime(started));
            }));
        });
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_decide", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelDecide(nint model, byte* state, NativeDecisionQuestion* questions, nuint questionCount, void* options, nint* result, byte** error)
    {
        return Guard(error, result, "result", () =>
        {
            var started = Stopwatch.GetTimestamp();
            var read = options == null ? default : ReadSized<NativeDecisionOptions>(options, *(uint*)options, "sharplight_decision_options");
            if (read.Reserved != 0)
            {
                throw NativeApiException.InvalidArgument("options.reserved is not 0.");
            }

            if ((read.Flags & ~(DecisionJson | DecisionNoSpecialTokens)) != 0)
            {
                throw NativeApiException.InvalidArgument($"options.flags 0x{read.Flags:x} has unknown flags.");
            }

            DecisionPromptFormat? format = read.Format switch
            {
                0 => null,
                1 => DecisionPromptFormat.Clef,
                2 => DecisionPromptFormat.VllmDecision2,
                _ => throw NativeApiException.InvalidArgument($"options.format {read.Format} is not a sharplight_decision_format."),
            };
            bool json = (read.Flags & DecisionJson) != 0;
            var request = new DecisionRequest(
                DecisionValue(state, json, "state") ?? throw NativeApiException.InvalidArgument("state is NULL."),
                ReadDecisionQuestions(questions, questionCount, json),
                ReadDecisionImages(read.Images, read.ImageCount, "options.images") is { Length: > 0 } images ? images : null);
            var scoring = new SpanScoringOptions { ParseSpecialTokens = (read.Flags & DecisionNoSpecialTokens) == 0 };
            var cancellation = Cancellation(read.Cancellation);
            OnModel(model, (e, m) => *result = e.OnTask<ISpanScorer, nint>(m, ModelKinds.SpanScoring, cancellation, (scorer, token) =>
            {
                var decided = scorer.DecideAsync(request, format, scoring, token).GetAwaiter().GetResult();
                return (nint)NativeTextTaskResults.Decisions(decided, Stopwatch.GetElapsedTime(started));
            }));
        });
    }

    /// <summary>The images of a span scoring prompt or a decision request: none for a count of 0, at most <see cref="DecisionPrompts.MaxImages"/>.</summary>
    private static RgbImage[] ReadDecisionImages(void* images, nuint count, string name)
    {
        if (count == 0)
        {
            return [];
        }

        if (count > DecisionPrompts.MaxImages)
        {
            throw NativeApiException.InvalidArgument($"{name}: {count} images are more than {DecisionPrompts.MaxImages} in one prompt.");
        }

        return ReadImages(images, count, name);
    }

    /// <summary>The questions of <c>sharplight_model_decide</c>.</summary>
    private static DecisionQuestion[] ReadDecisionQuestions(NativeDecisionQuestion* questions, nuint count, bool json)
    {
        if (count == 0)
        {
            throw NativeApiException.InvalidArgument("question_count is 0: there are no questions.");
        }

        if (count > MaxTexts)
        {
            throw NativeApiException.InvalidArgument($"question_count {count} is more than {MaxTexts} questions in one call.");
        }

        if (questions == null)
        {
            throw NativeApiException.InvalidArgument("questions is NULL.");
        }

        var result = new DecisionQuestion[(int)count];
        for (int i = 0; i < result.Length; i++)
        {
            var q = questions[i];
            string name = $"questions[{i}]";
            var id = Utf8.Read(q.Id, $"{name}.id") ?? throw NativeApiException.InvalidArgument($"{name}.id is NULL.");
            if (q.Reserved != 0)
            {
                throw NativeApiException.InvalidArgument($"{name}.reserved is not 0.");
            }

            var kind = q.Kind switch
            {
                0 => QuestionKind.Choice,
                1 => QuestionKind.Binary,
                2 => QuestionKind.Score,
                _ => throw NativeApiException.InvalidArgument($"{name}.kind {q.Kind} is not a sharplight_question_kind."),
            };
            var instructions = DecisionValue(q.Instructions, json, $"{name}.instructions")
                ?? throw NativeApiException.InvalidArgument($"{name}.instructions is NULL.");
            if (q.OptionCount > DecisionPrompts.MaxOptionsPerQuestion)
            {
                throw NativeApiException.InvalidArgument($"{name}.option_count {q.OptionCount} is more than {DecisionPrompts.MaxOptionsPerQuestion}.");
            }

            if (q.OptionCount > 0 && q.Options == null)
            {
                throw NativeApiException.InvalidArgument($"{name}.options is NULL but option_count is not 0.");
            }

            var options = new DecisionOption[(int)q.OptionCount];
            for (int j = 0; j < options.Length; j++)
            {
                string option = $"{name}.options[{j}]";
                var key = kind == QuestionKind.Score ? j.ToString(System.Globalization.CultureInfo.InvariantCulture)
                    : Utf8.Read(q.Options[j].Key, $"{option}.key") ?? throw NativeApiException.InvalidArgument($"{option}.key is NULL.");
                options[j] = new DecisionOption(key, DecisionValue(q.Options[j].Description, json, $"{option}.description"));
            }

            result[i] = new DecisionQuestion(id, kind, instructions, options);
        }

        return result;
    }

    /// <summary>A value of a decision request: plain text, or JSON with <c>SHARPLIGHT_DECISION_JSON</c>; null for NULL (and for JSON <c>null</c>).</summary>
    private static JsonNode? DecisionValue(byte* value, bool json, string name)
    {
        var text = Utf8.Read(value, name);
        if (text is null)
        {
            return null;
        }

        if (!json)
        {
            return JsonValue.Create(text);
        }

        try
        {
            return JsonNode.Parse(text);
        }
        catch (JsonException ex)
        {
            throw NativeApiException.InvalidArgument($"{name} is not valid JSON: {ex.Message}");
        }
    }

    [UnmanagedCallersOnly(EntryPoint = "sharplight_model_forecast", CallConvs = [typeof(CallConvCdecl)])]
    public static int ModelForecast(nint model, NativeSeries* series, nuint count, void* options, nint* result, byte** error)
    {
        return Guard(error, result, "result", () =>
        {
            var started = Stopwatch.GetTimestamp();
            if (count == 0)
            {
                throw NativeApiException.InvalidArgument("count is 0: there are no series.");
            }

            if (count > MaxTexts)
            {
                throw NativeApiException.InvalidArgument($"count {count} is more than {MaxTexts} series in one call.");
            }

            if (series == null)
            {
                throw NativeApiException.InvalidArgument("series is NULL.");
            }

            var histories = new ReadOnlyMemory<float>[(int)count];
            for (int i = 0; i < histories.Length; i++)
            {
                histories[i] = ReadValues(series[i].Values, series[i].Length, $"series[{i}]");
                if (histories[i].Length == 0)
                {
                    throw NativeApiException.InvalidArgument($"series[{i}] is empty.");
                }
            }

            var read = options == null ? default : ReadSized<NativeForecastOptions>(options, *(uint*)options, "sharplight_forecast_options");
            var (forecast, covariates) = ForecastOptions(read);
            bool joint = (read.Flags & ForecastJoint) != 0 || covariates.Length > 0;
            if (joint && histories.Any(history => history.Length != histories[0].Length))
            {
                throw NativeApiException.InvalidArgument("The series of a joint forecast must be of one length (aligned).");
            }

            if (covariates.Any(covariate => covariate.History.Length != histories[0].Length))
            {
                throw NativeApiException.InvalidArgument($"Every covariate's history must be as long as the series ({histories[0].Length} values).");
            }

            var cancellation = Cancellation(read.Cancellation);
            OnModel(model, (e, m) => *result = e.OnTask<ITimeSeriesForecaster, nint>(m, ModelKinds.TimeSeriesForecasting, cancellation, (forecaster, token) =>
            {
                if (joint && !forecaster.SupportsCovariates)
                {
                    throw new NativeApiException(NativeStatus.ModelUnsupported,
                        $"The model forecasts no several series jointly and takes no covariates (SHARPLIGHT_FORECAST_JOINT{(covariates.Length > 0 ? ", covariates" : "")}).");
                }

                var forecasts = joint
                    ? forecaster.ForecastAsync(new TimeSeriesForecastRequest { Targets = histories, Covariates = covariates }, forecast, token)
                        .GetAwaiter().GetResult().Targets
                    : forecaster.ForecastSeriesBatchAsync(histories, forecast, token).GetAwaiter().GetResult();
                return (nint)NativeTextTaskResults.Forecasts(forecasts, Stopwatch.GetElapsedTime(started));
            }));
        });
    }

    /// <summary>Reads <c>sharplight_forecast_options</c>; every value is checked here.</summary>
    private static (TimeSeriesForecastOptions Options, TimeSeriesCovariate[] Covariates) ForecastOptions(NativeForecastOptions read)
    {
        if (read.Reserved != 0)
        {
            throw NativeApiException.InvalidArgument("options.reserved is not 0.");
        }

        if ((read.Flags & ~(ForecastSeed | ForecastAutoPatch | ForecastJoint)) != 0)
        {
            throw NativeApiException.InvalidArgument($"options.flags 0x{read.Flags:x} has unknown flags.");
        }

        if (read.Horizon < 0 || read.Samples < 0 || read.TopK < 0 || read.PatchSize < 0)
        {
            throw NativeApiException.InvalidArgument(
                $"options.horizon {read.Horizon}, samples {read.Samples}, top_k {read.TopK} and patch_size {read.PatchSize} must not be negative.");
        }

        if (!(read.Temperature >= 0f) || float.IsInfinity(read.Temperature))
        {
            throw NativeApiException.InvalidArgument($"options.temperature {read.Temperature} is not a positive number (0 = the model's default).");
        }

        if ((read.Flags & ForecastAutoPatch) != 0 && read.PatchSize != 0)
        {
            throw NativeApiException.InvalidArgument("options.flags has SHARPLIGHT_FORECAST_AUTO_PATCH and options.patch_size is set; give one of them.");
        }

        float[]? levels = null;
        if (read.QuantileLevels != null || read.QuantileLevelCount > 0)
        {
            levels = ReadValues(read.QuantileLevels, read.QuantileLevelCount, "options.quantile_levels").ToArray();
            if (levels.Length == 0 || levels.Any(level => !(level is > 0f and < 1f)))
            {
                throw NativeApiException.InvalidArgument("options.quantile_levels must hold levels above 0 and below 1.");
            }
        }

        if (read.Covariates == null && read.CovariateCount > 0)
        {
            throw NativeApiException.InvalidArgument("options.covariates is NULL but covariate_count is not 0.");
        }

        if (read.CovariateCount > MaxTexts)
        {
            throw NativeApiException.InvalidArgument($"options.covariate_count {read.CovariateCount} is more than {MaxTexts}.");
        }

        var covariates = new TimeSeriesCovariate[(int)read.CovariateCount];
        for (int i = 0; i < covariates.Length; i++)
        {
            var covariate = read.Covariates[i];
            var history = ReadValues(covariate.History, covariate.HistoryLength, $"options.covariates[{i}].history");
            var future = ReadValues(covariate.Future, covariate.FutureLength, $"options.covariates[{i}].future");
            covariates[i] = new TimeSeriesCovariate
            {
                Name = Utf8.Read(covariate.Name, $"options.covariates[{i}].name") ?? $"covariate_{i}",
                History = history,
                Future = future,
            };
        }

        var options = new TimeSeriesForecastOptions
        {
            Horizon = read.Horizon > 0 ? read.Horizon : null,
            QuantileLevels = levels,
            SampleCount = read.Samples > 0 ? read.Samples : null,
            Temperature = read.Temperature > 0 ? read.Temperature : null,
            TopK = read.TopK > 0 ? read.TopK : null,
            PatchSize = (read.Flags & ForecastAutoPatch) != 0 ? TimeSeriesForecastOptions.AutoPatchSize : read.PatchSize > 0 ? read.PatchSize : null,
            Seed = (read.Flags & ForecastSeed) != 0 ? unchecked((long)read.Seed) : null,
        };
        return (options, covariates);
    }

    /// <summary>Copies <paramref name="length"/> floats (NULL only for none).</summary>
    private static float[] ReadValues(float* values, nuint length, string name)
    {
        if (length == 0)
        {
            return [];
        }

        if (length > MaxSeriesLength)
        {
            throw NativeApiException.InvalidArgument($"{name} has {length} values, more than {MaxSeriesLength}.");
        }

        if (values == null)
        {
            throw NativeApiException.InvalidArgument($"{name} is NULL but its length is {length}.");
        }

        return new ReadOnlySpan<float>(values, (int)length).ToArray();
    }

    /// <summary>The <c>SHARPLIGHT_EMBED_*</c> flags of the multi-vector and sparse embedding options.</summary>
    private static (EmbeddingInputType? InputType, bool Truncate) EmbedFlags(uint flags)
    {
        if ((flags & ~(EmbedQuery | EmbedDocument | EmbedNoTruncate)) != 0)
        {
            throw NativeApiException.InvalidArgument($"options.flags 0x{flags:x} has unknown flags.");
        }

        if ((flags & (EmbedQuery | EmbedDocument)) == (EmbedQuery | EmbedDocument))
        {
            throw NativeApiException.InvalidArgument("options.flags has both SHARPLIGHT_EMBED_QUERY and SHARPLIGHT_EMBED_DOCUMENT.");
        }

        var inputType = (flags & EmbedQuery) != 0 ? EmbeddingInputType.Query : (flags & EmbedDocument) != 0 ? EmbeddingInputType.Document : (EmbeddingInputType?)null;
        return (inputType, (flags & EmbedNoTruncate) == 0);
    }

    /// <summary>Checks and copies a list of labels of the caller (at least one, none of them NULL).</summary>
    private static string[] ReadLabels(byte** labels, nuint count, string name, string countName)
    {
        if (count == 0)
        {
            throw NativeApiException.InvalidArgument($"{countName} is 0: there are no {name}.");
        }

        if (count > MaxTexts)
        {
            throw NativeApiException.InvalidArgument($"{countName} {count} is more than {MaxTexts} {name} in one call.");
        }

        if (labels == null)
        {
            throw NativeApiException.InvalidArgument($"{name} is NULL.");
        }

        var result = new string[(int)count];
        for (int i = 0; i < result.Length; i++)
        {
            result[i] = Utf8.Read(labels[i], $"{name}[{i}]") ?? throw NativeApiException.InvalidArgument($"{name}[{i}] is NULL.");
        }

        return result;
    }
}
