//! Multi-vector / sparse embeddings, zero-shot and token classification, entities, span scoring, typed decisions and time series
//! against the real library (skipped without it). Models, each test skipping without its file (the Python tests' variables and
//! defaults, bindings/python/tests/conftest.py):
//!
//!   SHARPLIGHT_TEST_COLBERT_MODEL    multi-vector embedding .slm (default ~/models/slm/answerai-colbert-small-v1.slm)
//!   SHARPLIGHT_TEST_SPLADE_MODEL     sparse embedding .slm (default ~/models/slm/granite-embedding-30m-sparse.slm)
//!   SHARPLIGHT_TEST_ZERO_SHOT_MODEL  NLI .slm (default ~/models/slm/nli-deberta-v3-xsmall.slm)
//!   SHARPLIGHT_TEST_NER_MODEL        token classification .slm with real labels (default ~/models/slm/bert-base-NER.slm)
//!   SHARPLIGHT_TEST_GLINER_MODEL     entity extraction .slm (default ~/models/slm/tiny-random-gliner.slm)
//!   SHARPLIGHT_TEST_DECISION_MODEL   span scoring / decisions (default ~/models/gguf/tiny-random-vllm-decision2-f32.gguf)
//!   SHARPLIGHT_TEST_FORECAST_MODEL   time series .slm (default ~/models/slm/chronos-bolt-tiny.slm)
//!   SHARPLIGHT_TEST_DEVICE           the device of every model (default cpu)
use std::sync::OnceLock;

use sharplight::{
    Aggregation, DecisionOptions, EntityOptions, ForecastOptions, Model, ModelOptions, MultiVectorOptions, Output, Question, QuestionKind,
    Segment, SpanScoringOptions, SparseEmbeddingOptions, Status, TokenClassificationOptions, ZeroShotOptions,
};

mod common;
use common::{device, engine, home, model_path};

fn load(variable: &str, default: &str, task: &str) -> Option<Model> {
    let engine = engine()?;
    let path = model_path(variable, Some(home().join("models").join(default)))?;
    Some(engine.load_model(&ModelOptions::new(path).task(task).device(device())).unwrap_or_else(|e| panic!("load {variable}: {e}")))
}

#[test]
fn embed_multi_vector() {
    let model = need!(load("SHARPLIGHT_TEST_COLBERT_MODEL", "slm/answerai-colbert-small-v1.slm", "multi-vector-embedding"));
    let query = model.embed_multi_vector(&["where do cats sit?"], &MultiVectorOptions { query: true, ..Default::default() }).unwrap();
    let documents = model
        .embed_multi_vector(
            &["The cat sat on the mat.", "Stock markets fell sharply today."],
            &MultiVectorOptions { document: true, ..Default::default() },
        )
        .unwrap();
    assert_eq!((query.len(), documents.len()), (1, 2));
    assert!(documents.dimensions == query.dimensions && query.dimensions > 0);
    assert!(documents.offsets[0] == 0 && documents.rows(0) > 0 && documents.rows(1) > 0);
    assert_eq!(documents.values.len(), documents.offsets[2] * documents.dimensions);
    assert_eq!(documents.token_ids.len(), documents.offsets[2]);
    assert_eq!(documents.vectors(1).count(), documents.rows(1));
    assert!(documents.vectors(1).all(|v| v.len() == documents.dimensions));
    assert!(query.max_sim(0, &documents, 0) > query.max_sim(0, &documents, 1));
    assert_eq!(query.max_sim(0, &documents, 0), sharplight::max_sim(query.get(0).unwrap(), documents.get(0).unwrap(), query.dimensions));
    assert!(documents.get(2).is_none());

    // Into the caller's buffer (#2105).
    let mut values = Vec::new();
    let placed = model
        .embed_multi_vector_into(
            &["The cat sat on the mat.", "Stock markets fell sharply today."],
            &MultiVectorOptions { document: true, ..Default::default() },
            &mut Output::vec(&mut values),
        )
        .unwrap();
    assert!(placed.values.is_empty() && placed.offsets == documents.offsets);
    assert_eq!(values, documents.values);
}

#[test]
fn embed_sparse() {
    let model = need!(load("SHARPLIGHT_TEST_SPLADE_MODEL", "slm/granite-embedding-30m-sparse.slm", "sparse-embedding"));
    let result = model.embed_sparse(&["cats sit on mats", "a cat on a mat", "stock markets fell"], &Default::default()).unwrap();
    assert!(result.vectors.len() == 3 && result.vocabulary_size > 1000);
    for v in &result.vectors {
        assert!(!v.is_empty() && v.token_count > 0);
        assert!(v.indices.windows(2).all(|w| w[0] < w[1]));
        assert!(v.indices.iter().all(|&i| i >= 0 && (i as u32) < result.vocabulary_size) && v.weights.iter().all(|&w| w != 0.0));
    }
    assert!(result.vectors[0].dot(&result.vectors[1]) > result.vectors[0].dot(&result.vectors[2]));
    let few = model.embed_sparse(&["cats sit on mats"], &SparseEmbeddingOptions { max_entries: 8, ..Default::default() }).unwrap();
    assert!(few.vectors[0].len() <= 8);
}

#[test]
fn classify_zero_shot() {
    let model = need!(load("SHARPLIGHT_TEST_ZERO_SHOT_MODEL", "slm/nli-deberta-v3-xsmall.slm", "zero-shot-classification"));
    let labels = ["technology", "sports", "politics"];
    let result = model
        .classify_zero_shot(&["The new phone has a great camera.", "The striker scored twice in the final."], &labels, &Default::default())
        .unwrap();
    assert_eq!(result.iter().map(|t| t.label().unwrap()).collect::<Vec<_>>(), ["technology", "sports"]);
    let mut indices: Vec<i32> = result[0].labels.iter().map(|l| l.index).collect();
    indices.sort();
    assert_eq!(indices, [0, 1, 2]);
    assert!((result[0].labels.iter().map(|l| l.score).sum::<f32>() - 1.0).abs() < 1e-3);
    let options = ZeroShotOptions { multi_label: true, hypothesis_template: Some("It is about {}.".into()), ..Default::default() };
    let multi = model.classify_zero_shot(&["The new phone has a great camera."], &labels, &options).unwrap();
    assert_eq!((multi[0].labels.len(), multi[0].label()), (3, Some("technology")));
}

#[test]
fn classify_tokens() {
    let model = need!(load("SHARPLIGHT_TEST_NER_MODEL", "slm/bert-base-NER.slm", "token-classification"));
    // A non-ASCII character first: the offsets are UTF-8 bytes, so slicing the text with them is the entity.
    let text = "Café owner Angela Merkel visited Paris.";
    let entities = &model.classify_tokens(&[text], &Default::default()).unwrap()[0];
    let found: Vec<(&str, &str)> = entities.entities.iter().map(|e| (e.label.as_str(), e.text.as_str())).collect();
    assert_eq!(found, [("PER", "Angela Merkel"), ("LOC", "Paris")]);
    for e in &entities.entities {
        assert_eq!(&text[e.range()], e.text);
        assert!(e.score > 0.0 && e.score <= 1.0);
        let chars: String = text.chars().skip(e.char_range(text).start).take(e.char_range(text).len()).collect();
        assert_eq!(chars, e.text);
    }
    assert_eq!(entities.entities[0].char_range(text).start, entities.entities[0].start - 1, "é is two bytes");
    let options = TokenClassificationOptions { aggregation: Aggregation::None, ignore_labels: Some(vec![]), ..Default::default() };
    let tokens = &model.classify_tokens(&[text], &options).unwrap()[0];
    assert!(tokens.entities.len() >= text.split_whitespace().count());
    assert!(tokens.entities.iter().all(|e| e.token_index.is_some()));
    assert!(tokens.entities.iter().any(|e| e.label == "O") && tokens.entities.iter().any(|e| e.label.starts_with("B-")));
}

#[test]
fn extract_entities() {
    // Default: the random-weight tiny GLiNER, so only the shape of the answer is checked.
    let model = need!(load("SHARPLIGHT_TEST_GLINER_MODEL", "slm/tiny-random-gliner.slm", "entity-extraction"));
    let text = "Café Müller works at Apple in Cupertino.";
    let options = EntityOptions { threshold: 0.01, ..Default::default() };
    let entities = model.extract_entities(&[text, "Nothing here."], &["person", "company"], &options).unwrap();
    assert!(entities.len() == 2 && entities[0].token_count > 0);
    for e in &entities[0].entities {
        assert!(e.label == "person" || e.label == "company");
        assert_eq!(&text[e.range()], e.text);
        assert!(e.token_index.is_none() && e.score > 0.01);
    }
    let none = model.extract_entities(&[text], &["person"], &EntityOptions { threshold: 0.999, ..Default::default() }).unwrap();
    assert!(none[0].entities.len() <= entities[0].entities.len());
}

fn decision_model() -> Option<Model> {
    static MODEL: OnceLock<Option<Model>> = OnceLock::new();
    MODEL.get_or_init(|| load("SHARPLIGHT_TEST_DECISION_MODEL", "gguf/tiny-random-vllm-decision2-f32.gguf", "span-scoring")).clone()
}

#[test]
fn score_spans() {
    let model = need!(decision_model());
    let segments = [
        Segment::text("Context:\nThe app crashes on start.\n\nQuestion:\nWhich team?\nOptions:"),
        Segment::text("\n<option>\n"),
        Segment::option("mobile\n</option>"),
        "\n<option>\n".into(),
        Segment::option("billing\n</option>"),
        Segment::question("\n\nDecision:", QuestionKind::Choice),
    ];
    let result = model.score_spans(&segments, &SpanScoringOptions::default()).unwrap();
    assert!(result.scores.len() == 2 && result.probabilities.len() == 2);
    assert_eq!(result.option_questions, [0, 0]);
    assert!((result.probabilities.iter().sum::<f32>() - 1.0).abs() < 1e-4);
    assert!(result.best_options.len() == 1 && result.token_count > 10);
    let best = if result.scores[0] >= result.scores[1] { 0 } else { 1 };
    assert_eq!(result.best_options[0], best);
    let error = model.score_spans(&[Segment::question("Question?", QuestionKind::Choice)], &Default::default()).unwrap_err();
    assert_eq!(error.status(), Status::InvalidArgument, "a question without options");
}

#[test]
fn decide() {
    let model = need!(decision_model());
    let questions = [
        Question::choice("team", "Which team owns it?", [("mobile", "The apps"), ("billing", "Invoices")]),
        Question::score("urgency", "How urgent is it?", ["not urgent", "soon", "now"]),
        Question::binary("bug", "Is it a bug report?"),
    ];
    let decisions = model.decide("Ticket: the app crashes on start.", &questions, &DecisionOptions::default()).unwrap();
    assert_eq!(decisions.answers.iter().map(|a| a.id.as_str()).collect::<Vec<_>>(), ["team", "urgency", "bug"]);
    assert!(decisions.input_tokens > 0);
    let team = decisions.get("team").unwrap();
    assert_eq!(team.kind, QuestionKind::Choice);
    assert!(matches!(team.choice.as_deref(), Some("mobile" | "billing")) && team.score.is_none());
    let mut keys: Vec<&str> = team.probabilities.iter().map(|(k, _)| k.as_str()).collect();
    keys.sort();
    assert_eq!(keys, ["billing", "mobile"]);
    assert!((team.probabilities.iter().map(|(_, p)| p).sum::<f64>() - 1.0).abs() < 1e-6);
    let urgency = decisions.get("urgency").unwrap();
    assert!(urgency.choice.is_none() && (0.0..=2.0).contains(&urgency.score.unwrap()));
    assert_eq!(urgency.probabilities.iter().map(|(k, _)| k.as_str()).collect::<Vec<_>>(), ["0", "1", "2"]);
    let bug = decisions.get("bug").unwrap();
    assert!((bug.probability_true.unwrap() - bug.probability("true").unwrap()).abs() < 1e-9);
    let json = DecisionOptions { json: true, ..Default::default() };
    let as_json = model.decide(r#"{"ticket": "the app crashes"}"#, &[Question::binary("bug", r#""Is it a bug?""#)], &json).unwrap();
    assert!(as_json.get("bug").unwrap().probability_true.is_some());
    let duplicate = Question::choice("team", "Which?", [("a", "x"), ("a", "y")]);
    let error = model.decide("x", &[duplicate], &Default::default()).unwrap_err();
    assert_eq!(error.status(), Status::InvalidArgument);
    assert!(error.message().contains("team"), "{error}");
}

#[test]
fn forecast() {
    let model = need!(load("SHARPLIGHT_TEST_FORECAST_MODEL", "slm/chronos-bolt-tiny.slm", "time-series"));
    let history: Vec<f32> = (0..96).map(|i| (i as f32 / 4.0).sin()).collect();
    let options = ForecastOptions { horizon: 12, quantile_levels: vec![0.1, 0.5, 0.9], ..Default::default() };
    let result = model.forecast(&[&history], &options).unwrap();
    assert_eq!(result.forecasts.len(), 1);
    let f = &result.forecasts[0];
    assert!(f.horizon == 12 && f.mean.len() == 12 && f.quantiles.len() == 3);
    assert_eq!(f.quantile_levels.iter().map(|l| (l * 1000.0).round() as i32).collect::<Vec<_>>(), [100, 500, 900]);
    let (low, high) = (f.quantile(0.1).unwrap(), f.quantile(0.9).unwrap());
    assert!(low.iter().zip(high).all(|(a, b)| a <= b));
    for (i, p) in f.mean.iter().take(3).enumerate() {
        let truth = ((96 + i) as f32 / 4.0).sin();
        assert!((p - truth).abs() < 0.3, "step {i}: {p} vs {truth}"); // a sine is easy
    }
    let several =
        model.forecast(&[history.clone(), history[..50].to_vec()], &ForecastOptions { horizon: 6, ..Default::default() }).unwrap();
    assert!(several.forecasts.len() == 2 && several.forecasts.iter().all(|f| f.horizon == 6));
    let bad = ForecastOptions { quantile_levels: vec![1.5], ..Default::default() };
    assert_eq!(model.forecast(&[&history], &bad).unwrap_err().status(), Status::InvalidArgument);
}
