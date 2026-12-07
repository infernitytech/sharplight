//! Helpers of the integration tests: the shared engine, model paths that skip when missing, the device.
#![allow(dead_code)]
use std::path::PathBuf;
use std::sync::OnceLock;

use sharplight::{Engine, EngineOptions};

/// Unwraps an `Option`, returning from the test (skipping it) for `None`.
#[macro_export]
macro_rules! need {
    ($e:expr) => {
        match $e {
            Some(v) => v,
            None => return,
        }
    };
}

pub fn home() -> PathBuf {
    PathBuf::from(std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).unwrap_or_default())
}

pub fn model_path(variable: &str, default: Option<PathBuf>) -> Option<PathBuf> {
    let path = std::env::var_os(variable).map(PathBuf::from).or(default)?;
    if path.exists() {
        Some(path)
    } else {
        eprintln!("skipped: {variable}: {} is missing", path.display());
        None
    }
}

pub fn device() -> String {
    std::env::var("SHARPLIGHT_TEST_DEVICE").unwrap_or_else(|_| "cpu".into())
}

pub fn storage() -> PathBuf {
    std::env::var_os("SHARPLIGHT_TEST_STORAGE")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join(format!("sharplight-rust-tests-{}", std::process::id())))
}

/// The shared engine, `None` without a library.
pub fn engine() -> Option<Engine> {
    static ENGINE: OnceLock<Option<Engine>> = OnceLock::new();
    ENGINE
        .get_or_init(|| match sharplight::version() {
            Ok(_) => Some(Engine::with_options(EngineOptions::new().storage_root(storage())).expect("engine")),
            Err(e) => {
                eprintln!("skipped: no Sharplight library (set SHARPLIGHT_LIBRARY): {e}");
                None
            }
        })
        .clone()
}

/// A task model of the Python tests (bindings/python/tests/task_models.py): `SHARPLIGHT_TEST_<name>`, else `SHARPLIGHT_SMOKE_<name>`,
/// else `default`; `None` (the test skips) when the file is missing.
pub fn task_model(name: &str, default: Option<PathBuf>) -> Option<PathBuf> {
    for variable in [format!("SHARPLIGHT_TEST_{name}"), format!("SHARPLIGHT_SMOKE_{name}")] {
        if let Some(value) = std::env::var_os(&variable).filter(|v| !v.is_empty()) {
            return model_path(&variable, Some(PathBuf::from(value)));
        }
    }
    match default {
        Some(path) if path.exists() => Some(path),
        Some(path) => {
            eprintln!("skipped: SHARPLIGHT_TEST_{name} is not set and {} is missing", path.display());
            None
        }
        None => {
            eprintln!("skipped: SHARPLIGHT_TEST_{name} is not set");
            None
        }
    }
}

/// The tiny task models of the artifact models/python-task-models-issue-2046.tar.gz (extract into ~/models).
pub fn python_tests(file: &str) -> Option<PathBuf> {
    Some(home().join("models/python-tests").join(file))
}
