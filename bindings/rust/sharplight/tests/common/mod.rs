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
