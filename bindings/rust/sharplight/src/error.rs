//! Errors of the C API (`sharplight_status` and its message).
use std::ffi::c_char;
use std::fmt;
use std::ptr;

use sharplight_sys as sys;

use crate::util;

/// The kind of a failure: the C API's `sharplight_status` (docs/c-api.md, "Errors"), plus [`Status::Library`] for a library that could
/// not be loaded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Status {
    /// A NULL, unknown or malformed argument, an unknown device or provider (also a string with a NUL character).
    InvalidArgument,
    /// The library implements another ABI.
    AbiMismatch,
    /// Not allowed now: the model is not loaded, another transcription runs, the engine is being destroyed, ...
    InvalidState,
    /// A file or folder is missing, unreadable or not writable.
    File,
    /// The model's format, architecture or weights are not supported, or the model cannot do this task.
    ModelUnsupported,
    /// The model does not fit, or the device or host is out of memory.
    OutOfMemory,
    /// The driver lost the device: see [`crate::Engine::restart_required`].
    DeviceLost,
    /// Cancelled through a [`crate::Cancellation`].
    Cancelled,
    /// Anything else; the message names the cause.
    Internal,
    /// The library was not found or does not match this crate (`sharplight_sys::LoadError`).
    Library,
    /// A status this crate does not know (a newer library).
    Other(i32),
}

impl Status {
    pub(crate) fn from_raw(status: sys::sharplight_status) -> Status {
        match status as u32 {
            sys::SHARPLIGHT_ERROR_INVALID_ARGUMENT => Status::InvalidArgument,
            sys::SHARPLIGHT_ERROR_ABI_MISMATCH => Status::AbiMismatch,
            sys::SHARPLIGHT_ERROR_INVALID_STATE => Status::InvalidState,
            sys::SHARPLIGHT_ERROR_FILE => Status::File,
            sys::SHARPLIGHT_ERROR_MODEL_UNSUPPORTED => Status::ModelUnsupported,
            sys::SHARPLIGHT_ERROR_OUT_OF_MEMORY => Status::OutOfMemory,
            sys::SHARPLIGHT_ERROR_DEVICE_LOST => Status::DeviceLost,
            sys::SHARPLIGHT_ERROR_CANCELLED => Status::Cancelled,
            sys::SHARPLIGHT_ERROR_INTERNAL => Status::Internal,
            _ => Status::Other(status),
        }
    }
}

/// A failed call: its [`Status`] and the library's message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error {
    status: Status,
    message: String,
}

impl Error {
    pub(crate) fn new(status: Status, message: impl Into<String>) -> Error {
        Error { status, message: message.into() }
    }

    /// The kind of failure.
    pub fn status(&self) -> Status {
        self.status
    }

    /// The library's message.
    pub fn message(&self) -> &str {
        &self.message
    }

    /// Whether the call was cancelled.
    pub fn is_cancelled(&self) -> bool {
        self.status == Status::Cancelled
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}: {}", self.status, self.message)
    }
}

impl std::error::Error for Error {}

impl From<sys::LoadError> for Error {
    fn from(error: sys::LoadError) -> Error {
        let status = match error {
            sys::LoadError::AbiMismatch { .. } => Status::AbiMismatch,
            _ => Status::Library,
        };
        Error::new(status, error.to_string())
    }
}

/// The result of this crate's calls.
pub type Result<T> = std::result::Result<T, Error>;

/// The loaded library (loading it on first use).
pub(crate) fn lib() -> Result<&'static sys::SharplightLibrary> {
    Ok(sys::library()?)
}

/// Runs one C call that takes `char **error` last, turning a failure into an [`Error`] (and releasing the message).
pub(crate) fn check(lib: &sys::SharplightLibrary, f: impl FnOnce(*mut *mut c_char) -> sys::sharplight_status) -> Result<()> {
    let mut message: *mut c_char = ptr::null_mut();
    let status = f(&mut message);
    // SAFETY: the library set `message` to NULL or to a string it allocated.
    let text = unsafe { util::string(message) };
    if !message.is_null() {
        // SAFETY: released once, with the library's allocator.
        unsafe { lib.sharplight_free(message.cast()) };
    }
    if status == sys::SHARPLIGHT_OK as sys::sharplight_status {
        return Ok(());
    }
    let message = if text.is_empty() {
        // SAFETY: returns a static string.
        unsafe { util::string(lib.sharplight_status_name(status)) }
    } else {
        text
    };
    Err(Error::new(Status::from_raw(status), message))
}
