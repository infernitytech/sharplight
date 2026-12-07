//! Cancellations (`sharplight_cancellation`).
use std::ptr;
use std::sync::Arc;

use sharplight_sys as sys;

use crate::error::{check, lib, Result};

struct Inner {
    lib: &'static sys::SharplightLibrary,
    ptr: *mut sys::sharplight_cancellation,
}

// SAFETY: a cancellation may be used from any thread, also from callbacks.
unsafe impl Send for Inner {}
unsafe impl Sync for Inner {}

impl Drop for Inner {
    fn drop(&mut self) {
        let _ = check(self.lib, |e| unsafe { self.lib.sharplight_cancellation_destroy(self.ptr, e) });
    }
}

/// Cancels the loads, compilations and requests it is passed to: they end soon with [`crate::Status::Cancelled`], later ones at
/// once. Cheap to clone (shared); any thread, also from inside callbacks.
#[derive(Clone)]
pub struct Cancellation {
    inner: Arc<Inner>,
    pub(crate) ptr: *mut sys::sharplight_cancellation,
}

// SAFETY: see Inner.
unsafe impl Send for Cancellation {}
unsafe impl Sync for Cancellation {}

impl std::fmt::Debug for Cancellation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Cancellation").field("ptr", &self.ptr).finish()
    }
}

impl Cancellation {
    /// A new cancellation, for any number of calls.
    pub fn new() -> Result<Cancellation> {
        let lib = lib()?;
        let mut p = ptr::null_mut();
        check(lib, |e| unsafe { lib.sharplight_cancellation_create(&mut p, e) })?;
        Ok(Cancellation { inner: Arc::new(Inner { lib, ptr: p }), ptr: p })
    }

    /// Cancels.
    pub fn cancel(&self) {
        let lib = self.inner.lib;
        let _ = check(lib, |e| unsafe { lib.sharplight_cancellation_cancel(self.inner.ptr, e) });
    }
}
