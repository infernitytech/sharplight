//! Marshalling helpers: C strings in both directions, owned results, strided arrays, callbacks that never unwind into the library.
use std::any::Any;
use std::cell::RefCell;
use std::ffi::{c_char, CStr, CString};
use std::panic::{self, AssertUnwindSafe};
use std::ptr;

use sharplight_sys as sys;

use crate::error::{Error, Result, Status};

/// A copy of a C string ("" for NULL), invalid UTF-8 replaced.
///
/// # Safety
/// `p` is NULL or a NUL-terminated string.
pub(crate) unsafe fn string(p: *const c_char) -> String {
    if p.is_null() {
        String::new()
    } else {
        CStr::from_ptr(p).to_string_lossy().into_owned()
    }
}

/// A copy of a C string, `None` for NULL.
///
/// # Safety
/// `p` is NULL or a NUL-terminated string.
pub(crate) unsafe fn opt_string(p: *const c_char) -> Option<String> {
    if p.is_null() {
        None
    } else {
        Some(CStr::from_ptr(p).to_string_lossy().into_owned())
    }
}

/// `count` strings of a C array (NULL with count 0 = none).
///
/// # Safety
/// `p` points to `count` strings, or `count` is 0.
pub(crate) unsafe fn strings(p: *const *const c_char, count: usize) -> Vec<String> {
    if p.is_null() || count == 0 {
        return Vec::new();
    }
    std::slice::from_raw_parts(p, count).iter().map(|s| string(*s)).collect()
}

/// A copy of a C array (NULL or count 0 = empty).
///
/// # Safety
/// `p` points to `count` values, or `count` is 0.
pub(crate) unsafe fn slice<T: Copy>(p: *const T, count: usize) -> Vec<T> {
    if p.is_null() || count == 0 {
        Vec::new()
    } else {
        std::slice::from_raw_parts(p, count).to_vec()
    }
}

/// Reads a field of a struct the library wrote, or `default` when the library's struct ends before it (an older library: read only
/// fields below `struct_size`).
macro_rules! field {
    ($p:expr, $T:ty, $f:ident) => {
        field!($p, $T, $f, Default::default())
    };
    ($p:expr, $T:ty, $f:ident, $default:expr) => {{
        let p: *const $T = $p;
        // SAFETY: `p` is a valid result struct; struct_size is its first field and always present.
        #[allow(unused_unsafe)]
        let size = unsafe { (*p).struct_size } as usize;
        #[allow(unused_unsafe)]
        let end = ::std::mem::offset_of!($T, $f) + $crate::util::field_size(unsafe { ::std::ptr::addr_of!((*p).$f) });
        if size >= end {
            // SAFETY: the field lies below struct_size.
            #[allow(unused_unsafe)]
            let value = unsafe { ::std::ptr::addr_of!((*p).$f).read() };
            value
        } else {
            $default
        }
    }};
}
pub(crate) use field;

pub(crate) fn field_size<T>(_: *const T) -> usize {
    std::mem::size_of::<T>()
}

/// An owned result of the library, released with `sharplight_free` when dropped.
pub(crate) struct Owned<T> {
    lib: &'static sys::SharplightLibrary,
    pub(crate) ptr: *mut T,
}

impl<T> Owned<T> {
    pub(crate) fn new(lib: &'static sys::SharplightLibrary, ptr: *mut T) -> Result<Owned<T>> {
        if ptr.is_null() {
            return Err(Error::new(Status::Internal, "the library returned no result"));
        }
        Ok(Owned { lib, ptr })
    }
}

impl<T> Drop for Owned<T> {
    fn drop(&mut self) {
        // SAFETY: one allocation of the library, released once.
        unsafe { self.lib.sharplight_free(self.ptr.cast()) };
    }
}

/// C strings and arrays of one call; their addresses stay put while the arena grows (each is its own heap block).
#[derive(Default)]
pub(crate) struct Arena {
    strings: Vec<CString>,
    pointers: Vec<Vec<*const c_char>>,
}

impl Arena {
    /// A C copy of `s` (an error when it holds a NUL character).
    pub(crate) fn str(&mut self, s: &str) -> Result<*const c_char> {
        let c = CString::new(s).map_err(|_| Error::new(Status::InvalidArgument, format!("a string holds a NUL character: {s:?}")))?;
        let p = c.as_ptr();
        self.strings.push(c);
        Ok(p)
    }

    /// `s` as a C string, NULL for `None`.
    pub(crate) fn opt(&mut self, s: Option<&str>) -> Result<*const c_char> {
        match s {
            Some(s) => self.str(s),
            None => Ok(ptr::null()),
        }
    }

    /// An array of C strings (NULL when empty).
    pub(crate) fn strs<S: AsRef<str>>(&mut self, items: &[S]) -> Result<*const *const c_char> {
        if items.is_empty() {
            return Ok(ptr::null());
        }
        let mut list = Vec::with_capacity(items.len());
        for s in items {
            list.push(self.str(s.as_ref())?);
        }
        let p = list.as_ptr();
        self.pointers.push(list);
        Ok(p)
    }
}

/// Holds a panic of a callback until the C call returned; then [`Panics::resume`] continues it on the caller's thread.
#[derive(Default)]
pub(crate) struct Panics(RefCell<Option<Box<dyn Any + Send>>>);

impl Panics {
    /// Runs `f`, keeping its panic instead of unwinding (callbacks must not unwind into the library). After a panic, later calls do
    /// nothing.
    pub(crate) fn guard(&self, f: impl FnOnce()) {
        if self.0.borrow().is_some() {
            return;
        }
        if let Err(payload) = panic::catch_unwind(AssertUnwindSafe(f)) {
            *self.0.borrow_mut() = Some(payload);
        }
    }

    pub(crate) fn resume(self) {
        if let Some(payload) = self.0.into_inner() {
            panic::resume_unwind(payload);
        }
    }
}

/// As [`Panics`], for callbacks on other threads (one call at a time).
#[derive(Default)]
pub(crate) struct SyncPanics(std::sync::Mutex<Option<Box<dyn Any + Send>>>);

impl SyncPanics {
    /// Whether a callback panicked.
    pub(crate) fn held(&self) -> bool {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).is_some()
    }

    pub(crate) fn guard(&self, f: impl FnOnce()) {
        let mut slot = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_some() {
            return;
        }
        if let Err(payload) = panic::catch_unwind(AssertUnwindSafe(f)) {
            *slot = Some(payload);
        }
    }

    pub(crate) fn resume(self) {
        if let Some(payload) = self.0.into_inner().unwrap_or_else(|e| e.into_inner()) {
            panic::resume_unwind(payload);
        }
    }
}
