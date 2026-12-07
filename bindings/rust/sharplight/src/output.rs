//! Output buffers (`sharplight_output_allocator`, docs/c-api.md "Output buffers"): the large arrays of a result (samples, pixels,
//! embedding values, depth / class maps, mesh arrays) go into memory the caller hands out instead of the result's own allocation.
//!
//! Two forms: [`Output`] places the float array of [`crate::Model::embed_into`], [`crate::Model::embed_multi_vector_into`] and
//! [`crate::Model::synthesize_speech_into`] in the caller's `Vec<f32>`, slice or buffers of a closure; `Buffers` (internal, one per
//! call) places every large array of the vision, generation and audio task results in a Rust `Vec` of its own, which the owned result
//! then keeps — no copy of the pixels, frames or samples and no `sharplight_free` for them.
use std::ffi::c_void;
use std::panic::{self, AssertUnwindSafe};
use std::ptr;
use std::sync::Mutex;

use sharplight_sys as sys;

use crate::error::{Error, Result, Status};
use crate::util;

/// A buffer `Buffers` handed out; its element type follows the requested alignment, so it can become a `Vec<T>` of that alignment.
pub(crate) enum Buf {
    U8(Vec<u8>),
    U32(Vec<u32>),
    U64(Vec<u64>),
}

impl Buf {
    fn addr(&self) -> usize {
        match self {
            Buf::U8(v) => v.as_ptr() as usize,
            Buf::U32(v) => v.as_ptr() as usize,
            Buf::U64(v) => v.as_ptr() as usize,
        }
    }

    fn bytes(&self) -> usize {
        match self {
            Buf::U8(v) => v.len(),
            Buf::U32(v) => v.len() * 4,
            Buf::U64(v) => v.len() * 8,
        }
    }
}

/// The internal allocator of one call: every array goes into a zeroed `Vec` (calloc'ed, so big ones cost no extra pass) that the result
/// takes over with [`Buffers::take`]. Arrays the library did not place through it are copied out of the result, so a library that
/// reserves fewer arrays stays correct.
#[derive(Default)]
pub(crate) struct Buffers(Mutex<Vec<Buf>>);

/// Element types `Buffers::take` hands back without a copy.
pub(crate) trait Element: Copy {
    /// The element of a placed buffer as this type (same size and alignment), or `None`.
    fn from_buf(buf: Buf, count: usize) -> std::result::Result<Vec<Self>, Buf>;
}

/// Converts a `Vec<A>` into a `Vec<B>` of the same size and alignment, truncated to `count`.
///
/// # Safety
/// `A` and `B` have the same size and alignment and every bit pattern is a valid `B`.
unsafe fn cast_vec<A, B>(mut v: Vec<A>, count: usize) -> Vec<B> {
    v.truncate(count);
    let mut v = std::mem::ManuallyDrop::new(v);
    Vec::from_raw_parts(v.as_mut_ptr() as *mut B, v.len(), v.capacity())
}

impl Element for u8 {
    fn from_buf(buf: Buf, count: usize) -> std::result::Result<Vec<u8>, Buf> {
        match buf {
            Buf::U8(mut v) => {
                v.truncate(count);
                Ok(v)
            }
            other => Err(other),
        }
    }
}

impl Element for f32 {
    fn from_buf(buf: Buf, count: usize) -> std::result::Result<Vec<f32>, Buf> {
        match buf {
            // SAFETY: u32 and f32 share size and alignment; any bits are a float.
            Buf::U32(v) => Ok(unsafe { cast_vec(v, count) }),
            other => Err(other),
        }
    }
}

impl Element for i32 {
    fn from_buf(buf: Buf, count: usize) -> std::result::Result<Vec<i32>, Buf> {
        match buf {
            // SAFETY: u32 and i32 share size and alignment.
            Buf::U32(v) => Ok(unsafe { cast_vec(v, count) }),
            other => Err(other),
        }
    }
}

impl Buffers {
    /// The C allocator; `self` must stay put until the call returned.
    pub(crate) fn raw(&self) -> sys::sharplight_output_allocator {
        sys::sharplight_output_allocator {
            struct_size: std::mem::size_of::<sys::sharplight_output_allocator>() as u32,
            reserved: 0,
            allocate: Some(buffers_allocate),
            user_data: self as *const Buffers as *mut c_void,
        }
    }

    fn allocate(&self, size: usize, alignment: usize) -> *mut c_void {
        let buf = match alignment {
            0 | 1 => Buf::U8(vec![0; size]),
            2..=4 => Buf::U32(vec![0; size.div_ceil(4)]),
            5..=8 => Buf::U64(vec![0; size.div_ceil(8)]),
            _ => return ptr::null_mut(),
        };
        let p = buf.addr() as *mut c_void;
        self.0.lock().unwrap_or_else(|e| e.into_inner()).push(buf);
        p
    }

    /// The `count` values at `p` of a result: the buffer the library wrote them into, or a copy (NULL / 0 = empty).
    ///
    /// # Safety
    /// `p` points to `count` values (it is NULL or `count` is 0 otherwise).
    pub(crate) unsafe fn take<T: Element>(&self, p: *const T, count: usize) -> Vec<T> {
        if p.is_null() || count == 0 {
            return Vec::new();
        }
        let mut list = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = list.iter().position(|b| b.addr() == p as usize && b.bytes() >= count * std::mem::size_of::<T>()) {
            match T::from_buf(list.swap_remove(i), count) {
                Ok(v) => return v,
                Err(buf) => list.push(buf),
            }
        }
        drop(list);
        util::slice(p, count)
    }
}

unsafe extern "C" fn buffers_allocate(user_data: *mut c_void, size: usize, alignment: usize) -> *mut c_void {
    // A failed allocation is NULL (the call fails with out of memory); nothing unwinds into the library.
    panic::catch_unwind(AssertUnwindSafe(|| (*(user_data as *const Buffers)).allocate(size, alignment))).unwrap_or(ptr::null_mut())
}

enum Target<'a> {
    Vec(&'a mut Vec<f32>),
    Slice(Option<&'a mut [f32]>),
    With(Box<dyn FnMut(usize) -> Option<&'a mut [f32]> + Send + 'a>),
}

struct State<'a> {
    target: Target<'a>,
    /// Address and length (floats) of each array placed in this call.
    placed: Vec<(usize, usize)>,
    error: Option<Error>,
    panic: Option<Box<dyn std::any::Any + Send>>,
}

/// Where a result's large float array goes (`sharplight_output_allocator`): the embedding values of [`crate::Model::embed_into`] /
/// [`crate::Model::embed_multi_vector_into`], the samples of [`crate::Model::synthesize_speech_into`]. The library writes straight into
/// it, so a large result avoids the copy out of the library's memory; the result's own `values` / `samples` field stays empty.
///
/// ```no_run
/// # fn f(model: &sharplight::Model) -> sharplight::Result<()> {
/// let mut values = Vec::new();
/// let e = model.embed_into(&["a", "b"], &Default::default(), &mut sharplight::Output::vec(&mut values))?;
/// assert_eq!(values.len(), e.len() * e.dimensions);
/// # Ok(()) }
/// ```
///
/// An `Output` serves one call at a time and may be reused; [`Output::placed`] lists the arrays of the last call.
pub struct Output<'a>(Mutex<State<'a>>);

impl std::fmt::Debug for Output<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Output").field("placed", &self.placed()).finish()
    }
}

impl<'a> Output<'a> {
    fn new(target: Target<'a>) -> Output<'a> {
        Output(Mutex::new(State { target, placed: Vec::new(), error: None, panic: None }))
    }

    /// Into `values`, resized to the array's length (cleared when the result has none; one array per call: a result with several needs
    /// [`Output::with`]).
    pub fn vec(values: &'a mut Vec<f32>) -> Output<'a> {
        Output::new(Target::Vec(values))
    }

    /// Into the start of `values`, which must be large enough (one array, once: e.g. a tensor's memory).
    pub fn slice(values: &'a mut [f32]) -> Output<'a> {
        Output::new(Target::Slice(Some(values)))
    }

    /// Into the buffers `place` returns for the number of floats of each array (at least that long; `None` fails the call with
    /// [`Status::OutOfMemory`]). Runs during the call, on the calling thread or one of the engine's.
    pub fn with(place: impl FnMut(usize) -> Option<&'a mut [f32]> + Send + 'a) -> Output<'a> {
        Output::new(Target::With(Box::new(place)))
    }

    /// The lengths (floats) of the arrays placed by the last call, in the order the library asked for them.
    pub fn placed(&self) -> Vec<usize> {
        self.state().placed.iter().map(|&(_, n)| n).collect()
    }

    fn state(&self) -> std::sync::MutexGuard<'_, State<'a>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Starts a call: forgets the last call's arrays.
    pub(crate) fn begin(&self) -> sys::sharplight_output_allocator {
        let mut s = self.state();
        s.placed.clear();
        s.error = None;
        if let Target::Vec(v) = &mut s.target {
            v.clear(); // an empty result places nothing: no stale values of the last call
        }
        drop(s);
        sys::sharplight_output_allocator {
            struct_size: std::mem::size_of::<sys::sharplight_output_allocator>() as u32,
            reserved: 0,
            allocate: Some(output_allocate),
            user_data: self as *const Output as *mut c_void,
        }
    }

    /// Ends a call: continues a panic of the closure, else the error that made an allocation fail replaces the call's (out of memory).
    pub(crate) fn end<T>(&self, status: Result<T>) -> Result<T> {
        let mut s = self.state();
        if let Some(payload) = s.panic.take() {
            drop(s);
            panic::resume_unwind(payload);
        }
        match (status, s.error.take()) {
            (Err(_), Some(e)) => Err(e),
            (status, _) => status,
        }
    }

    fn place(&self, floats: usize) -> Result<*mut f32> {
        let mut guard = self.state();
        let s = &mut *guard;
        let p = match &mut s.target {
            Target::Vec(v) => {
                if !s.placed.is_empty() {
                    return Err(Error::new(
                        Status::InvalidArgument,
                        "Output::vec takes one array; this result has several (use Output::with)",
                    ));
                }
                v.clear();
                v.resize(floats, 0.0);
                v.as_mut_ptr()
            }
            Target::Slice(slot) => {
                let Some(values) = slot.take() else {
                    return Err(Error::new(
                        Status::InvalidArgument,
                        "Output::slice takes one array; this result has several (use Output::with)",
                    ));
                };
                if values.len() < floats {
                    return Err(Error::new(
                        Status::InvalidArgument,
                        format!("the output slice holds {} floats; the result needs {floats}", values.len()),
                    ));
                }
                values.as_mut_ptr()
            }
            Target::With(f) => match f(floats) {
                Some(values) if values.len() >= floats => values.as_mut_ptr(),
                Some(values) => {
                    return Err(Error::new(
                        Status::InvalidArgument,
                        format!("the output buffer holds {} floats; the result needs {floats}", values.len()),
                    ))
                }
                None => return Err(Error::new(Status::OutOfMemory, format!("no output buffer for {floats} floats"))),
            },
        };
        s.placed.push((p as usize, floats));
        Ok(p)
    }

    fn allocate(&self, size: usize, alignment: usize) -> *mut c_void {
        if self.state().error.is_some() {
            return ptr::null_mut();
        }
        let result = if alignment > 4 || size % 4 != 0 {
            Err(Error::new(Status::Internal, format!("an output array of {size} bytes aligned to {alignment} is not a float array")))
        } else {
            self.place(size / 4)
        };
        match result {
            Ok(p) => p as *mut c_void,
            Err(e) => {
                self.state().error = Some(e);
                ptr::null_mut()
            }
        }
    }

    /// Makes sure the `count` floats at `p` of a result are in the output: placed there by the library, or copied there now (a library
    /// that did not place them).
    ///
    /// # Safety
    /// `p` points to `count` floats, or is NULL / `count` is 0.
    pub(crate) unsafe fn settle(&self, p: *const f32, count: usize) -> Result<()> {
        if p.is_null() || count == 0 {
            return Ok(());
        }
        if self.state().placed.iter().any(|&(a, n)| a == p as usize && n >= count) {
            return Ok(());
        }
        let dest = self.place(count)?;
        ptr::copy_nonoverlapping(p, dest, count);
        Ok(())
    }
}

unsafe extern "C" fn output_allocate(user_data: *mut c_void, size: usize, alignment: usize) -> *mut c_void {
    let output = &*(user_data as *const Output);
    panic::catch_unwind(AssertUnwindSafe(|| output.allocate(size, alignment))).unwrap_or_else(|payload| {
        let mut s = output.state();
        s.error = Some(Error::new(Status::Internal, "the output buffer callback panicked"));
        s.panic = Some(payload);
        ptr::null_mut()
    })
}
