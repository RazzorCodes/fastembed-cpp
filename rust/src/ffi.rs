use std::ffi::{CStr, CString, c_char};
use fastembed::{TextEmbedding, InitOptions, EmbeddingModel};

pub struct EmbedderHandle
{
    inner: TextEmbedding,
    dims: usize,
}

thread_local! {
    static LAST_ERROR: std::cell::RefCell<Option<CString>> =
        const { std::cell::RefCell::new(None) };
}

fn set_last_error(msg: &str)
{
    LAST_ERROR.with(|e| {
        *e.borrow_mut() = CString::new(msg).ok();
    });
}

/// Returns the last error message from any fastembed operation.
/// The returned pointer is valid until the next fastembed call on this thread.
#[no_mangle]
pub extern "C" fn fastembed_last_error() -> *const c_char
{
    LAST_ERROR.with(|e| {
        e.borrow()
            .as_ref()
            .map(|s| s.as_ptr())
            .unwrap_or(std::ptr::null())
    })
}

/// Create a TextEmbedder loading the model from `model_dir`.
/// Returns null on failure; call `fastembed_last_error` for details.
#[no_mangle]
pub extern "C" fn fastembed_create(
    model_dir: *const c_char,
) -> *mut EmbedderHandle
{
    let dir = unsafe {
        if model_dir.is_null() {
            set_last_error("model_dir is null");
            return std::ptr::null_mut();
        }
        match CStr::from_ptr(model_dir).to_str() {
            Ok(s) => s.to_owned(),
            Err(_) => {
                set_last_error("model_dir is not valid UTF-8");
                return std::ptr::null_mut();
            }
        }
    };

    let opts = InitOptions::new(EmbeddingModel::BGESmallENV15)
        .with_cache_dir(std::path::PathBuf::from(&dir));

    match TextEmbedding::try_new(opts) {
        Ok(model) => {
            let dims = match model.embed(vec!["probe"], None) {
                Ok(v) => v.first().map(|e| e.len()).unwrap_or(384),
                Err(_) => 384,
            };
            Box::into_raw(Box::new(EmbedderHandle { inner: model, dims }))
        }
        Err(e) => {
            set_last_error(&e.to_string());
            std::ptr::null_mut()
        }
    }
}

/// Returns the embedding dimension of the loaded model.
#[no_mangle]
pub extern "C" fn fastembed_dimensions(h: *mut EmbedderHandle) -> usize
{
    if h.is_null() {
        return 0;
    }
    unsafe { (*h).dims }
}

/// Embed a single text. Returns a heap-allocated float array of length `*out_len`.
/// Caller must free with `fastembed_free_vec`. Returns null on failure.
#[no_mangle]
pub extern "C" fn fastembed_embed(
    h: *mut EmbedderHandle,
    text: *const c_char,
    out_len: *mut usize,
) -> *mut f32
{
    if h.is_null() || text.is_null() || out_len.is_null() {
        set_last_error("null argument");
        return std::ptr::null_mut();
    }

    let s = unsafe {
        match CStr::from_ptr(text).to_str() {
            Ok(s) => s.to_owned(),
            Err(_) => {
                set_last_error("text is not valid UTF-8");
                return std::ptr::null_mut();
            }
        }
    };

    let model = unsafe { &(*h).inner };
    match model.embed(vec![s], None) {
        Ok(mut vecs) => {
            if vecs.is_empty() {
                set_last_error("embed returned empty results");
                return std::ptr::null_mut();
            }
            let mut vec = vecs.remove(0);
            vec.shrink_to_fit();
            let len = vec.len();
            let ptr = vec.as_mut_ptr();
            std::mem::forget(vec);
            unsafe { *out_len = len };
            ptr
        }
        Err(e) => {
            set_last_error(&e.to_string());
            std::ptr::null_mut()
        }
    }
}

/// Embed a batch of texts. Returns a flat row-major float matrix (count × dims).
/// Sets `*out_dims` to embedding dimension and `*out_count` to number of embeddings.
/// Caller must free with `fastembed_free_vec`. Returns null on failure.
#[no_mangle]
pub extern "C" fn fastembed_embed_batch(
    h: *mut EmbedderHandle,
    texts: *const *const c_char,
    count: usize,
    out_dims: *mut usize,
    out_count: *mut usize,
) -> *mut f32
{
    if h.is_null() || texts.is_null() || out_dims.is_null() || out_count.is_null()
    {
        set_last_error("null argument");
        return std::ptr::null_mut();
    }

    let strings: Vec<String> = unsafe {
        (0..count)
            .map(|i| {
                let ptr = *texts.add(i);
                if ptr.is_null() {
                    Ok(String::new())
                } else {
                    CStr::from_ptr(ptr)
                        .to_str()
                        .map(|s| s.to_owned())
                        .map_err(|_| ())
                }
            })
            .collect::<Result<Vec<_>, _>>()
            .unwrap_or_default()
    };

    let model = unsafe { &(*h).inner };
    match model.embed(strings, None) {
        Ok(vecs) => {
            if vecs.is_empty() {
                set_last_error("embed returned empty results");
                return std::ptr::null_mut();
            }
            let dims = vecs[0].len();
            let n = vecs.len();
            let mut flat: Vec<f32> = Vec::with_capacity(n * dims);
            for v in vecs {
                flat.extend_from_slice(&v);
            }
            flat.shrink_to_fit();
            let ptr = flat.as_mut_ptr();
            std::mem::forget(flat);
            unsafe {
                *out_dims = dims;
                *out_count = n;
            }
            ptr
        }
        Err(e) => {
            set_last_error(&e.to_string());
            std::ptr::null_mut()
        }
    }
}

/// Free a float vector previously returned by `fastembed_embed` or
/// `fastembed_embed_batch`. `len` must match `*out_len` / `(*out_dims * *out_count)`.
#[no_mangle]
pub extern "C" fn fastembed_free_vec(ptr: *mut f32, len: usize)
{
    if !ptr.is_null() && len > 0 {
        unsafe {
            drop(Vec::from_raw_parts(ptr, len, len));
        }
    }
}

/// Destroy the embedder handle created by `fastembed_create`.
#[no_mangle]
pub extern "C" fn fastembed_destroy(h: *mut EmbedderHandle)
{
    if !h.is_null() {
        unsafe {
            drop(Box::from_raw(h));
        }
    }
}
