//! Image encoder backed by llama.cpp's `mtmd.dll`, without text weights: on the CPU, or on an
//! NVIDIA GPU for one picture at a time while it has memory to spare.
//!
//! Opens a vocab-only copy of the text model's GGUF header (stripped of `split.*` keys)
//! alongside the `mmproj` GGUF, encodes an RGB image into decoder embedding rows and their
//! M-RoPE `(t, x, y)` positions, and frees everything on drop.

use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use candle_core::quantized::gguf_file::{self, Content, Value};

use crate::backends::{VISION, VISION_UNSUPPORTED};
use crate::cuda_libs::dll_missing;
use crate::image_encoder::encoder_memory;
use crate::memory::{GPU_WORK, VALVE_FREE};

const MAX_SIDE: u32 = 8192;
const MIN_TOKENS: u32 = 64;
const MAX_TOKENS: u32 = 4096;
/// `clip.projector_type` of the only supported projector.
const QWEN3VL_PROJECTOR: &str = "qwen3vl_merger";

/// Packed 8-bit RGB image (`width * height * 3` bytes, row-major).
pub struct RgbImage<'a> {
    pub width: u32,
    pub height: u32,
    pub pixels: &'a [u8],
}

/// Embedding rows produced by encoding one image.
///
/// `positions`: `(t, x, y)` of each row, from 0.
pub struct ImageRows {
    pub rows: Vec<f32>,
    pub width: usize,
    pub n_pos: u32,
    pub positions: Vec<[u32; 3]>,
}

/// Loaded `mtmd` vision encoder for one text model width and token budget.
pub struct Vision {
    inner: ffi::Inner,
}

impl Vision {
    /// Validates the token budget, DLL folder, text header and `mmproj`, then loads the
    /// vision encoder on the CPU. A picture goes to the GPU instead if [`gpu_fits`] then.
    pub fn open(libs: &Path, text_gguf: &Path, mmproj: &Path, max_tokens: u32) -> Result<Self> {
        validate_max_tokens(max_tokens)?;
        let Some(archive) = VISION else {
            bail!("{VISION_UNSUPPORTED}");
        };
        for dll in archive.dlls {
            ensure!(
                !dll_missing(libs, dll),
                "vision library {} is missing or has the wrong size in {}",
                dll.name(),
                libs.display()
            );
        }
        let header = read_vocab_header(text_gguf)?;
        check_mmproj(mmproj, header.width)?;
        let vocab = temp_vocab()?;
        header.write(&vocab)?;
        let inner = ffi::Inner::open(libs, &vocab, mmproj, header.width, max_tokens)?;
        Ok(Self { inner })
    }

    /// Encodes `image` into embedding rows and M-RoPE positions.
    pub fn encode(&self, image: &RgbImage) -> Result<ImageRows> {
        validate_image(image)?;
        self.inner.encode(image)
    }
}

/// Whether an `mmproj` of `size` bytes may be loaded and computed on a GPU with `free` bytes:
/// its weights and compute buffers, leaving what a turn works in and the valve's room, so the
/// node never gives up layers or conversations for a picture. A DLL that aborts for lack of
/// memory would take the whole process with it.
#[cfg_attr(not(all(windows, target_arch = "x86_64")), allow(dead_code))]
fn gpu_fits(free: u64, size: u64) -> bool {
    free >= encoder_memory(size) + GPU_WORK + VALVE_FREE
}

fn validate_max_tokens(max_tokens: u32) -> Result<()> {
    ensure!(
        (MIN_TOKENS..=MAX_TOKENS).contains(&max_tokens),
        "max_tokens must be in {MIN_TOKENS}..={MAX_TOKENS}, got {max_tokens}"
    );
    Ok(())
}

fn validate_image(image: &RgbImage) -> Result<()> {
    ensure!(
        (1..=MAX_SIDE).contains(&image.width) && (1..=MAX_SIDE).contains(&image.height),
        "image dimensions must be in 1..={MAX_SIDE}, got {}x{}",
        image.width,
        image.height
    );
    let expected = image.width as usize * image.height as usize * 3;
    ensure!(
        image.pixels.len() == expected,
        "expected {expected} RGB bytes for {}x{}, got {}",
        image.width,
        image.height,
        image.pixels.len()
    );
    Ok(())
}

/// A text GGUF's metadata, and the width of its embeddings (`<arch>.embedding_length`).
struct VocabHeader {
    content: Content,
    width: usize,
}

fn read_vocab_header(text_gguf: &Path) -> Result<VocabHeader> {
    let content = read_gguf(text_gguf)
        .with_context(|| format!("reading text GGUF {}", text_gguf.display()))?;
    let arch = content
        .metadata
        .get("general.architecture")
        .and_then(|v| v.to_string().ok())
        .context("text GGUF lacks general.architecture")?;
    let key = format!("{arch}.embedding_length");
    let width_u64 = content
        .metadata
        .get(&key)
        .with_context(|| format!("text GGUF lacks {key}"))?
        .to_u64()
        .with_context(|| format!("{key} is not an integer"))?;
    let width = usize::try_from(width_u64).context("embedding_length does not fit in usize")?;
    ensure!(width > 0, "{key} must be greater than 0");
    Ok(VocabHeader { content, width })
}

impl VocabHeader {
    /// Writes the metadata without tensors and without `split.*` keys to `out`.
    fn write(&self, out: &Path) -> Result<()> {
        let mut metadata: Vec<(&str, &Value)> = self
            .content
            .metadata
            .iter()
            .filter(|(k, _)| !k.starts_with("split."))
            .map(|(k, v)| (k.as_str(), v))
            .collect();
        metadata.sort_by_key(|(k, _)| *k);

        let file = File::create(out).with_context(|| format!("creating {}", out.display()))?;
        let mut writer = BufWriter::new(file);
        gguf_file::write(&mut writer, &metadata, &[])
            .with_context(|| format!("writing vocab GGUF {}", out.display()))
    }
}

/// Validates that `mmproj` is a readable GGUF of a Qwen3-VL projector without deepstack
/// layers, whose output rows are `width` wide.
///
/// llama.cpp takes that width from the `mm.2.bias` tensor (times one plus the number of
/// deepstack layers), not from `clip.vision.projection_dim`, and `Vision::encode` reads the
/// output buffer with it: both are checked.
fn check_mmproj(mmproj: &Path, width: usize) -> Result<()> {
    let content =
        read_gguf(mmproj).with_context(|| format!("reading mmproj GGUF {}", mmproj.display()))?;
    // Same lookup order as llama.cpp: the second key is for models with mixed modalities.
    let projector = ["clip.projector_type", "clip.vision.projector_type"]
        .into_iter()
        .find_map(|key| content.metadata.get(key))
        .context("mmproj lacks clip.projector_type")?
        .to_string()
        .context("the mmproj projector type is not a string")?;
    ensure!(
        projector == QWEN3VL_PROJECTOR,
        "mmproj projector type {projector} is not supported, only {QWEN3VL_PROJECTOR}"
    );
    let proj_dim = content
        .metadata
        .get("clip.vision.projection_dim")
        .context("mmproj lacks clip.vision.projection_dim")?
        .to_u64()
        .context("clip.vision.projection_dim is not an integer")?;
    ensure!(
        proj_dim == width as u64,
        "mmproj projection_dim ({proj_dim}) does not match text embedding_length ({width})"
    );
    if let Some(deepstack) = content.metadata.get("clip.vision.is_deepstack_layers") {
        let flags = deepstack
            .to_vec()
            .context("clip.vision.is_deepstack_layers is not an array")?;
        for (i, flag) in flags.iter().enumerate() {
            ensure!(
                !flag.to_bool().with_context(|| format!(
                    "clip.vision.is_deepstack_layers[{i}] is not a bool"
                ))?,
                "mmproj uses deepstack layers (layer {i}), which are not supported"
            );
        }
    }
    // llama.cpp detects deepstack layers by their tensors.
    if let Some(name) = content
        .tensor_infos
        .keys()
        .find(|name| name.starts_with("v.deepstack."))
    {
        bail!("mmproj has deepstack tensors ({name}), which are not supported");
    }
    let bias = content
        .tensor_infos
        .get("mm.2.bias")
        .context("mmproj lacks the mm.2.bias tensor")?;
    ensure!(
        bias.shape.dims() == [width],
        "mmproj mm.2.bias shape {:?} does not match text embedding_length ({width})",
        bias.shape.dims()
    );
    Ok(())
}

fn read_gguf(path: &Path) -> Result<Content> {
    let file = File::open(path)?;
    let mut reader = BufReader::new(file);
    Ok(Content::read(&mut reader)?)
}

/// A unique temporary GGUF, removed on drop.
fn temp_vocab() -> Result<tempfile::TempPath> {
    Ok(tempfile::Builder::new()
        .prefix("iamule-vocab-")
        .suffix(".gguf")
        .tempfile()
        .context("creating a temporary vocab GGUF")?
        .into_temp_path())
}

#[cfg(all(windows, target_arch = "x86_64"))]
mod ffi {
    use std::ffi::{CStr, CString, c_char, c_int, c_void};
    use std::path::Path;
    use std::sync::OnceLock;

    use anyhow::{Context, Result, bail, ensure};
    use iamule_model::ggml::{Kind, backend_libs, engine_lock, open_library, preload};

    use super::{ImageRows, RgbImage, gpu_fits};
    use crate::image_encoder::BadImage;
    use crate::llama::{LlamaModelParams, c_path, sym};

    const MTMD_INPUT_CHUNK_TYPE_IMAGE: c_int = 1;
    const GGML_DEVICE_GPU: c_int = 1;
    const MEDIA_MARKER: &[u8] = b"<__media__>\0";

    #[repr(C)]
    struct MtmdContextParams {
        use_gpu: bool,
        device: *mut c_void,
        print_timings: bool,
        n_threads: i32,
        image_marker: *const c_char,
        media_marker: *const c_char,
        flash_attn_type: i32,
        warmup: bool,
        image_min_tokens: i32,
        image_max_tokens: i32,
        cb_eval: *const c_void,
        cb_eval_user_data: *mut c_void,
        batch_max_tokens: i32,
        progress_callback: *const c_void,
        progress_callback_user_data: *mut c_void,
    }

    #[repr(C)]
    struct MtmdInputText {
        text: *const c_char,
        text_len: usize,
        add_special: bool,
        parse_special: bool,
    }

    #[repr(C)]
    struct MtmdDecoderPos {
        t: u32,
        x: u32,
        y: u32,
        _z: u32,
    }

    struct Symbols {
        dev_by_type: unsafe extern "C" fn(c_int) -> *mut c_void,
        dev_memory: unsafe extern "C" fn(*mut c_void, *mut usize, *mut usize),
        backend_load: unsafe extern "C" fn(*const c_char) -> bool,
        backend_init: unsafe extern "C" fn(),
        model_default_params: unsafe extern "C" fn() -> LlamaModelParams,
        model_load: unsafe extern "C" fn(*const c_char, LlamaModelParams) -> *mut c_void,
        model_free: unsafe extern "C" fn(*mut c_void),
        context_params_default: unsafe extern "C" fn() -> MtmdContextParams,
        init_from_file:
            unsafe extern "C" fn(*const c_char, *const c_void, MtmdContextParams) -> *mut c_void,
        mtmd_free: unsafe extern "C" fn(*mut c_void),
        decode_use_mrope: unsafe extern "C" fn(*const c_void) -> bool,
        support_vision: unsafe extern "C" fn(*const c_void) -> bool,
        bitmap_init: unsafe extern "C" fn(u32, u32, *const u8) -> *mut c_void,
        bitmap_free: unsafe extern "C" fn(*mut c_void),
        chunks_init: unsafe extern "C" fn() -> *mut c_void,
        chunks_size: unsafe extern "C" fn(*const c_void) -> usize,
        chunks_get: unsafe extern "C" fn(*const c_void, usize) -> *const c_void,
        chunks_free: unsafe extern "C" fn(*mut c_void),
        chunk_get_type: unsafe extern "C" fn(*const c_void) -> c_int,
        chunk_get_tokens_image: unsafe extern "C" fn(*const c_void) -> *const c_void,
        chunk_get_n_tokens: unsafe extern "C" fn(*const c_void) -> usize,
        chunk_get_n_pos: unsafe extern "C" fn(*const c_void) -> i32,
        image_tokens_get_decoder_pos:
            unsafe extern "C" fn(*const c_void, i32, usize) -> MtmdDecoderPos,
        tokenize: unsafe extern "C" fn(
            *const c_void,
            *mut c_void,
            *const MtmdInputText,
            *const *const c_void,
            usize,
        ) -> i32,
        encode_chunk: unsafe extern "C" fn(*mut c_void, *const c_void) -> i32,
        get_output_embd: unsafe extern "C" fn(*mut c_void) -> *const f32,
        // Last field: the function pointers above die with the loaded libraries.
        _libs: Vec<libloading::Library>,
    }

    unsafe impl Send for Symbols {}
    unsafe impl Sync for Symbols {}

    impl Symbols {
        fn load(dir: &Path) -> Result<Self> {
            // SAFETY: libraries are kept alive in `_libs` inside the process-wide `OnceLock`.
            unsafe {
                let mut libs = preload(dir, Kind::in_dir(dir))?;
                let llama_path = dir.join("llama.dll");
                let llama = open_library(&llama_path)
                    .with_context(|| format!("loading {}", llama_path.display()))?;
                let mtmd_path = dir.join("mtmd.dll");
                let mtmd = open_library(&mtmd_path)
                    .with_context(|| format!("loading {}", mtmd_path.display()))?;
                let ggml = &libs[libs.len() - 1];
                let base = &libs[libs.len() - 2];

                let syms = Self {
                    dev_by_type: sym(ggml, b"ggml_backend_dev_by_type\0")?,
                    dev_memory: sym(base, b"ggml_backend_dev_memory\0")?,
                    backend_load: sym(ggml, b"ggml_backend_load\0")?,
                    backend_init: sym(&llama, b"llama_backend_init\0")?,
                    model_default_params: sym(&llama, b"llama_model_default_params\0")?,
                    model_load: sym(&llama, b"llama_model_load_from_file\0")?,
                    model_free: sym(&llama, b"llama_model_free\0")?,
                    context_params_default: sym(&mtmd, b"mtmd_context_params_default\0")?,
                    init_from_file: sym(&mtmd, b"mtmd_init_from_file\0")?,
                    mtmd_free: sym(&mtmd, b"mtmd_free\0")?,
                    decode_use_mrope: sym(&mtmd, b"mtmd_decode_use_mrope\0")?,
                    support_vision: sym(&mtmd, b"mtmd_support_vision\0")?,
                    bitmap_init: sym(&mtmd, b"mtmd_bitmap_init\0")?,
                    bitmap_free: sym(&mtmd, b"mtmd_bitmap_free\0")?,
                    chunks_init: sym(&mtmd, b"mtmd_input_chunks_init\0")?,
                    chunks_size: sym(&mtmd, b"mtmd_input_chunks_size\0")?,
                    chunks_get: sym(&mtmd, b"mtmd_input_chunks_get\0")?,
                    chunks_free: sym(&mtmd, b"mtmd_input_chunks_free\0")?,
                    chunk_get_type: sym(&mtmd, b"mtmd_input_chunk_get_type\0")?,
                    chunk_get_tokens_image: sym(&mtmd, b"mtmd_input_chunk_get_tokens_image\0")?,
                    chunk_get_n_tokens: sym(&mtmd, b"mtmd_input_chunk_get_n_tokens\0")?,
                    chunk_get_n_pos: sym(&mtmd, b"mtmd_input_chunk_get_n_pos\0")?,
                    image_tokens_get_decoder_pos: sym(
                        &mtmd,
                        b"mtmd_image_tokens_get_decoder_pos\0",
                    )?,
                    tokenize: sym(&mtmd, b"mtmd_tokenize\0")?,
                    encode_chunk: sym(&mtmd, b"mtmd_encode_chunk\0")?,
                    get_output_embd: sym(&mtmd, b"mtmd_get_output_embd\0")?,
                    _libs: {
                        libs.push(llama);
                        libs.push(mtmd);
                        libs
                    },
                };
                Ok(syms)
            }
        }
    }

    static SYMBOLS: OnceLock<Symbols> = OnceLock::new();
    /// The libraries of the first `dir` asked for, loaded once. Call with the engine lock held.
    fn symbols(dir: &Path) -> Result<&'static Symbols> {
        if let Some(lib) = SYMBOLS.get() {
            return Ok(lib);
        }
        let lib = Symbols::load(dir)?;
        // SAFETY: `lib` keeps the libraries alive and every path is a valid C string.
        unsafe {
            if (lib.dev_by_type)(0).is_null() {
                // Only the CPU variants: the first of the list is the graphics backend.
                for name in backend_libs(Kind::in_dir(dir)).into_iter().skip(1) {
                    let path = c_path(&dir.join(name))?;
                    let _ = (lib.backend_load)(path.as_ptr());
                }
            }
            ensure!(
                !(lib.dev_by_type)(0).is_null(),
                "ggml could not register a CPU backend from {}",
                dir.display()
            );
            (lib.backend_init)();
        }
        Ok(SYMBOLS.get_or_init(|| lib))
    }

    /// An `mtmd` object, freed on drop.
    struct Owned {
        ptr: *mut c_void,
        free: unsafe extern "C" fn(*mut c_void),
    }

    impl Drop for Owned {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                // SAFETY: allocated by the matching `init` function and freed once.
                unsafe { (self.free)(self.ptr) };
            }
        }
    }

    pub(super) struct Inner {
        lib: &'static Symbols,
        model: *mut c_void,
        ctx: *mut c_void,
        width: usize,
        max_tokens: usize,
        mmproj: CString,
        mmproj_size: u64,
        /// Whether `libs` is the CUDA package, the only one a GPU is used with.
        cuda: bool,
    }

    // SAFETY: every FFI call on `model` and `ctx` holds the global engine lock.
    unsafe impl Send for Inner {}
    unsafe impl Sync for Inner {}

    /// A null pointer if `mtmd` could not load it.
    fn context(
        lib: &Symbols,
        model: *mut c_void,
        mmproj: &CStr,
        max_tokens: usize,
        use_gpu: bool,
    ) -> *mut c_void {
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get().min(8)) as i32;
        // SAFETY: `lib` is loaded, `model` is valid and `mmproj` is a valid C string.
        unsafe {
            let mut cparams = (lib.context_params_default)();
            cparams.use_gpu = use_gpu;
            cparams.warmup = false;
            cparams.print_timings = false;
            cparams.n_threads = threads;
            cparams.image_max_tokens = max_tokens as i32;
            (lib.init_from_file)(mmproj.as_ptr(), model, cparams)
        }
    }

    impl Inner {
        pub(super) fn open(
            libs: &Path,
            vocab_gguf: &Path,
            mmproj: &Path,
            width: usize,
            max_tokens: u32,
        ) -> Result<Self> {
            let vocab_c = c_path(vocab_gguf)?;
            let mmproj_c = c_path(mmproj)?;
            let mmproj_size = std::fs::metadata(mmproj)
                .with_context(|| format!("reading the size of {}", mmproj.display()))?
                .len();

            let _guard = engine_lock();
            let lib = symbols(libs)?;
            // SAFETY: `lib` is loaded and both paths are valid C strings.
            let model = unsafe {
                let mut mparams = (lib.model_default_params)();
                mparams.vocab_only = true;
                mparams.n_gpu_layers = 0;
                (lib.model_load)(vocab_c.as_ptr(), mparams)
            };
            ensure!(
                !model.is_null(),
                "llama.cpp could not load vocab header {}",
                vocab_gguf.display()
            );

            let ctx = context(lib, model, &mmproj_c, max_tokens as usize, false);
            // SAFETY: `ctx` is only queried when it is not null.
            let failure = unsafe {
                if ctx.is_null() {
                    Some(format!("mtmd could not load {}", mmproj.display()))
                } else if !(lib.support_vision)(ctx) {
                    Some(format!(
                        "mmproj {} does not support vision",
                        mmproj.display()
                    ))
                } else if !(lib.decode_use_mrope)(ctx) {
                    Some("vision encoder requires an M-RoPE model".to_owned())
                } else {
                    None
                }
            };
            if let Some(failure) = failure {
                // Freed by hand: dropping a `Self` here would lock the engine lock again.
                // SAFETY: both were created above and are freed once, context first.
                unsafe {
                    if !ctx.is_null() {
                        (lib.mtmd_free)(ctx);
                    }
                    (lib.model_free)(model);
                }
                bail!("{failure}");
            }
            Ok(Self {
                lib,
                model,
                ctx,
                width,
                max_tokens: max_tokens as usize,
                mmproj: mmproj_c,
                mmproj_size,
                cuda: Kind::in_dir(libs) == Kind::Cuda,
            })
        }

        /// A context on the GPU for one picture, if this process already registered CUDA
        /// (the engine that computes the text did) and there is memory to spare right now.
        /// Call with the engine lock held.
        fn on_gpu(&self) -> Option<Owned> {
            if !self.cuda {
                return None;
            }
            // SAFETY: a plain query to the registry.
            let device = unsafe { (self.lib.dev_by_type)(GGML_DEVICE_GPU) };
            if device.is_null() {
                return None;
            }
            let (mut free, mut total) = (0usize, 0usize);
            // SAFETY: a live device and two valid pointers.
            unsafe { (self.lib.dev_memory)(device, &mut free, &mut total) };
            if !gpu_fits(free as u64, self.mmproj_size) {
                tracing::debug!(free, "no room on the GPU to read a picture");
                return None;
            }
            let ptr = context(self.lib, self.model, &self.mmproj, self.max_tokens, true);
            if ptr.is_null() {
                tracing::warn!("mtmd could not load on the GPU: reading the picture on the CPU");
                return None;
            }
            Some(Owned {
                ptr,
                free: self.lib.mtmd_free,
            })
        }

        pub(super) fn encode(&self, image: &RgbImage) -> Result<ImageRows> {
            // Also held while the GPU's memory is read, taken and given back.
            let _guard = engine_lock();
            if let Some(gpu) = self.on_gpu() {
                match self.encode_with(gpu.ptr, image) {
                    Err(e) if !e.is::<BadImage>() => {
                        tracing::warn!("reading the picture on the CPU, the GPU failed: {e:#}");
                    }
                    done => return done,
                }
            }
            self.encode_with(self.ctx, image)
        }

        /// Call with the engine lock held.
        fn encode_with(&self, ctx: *mut c_void, image: &RgbImage) -> Result<ImageRows> {
            // SAFETY: `image.pixels` has been validated to have `width * height * 3` bytes.
            let bitmap = Owned {
                free: self.lib.bitmap_free,
                ptr: unsafe {
                    (self.lib.bitmap_init)(image.width, image.height, image.pixels.as_ptr())
                },
            };
            ensure!(
                !bitmap.ptr.is_null(),
                "mtmd could not allocate image bitmap"
            );

            let chunks = Owned {
                free: self.lib.chunks_free,
                ptr: unsafe { (self.lib.chunks_init)() },
            };
            ensure!(
                !chunks.ptr.is_null(),
                "mtmd could not allocate input chunks"
            );

            let text = MtmdInputText {
                text: MEDIA_MARKER.as_ptr().cast(),
                text_len: MEDIA_MARKER.len() - 1,
                add_special: false,
                parse_special: true,
            };
            let bitmaps = [bitmap.ptr as *const c_void];

            // SAFETY: `ctx`, `chunks.ptr`, `text` and `bitmaps` are valid for the call.
            let rc = unsafe { (self.lib.tokenize)(ctx, chunks.ptr, &text, bitmaps.as_ptr(), 1) };
            ensure!(rc == 0, "mtmd_tokenize failed with code {rc}");
            let n_chunks = unsafe { (self.lib.chunks_size)(chunks.ptr) };
            let mut image_chunk = None;
            for i in 0..n_chunks {
                let candidate = unsafe { (self.lib.chunks_get)(chunks.ptr, i) };
                ensure!(!candidate.is_null(), "mtmd returned a null chunk");
                let kind = unsafe { (self.lib.chunk_get_type)(candidate) };
                if kind == MTMD_INPUT_CHUNK_TYPE_IMAGE {
                    ensure!(
                        image_chunk.is_none(),
                        "expected exactly one image chunk, got more than one"
                    );
                    image_chunk = Some(candidate);
                } else {
                    ensure!(kind == 0, "unexpected media chunk type {kind}");
                }
            }
            let chunk =
                image_chunk.context("expected exactly one image chunk (type 1), got none")?;

            let img_tokens = unsafe { (self.lib.chunk_get_tokens_image)(chunk) };
            ensure!(!img_tokens.is_null(), "image chunk lacks image tokens");
            let n_tokens = unsafe { (self.lib.chunk_get_n_tokens)(chunk) };
            ensure!(n_tokens > 0, "image chunk has no tokens");
            let n_pos = unsafe { (self.lib.chunk_get_n_pos)(chunk) };
            ensure!(n_pos > 0, "image chunk has invalid n_pos ({n_pos})");

            // `image_max_tokens` is a resize target: the preprocessor can still go over it.
            // Before computing: the picture's fault, and no time spent on it.
            if n_tokens > self.max_tokens {
                return Err(BadImage(format!(
                    "image needs {n_tokens} tokens, over max_tokens ({})",
                    self.max_tokens
                ))
                .into());
            }
            let rc = unsafe { (self.lib.encode_chunk)(ctx, chunk) };
            ensure!(rc == 0, "mtmd_encode_chunk failed with code {rc}");

            let out = unsafe { (self.lib.get_output_embd)(ctx) };
            ensure!(!out.is_null(), "mtmd_get_output_embd returned null");
            let len = n_tokens
                .checked_mul(self.width)
                .context("image embedding size overflows")?;
            // Copy before releasing the engine lock so no concurrent encode can overwrite the buffer.
            let rows = unsafe { std::slice::from_raw_parts(out, len) }.to_vec();
            ensure!(
                rows.iter().all(|v| v.is_finite()),
                "vision encoder produced a non-finite embedding"
            );

            let mut positions = Vec::with_capacity(n_tokens);
            for i in 0..n_tokens {
                let p = unsafe { (self.lib.image_tokens_get_decoder_pos)(img_tokens, 0, i) };
                positions.push([p.t, p.x, p.y]);
            }

            Ok(ImageRows {
                rows,
                width: self.width,
                n_pos: n_pos as u32,
                positions,
            })
        }
    }

    impl Drop for Inner {
        fn drop(&mut self) {
            let _guard = engine_lock();
            // SAFETY: free the context before the model it references.
            unsafe {
                (self.lib.mtmd_free)(self.ctx);
                (self.lib.model_free)(self.model);
            }
        }
    }
}

#[cfg(not(all(windows, target_arch = "x86_64")))]
mod ffi {
    use std::path::Path;

    use anyhow::{Result, bail};

    use super::{ImageRows, RgbImage};
    use crate::backends::VISION_UNSUPPORTED;

    pub(super) struct Inner;

    impl Inner {
        pub(super) fn open(_: &Path, _: &Path, _: &Path, _: usize, _: u32) -> Result<Self> {
            bail!("{VISION_UNSUPPORTED}");
        }

        pub(super) fn encode(&self, _: &RgbImage) -> Result<ImageRows> {
            bail!("{VISION_UNSUPPORTED}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;

    use candle_core::quantized::QTensor;
    use candle_core::{Device, Tensor};

    /// A GGUF with `metadata` and one 1-D F32 tensor of each `(name, length)`.
    fn write_synthetic_gguf(path: &Path, metadata: &[(&str, &Value)], tensors: &[(&str, usize)]) {
        let tensors: Vec<(&str, QTensor)> = tensors
            .iter()
            .map(|&(name, len)| {
                let zeros = Tensor::zeros(len, candle_core::DType::F32, &Device::Cpu).unwrap();
                let tensor =
                    QTensor::quantize(&zeros, candle_core::quantized::GgmlDType::F32).unwrap();
                (name, tensor)
            })
            .collect();
        let refs: Vec<(&str, &QTensor)> = tensors.iter().map(|(n, t)| (*n, t)).collect();
        let mut w = BufWriter::new(File::create(path).unwrap());
        gguf_file::write(&mut w, metadata, &refs).unwrap();
    }

    /// The error of `check_mmproj` for a synthetic `mmproj` of a text model 128 wide.
    fn mmproj_error(metadata: &[(&str, &Value)], tensors: &[(&str, usize)]) -> Option<String> {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mmproj.gguf");
        write_synthetic_gguf(&path, metadata, tensors);
        check_mmproj(&path, 128).err().map(|e| format!("{e:#}"))
    }

    #[test]
    fn the_gpu_reads_a_picture_only_with_memory_to_spare() {
        // Qwen3.5-9B's mmproj.
        let size = 918 << 20;
        let need = encoder_memory(size) + GPU_WORK + VALVE_FREE;
        assert!(gpu_fits(need, size));
        assert!(!gpu_fits(need - 1, size));
        // What an 8 GB card had left with the whole model on it.
        assert!(!gpu_fits(1550 << 20, size));
    }

    #[test]
    fn validates_image_dimensions_byte_len_and_token_budget() {
        assert!(validate_max_tokens(64).is_ok());
        assert!(validate_max_tokens(4096).is_ok());
        assert!(validate_max_tokens(63).is_err());
        assert!(validate_max_tokens(4097).is_err());

        let px = vec![0u8; 4 * 2 * 3];
        assert!(
            validate_image(&RgbImage {
                width: 4,
                height: 2,
                pixels: &px
            })
            .is_ok()
        );
        assert!(
            validate_image(&RgbImage {
                width: 0,
                height: 2,
                pixels: &[]
            })
            .is_err()
        );
        assert!(
            validate_image(&RgbImage {
                width: 8193,
                height: 1,
                pixels: &[]
            })
            .is_err()
        );
        assert!(
            validate_image(&RgbImage {
                width: 4,
                height: 2,
                pixels: &px[..px.len() - 1]
            })
            .is_err()
        );
    }

    #[test]
    fn writes_vocab_gguf_without_tensors_or_split_keys() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("model.gguf");
        let dst = dir.path().join("vocab.gguf");
        let arch = Value::String("qwen35".into());
        let width = Value::U32(64);
        let split_count = Value::U16(2);
        let split_no = Value::U16(0);
        write_synthetic_gguf(
            &src,
            &[
                ("general.architecture", &arch),
                ("qwen35.embedding_length", &width),
                ("split.count", &split_count),
                ("split.no", &split_no),
            ],
            &[("blk.0.weight", 4)],
        );
        let header = read_vocab_header(&src).unwrap();
        assert_eq!(header.width, 64);
        header.write(&dst).unwrap();

        let content = read_gguf(&dst).unwrap();
        assert!(content.tensor_infos.is_empty());
        assert!(!content.metadata.keys().any(|k| k.starts_with("split.")));
        assert_eq!(
            content.metadata["general.architecture"]
                .to_string()
                .unwrap(),
            "qwen35"
        );
        assert_eq!(
            content.metadata["qwen35.embedding_length"]
                .to_u64()
                .unwrap(),
            64
        );
    }

    /// Who coordinates may have only the header of the text model: the metadata
    /// and the list of tensors, none of their data.
    #[test]
    fn a_header_alone_gives_the_vocabulary() {
        let dir = tempfile::tempdir().unwrap();
        let whole = dir.path().join("model.gguf");
        let arch = Value::String("qwen35".into());
        let width = Value::U32(64);
        write_synthetic_gguf(
            &whole,
            &[
                ("general.architecture", &arch),
                ("qwen35.embedding_length", &width),
            ],
            &[("blk.0.weight", 4096)],
        );
        let data = read_gguf(&whole).unwrap().tensor_data_offset;
        let header = dir.path().join("header.gguf");
        let bytes = fs::read(&whole).unwrap();
        fs::write(&header, &bytes[..data as usize]).unwrap();
        assert_eq!(read_vocab_header(&header).unwrap().width, 64);
    }

    #[test]
    fn accepts_a_qwen3vl_mmproj() {
        let projector = Value::String(QWEN3VL_PROJECTOR.into());
        let dim = Value::U32(128);
        let flags = Value::Array(vec![Value::Bool(false), Value::Bool(false)]);
        for key in ["clip.projector_type", "clip.vision.projector_type"] {
            let error = mmproj_error(
                &[
                    (key, &projector),
                    ("clip.vision.projection_dim", &dim),
                    ("clip.vision.is_deepstack_layers", &flags),
                ],
                &[("mm.2.bias", 128)],
            );
            assert_eq!(error, None, "{key}");
        }
    }

    #[test]
    fn rejects_a_missing_or_garbage_mmproj() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("missing.gguf");
        let garbage = dir.path().join("garbage.gguf");
        fs::write(&garbage, b"not a gguf").unwrap();
        for path in [missing, garbage] {
            let error = format!("{:#}", check_mmproj(&path, 128).unwrap_err());
            assert!(error.contains("reading mmproj GGUF"), "{error}");
        }
    }

    #[test]
    fn rejects_an_mmproj_of_another_projector_type() {
        let projector = Value::String("qwen2.5vl_merger".into());
        let dim = Value::U32(128);
        let error = mmproj_error(
            &[
                ("clip.projector_type", &projector),
                ("clip.vision.projection_dim", &dim),
            ],
            &[("mm.2.bias", 128)],
        )
        .unwrap();
        assert!(error.contains("is not supported"), "{error}");

        let error = mmproj_error(&[("clip.vision.projection_dim", &dim)], &[]).unwrap();
        assert!(error.contains("lacks clip.projector_type"), "{error}");
    }

    #[test]
    fn rejects_an_mmproj_with_another_projection_dim() {
        let projector = Value::String(QWEN3VL_PROJECTOR.into());
        let dim = Value::U32(256);
        let error = mmproj_error(
            &[
                ("clip.projector_type", &projector),
                ("clip.vision.projection_dim", &dim),
            ],
            &[("mm.2.bias", 128)],
        )
        .unwrap();
        assert!(error.contains("projection_dim (256)"), "{error}");
    }

    #[test]
    fn rejects_an_mmproj_with_deepstack_flags() {
        let projector = Value::String(QWEN3VL_PROJECTOR.into());
        let dim = Value::U32(128);
        let flags = Value::Array(vec![Value::Bool(false), Value::Bool(true)]);
        let error = mmproj_error(
            &[
                ("clip.projector_type", &projector),
                ("clip.vision.projection_dim", &dim),
                ("clip.vision.is_deepstack_layers", &flags),
            ],
            &[("mm.2.bias", 128)],
        )
        .unwrap();
        assert!(error.contains("deepstack layers (layer 1)"), "{error}");
    }

    #[test]
    fn rejects_an_mmproj_with_deepstack_tensors() {
        let projector = Value::String(QWEN3VL_PROJECTOR.into());
        let dim = Value::U32(128);
        let error = mmproj_error(
            &[
                ("clip.projector_type", &projector),
                ("clip.vision.projection_dim", &dim),
            ],
            &[("mm.2.bias", 128), ("v.deepstack.5.fc1.weight", 4)],
        )
        .unwrap();
        assert!(error.contains("deepstack tensors"), "{error}");
    }

    #[test]
    fn rejects_an_mmproj_whose_output_bias_has_another_width() {
        let projector = Value::String(QWEN3VL_PROJECTOR.into());
        let dim = Value::U32(128);
        let metadata = [
            ("clip.projector_type", &projector),
            ("clip.vision.projection_dim", &dim),
        ];
        let error = mmproj_error(&metadata, &[("mm.2.bias", 64)]).unwrap();
        assert!(error.contains("mm.2.bias shape [64]"), "{error}");

        let error = mmproj_error(&metadata, &[]).unwrap();
        assert!(error.contains("lacks the mm.2.bias tensor"), "{error}");
    }

    #[test]
    fn rejects_a_folder_without_the_vision_libraries() {
        let empty = tempfile::tempdir().unwrap();
        let unused = empty.path().join("unused.gguf");
        let error = Vision::open(empty.path(), &unused, &unused, 256)
            .err()
            .map(|e| format!("{e:#}"))
            .unwrap();
        #[cfg(all(windows, target_arch = "x86_64"))]
        assert!(
            error.contains("is missing or has the wrong size"),
            "{error}"
        );
        #[cfg(not(all(windows, target_arch = "x86_64")))]
        assert_eq!(error, VISION_UNSUPPORTED);
    }

    #[test]
    #[ignore = "needs IAMULE_GGML_DIR, IAMULE_TEST_MODEL and IAMULE_TEST_MMPROJ"]
    fn encodes_a_real_image() {
        let libs = PathBuf::from(std::env::var("IAMULE_GGML_DIR").expect("IAMULE_GGML_DIR"));
        let text_gguf =
            PathBuf::from(std::env::var("IAMULE_TEST_MODEL").expect("IAMULE_TEST_MODEL"));
        let mmproj =
            PathBuf::from(std::env::var("IAMULE_TEST_MMPROJ").expect("IAMULE_TEST_MMPROJ"));
        crate::backends::fetch_vision(&libs).unwrap();

        let (w, h) = (640u32, 448u32);
        let gradient: Vec<u8> = (0..h)
            .flat_map(|y| {
                (0..w).flat_map(move |x| [(x % 256) as u8, (y % 256) as u8, ((x + y) % 256) as u8])
            })
            .collect();
        let solid = vec![128u8; (w * h * 3) as usize];
        let img_a = RgbImage {
            width: w,
            height: h,
            pixels: &gradient,
        };
        let img_b = RgbImage {
            width: w,
            height: h,
            pixels: &solid,
        };

        // Scoped so the first encoder is freed before the second one is loaded.
        {
            let vision = Vision::open(&libs, &text_gguf, &mmproj, 1024).unwrap();
            let started = std::time::Instant::now();
            let a = vision.encode(&img_a).unwrap();
            let elapsed_a = started.elapsed();
            assert_eq!(a.width, 1024);
            assert_eq!(a.positions.len(), 280);
            assert_eq!(a.rows.len(), 280 * 1024);
            assert_eq!(a.n_pos, 20);
            assert_eq!(a.positions[0], [0, 0, 0]);
            assert_eq!(a.positions[279], [0, 19, 13]);
            eprintln!(
                "max_tokens=1024: {}x{} n_pos={} first={:?} last={:?} ({:.2}s)",
                a.positions.len(),
                a.width,
                a.n_pos,
                a.positions[0],
                a.positions[279],
                elapsed_a.as_secs_f32()
            );
            let b = vision.encode(&img_b).unwrap();
            assert_eq!(b.rows.len(), a.rows.len());
            assert_ne!(a.rows, b.rows);
        }

        let small = Vision::open(&libs, &text_gguf, &mmproj, 64).unwrap();
        let started = std::time::Instant::now();
        let s = small.encode(&img_a).unwrap();
        let elapsed_s = started.elapsed();
        assert_eq!(s.width, 1024);
        assert_eq!(s.positions.len(), 54);
        assert_eq!(s.rows.len(), 54 * 1024);
        eprintln!(
            "max_tokens=64: {}x{} n_pos={} first={:?} last={:?} ({:.2}s)",
            s.positions.len(),
            s.width,
            s.n_pos,
            s.positions[0],
            s.positions[s.positions.len() - 1],
            elapsed_s.as_secs_f32()
        );

        // A side can't go under one token, so a very thin image goes over the budget.
        let (w, h) = (4096u32, 1u32);
        let strip = vec![128u8; (w * h * 3) as usize];
        let error = small
            .encode(&RgbImage {
                width: w,
                height: h,
                pixels: &strip,
            })
            .err()
            .map(|e| format!("{e:#}"))
            .expect("512 tokens are over a budget of 64");
        assert_eq!(error, "image needs 512 tokens, over max_tokens (64)");
    }

    /// Prints the `clip.*` and naming metadata of a vision file, the width of its
    /// text model and the result of the width and deepstack check (not of `Vision::open`).
    fn print_header(mmproj: &Path, text_gguf: &Path) {
        let content = match read_gguf(mmproj) {
            Ok(content) => content,
            Err(err) => {
                eprintln!("unreadable: {err:#}");
                return;
            }
        };
        let mut keys: Vec<_> = content
            .metadata
            .keys()
            .filter(|k| {
                k.starts_with("clip.")
                    || ["general.architecture", "general.name", "general.license"]
                        .contains(&k.as_str())
            })
            .collect();
        keys.sort();
        for key in keys {
            let value = &content.metadata[key];
            match value {
                Value::Array(items) if key == "clip.vision.is_deepstack_layers" => eprintln!(
                    "any deepstack = {}",
                    items.iter().any(|v| v.to_bool().unwrap_or(false))
                ),
                Value::Array(_)
                    if key == "clip.vision.image_mean" || key == "clip.vision.image_std" =>
                {
                    eprintln!("{key} = {value:?}")
                }
                Value::Array(items) => eprintln!("{key} = [{} items]", items.len()),
                Value::String(text) => eprintln!("{key} = {text}"),
                other => eprintln!("{key} = {other:?}"),
            }
        }
        match read_vocab_header(text_gguf) {
            Ok(header) => {
                eprintln!("text width = {}", header.width);
                match check_mmproj(mmproj, header.width) {
                    Ok(()) => eprintln!("width and deepstack check: ok"),
                    Err(err) => eprintln!("width and deepstack check: failed: {err:#}"),
                }
            }
            Err(err) => eprintln!("text GGUF absent: {err:#}"),
        }
    }

    /// Reads the header of every pinned, unconnected vision file in the test models
    /// directory and prints what the task that connects each family needs to know.
    #[test]
    #[ignore]
    fn unconnected_vision_headers_match_their_pins() {
        use clap::ValueEnum;
        let dir = crate::models::test_models_dir();
        let mut missing = Vec::new();
        for id in crate::models::ModelId::value_variants() {
            let Some(file) = id.unconnected_mmproj() else {
                continue;
            };
            let path = dir.join(file.name);
            let problem = match std::fs::metadata(&path) {
                Ok(meta) if meta.len() == file.size => {
                    eprintln!("== {id}: {}", file.name);
                    print_header(&path, &dir.join(id.file().name));
                    continue;
                }
                Ok(meta) => format!("{} bytes", meta.len()),
                Err(err) => err.to_string(),
            };
            missing.push(format!(
                "{}: {problem}, expected {} bytes",
                file.name, file.size
            ));
        }
        assert!(missing.is_empty(), "vision files not ready: {missing:#?}");
    }
}
