//! Zero-copy `memmap2` GGUF v3 reader and typed Qwen3.5 metadata extractor.
//!
//! Reads the GGUF v3 header, all metadata key-value pairs, and the tensor table
//! once on open while keeping all tensor payloads zero-copy in the memory-mapped
//! file. Every tensor slice returned by [`GgufFile::tensor`] is bounds-checked
//! against the aligned data region and validated against its [`GgmlType`] block
//! geometry.

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::fs::File;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use memmap2::Mmap;

/// GGUF magic header bytes (`"GGUF"`).
const GGUF_MAGIC: &[u8; 4] = b"GGUF";
/// Supported GGUF format version.
const GGUF_VERSION_3: u32 = 3;
/// Default GGUF tensor data alignment in bytes when `general.alignment` is absent.
const DEFAULT_ALIGNMENT: usize = 32;

/// GGML tensor quantization and floating-point storage formats supported by the
/// Qwen3.5 Spark engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[expect(
    non_camel_case_types,
    reason = "matches official GGML quantization type names (Q4_K, Q5_K, Q6_K, Q8_0)"
)]
#[non_exhaustive]
#[repr(u32)]
pub enum GgmlType {
    /// 32-bit IEEE 754 floating point (1 element / 4 bytes).
    F32 = 0,
    /// 16-bit IEEE 754 floating point (1 element / 2 bytes).
    F16 = 1,
    /// 8-bit block quantization (`Q8_0`, 32 elements / 34 bytes).
    Q8_0 = 8,
    /// 4-bit K-quant (`Q4_K`, 256 elements / 144 bytes).
    Q4_K = 12,
    /// 5-bit K-quant (`Q5_K`, 256 elements / 176 bytes).
    Q5_K = 13,
    /// 6-bit K-quant (`Q6_K`, 256 elements / 210 bytes).
    Q6_K = 14,
    /// 16-bit Brain Floating Point (1 element / 2 bytes).
    BF16 = 30,
}

impl GgmlType {
    /// Decodes a raw GGML type discriminant from a GGUF tensor header.
    ///
    /// # Errors
    ///
    /// Returns an error if `raw` does not match a supported [`GgmlType`].
    pub fn from_u32(raw: u32) -> Result<Self> {
        match raw {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            8 => Ok(Self::Q8_0),
            12 => Ok(Self::Q4_K),
            13 => Ok(Self::Q5_K),
            14 => Ok(Self::Q6_K),
            30 => Ok(Self::BF16),
            other => bail!("unsupported GGML tensor type discriminant: {other}"),
        }
    }

    /// Returns the raw GGML type discriminant matching `enum ggml_type`.
    pub const fn as_u32(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q8_0 => 8,
            Self::Q4_K => 12,
            Self::Q5_K => 13,
            Self::Q6_K => 14,
            Self::BF16 => 30,
        }
    }

    /// Returns the number of elements per quantization block (`qk`).
    pub const fn block_size(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 => 1,
            Self::Q8_0 => 32,
            Self::Q4_K | Self::Q5_K | Self::Q6_K => 256,
        }
    }

    /// Returns the byte size of one quantization block (`type_size`).
    pub const fn type_size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q8_0 => 34,
            Self::Q4_K => 144,
            Self::Q5_K => 176,
            Self::Q6_K => 210,
        }
    }

    /// Computes the exact byte size for a tensor with GGML dimension ordering
    /// `dims` (where `dims[0]` is the innermost contiguous dimension `ne0`).
    ///
    /// # Errors
    ///
    /// Returns an error if `dims` is empty, `dims[0]` is not divisible by
    /// [`Self::block_size`], or the byte length overflows `usize`.
    pub fn byte_size(self, dims: &[u64]) -> Result<usize> {
        let Some(&ne0_u64) = dims.first() else {
            bail!("tensor has zero dimensions");
        };
        let ne0 = usize::try_from(ne0_u64)
            .with_context(|| format!("tensor inner dim {ne0_u64} overflows usize"))?;
        let blk = self.block_size();
        ensure!(
            ne0.is_multiple_of(blk),
            "tensor inner dim {ne0} is not divisible by block size {blk} for {self:?}"
        );
        let row_bytes = (ne0 / blk)
            .checked_mul(self.type_size())
            .context("tensor row byte size overflow")?;
        let mut n_rows: usize = 1;
        for &d in dims.iter().skip(1) {
            let dim =
                usize::try_from(d).with_context(|| format!("tensor dim {d} overflows usize"))?;
            n_rows = n_rows.checked_mul(dim).context("tensor row count overflow")?;
        }
        row_bytes
            .checked_mul(n_rows)
            .context("tensor total byte size overflow")
    }
}

/// Typed array payload stored inside a GGUF metadata value (`GGUF_TYPE_ARRAY`).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum GgufArray {
    /// Array of unsigned 8-bit integers.
    Uint8(Vec<u8>),
    /// Array of signed 8-bit integers.
    Int8(Vec<i8>),
    /// Array of unsigned 16-bit integers.
    Uint16(Vec<u16>),
    /// Array of signed 16-bit integers.
    Int16(Vec<i16>),
    /// Array of unsigned 32-bit integers.
    Uint32(Vec<u32>),
    /// Array of signed 32-bit integers.
    Int32(Vec<i32>),
    /// Array of 32-bit floats.
    Float32(Vec<f32>),
    /// Array of booleans.
    Bool(Vec<bool>),
    /// Array of UTF-8 strings.
    String(Vec<String>),
    /// Nested array of arrays.
    Array(Vec<GgufArray>),
    /// Array of unsigned 64-bit integers.
    Uint64(Vec<u64>),
    /// Array of signed 64-bit integers.
    Int64(Vec<i64>),
    /// Array of 64-bit floats.
    Float64(Vec<f64>),
}

impl GgufArray {
    /// Returns the number of elements in the array.
    pub fn len(&self) -> usize {
        match self {
            Self::Uint8(v) => v.len(),
            Self::Int8(v) => v.len(),
            Self::Uint16(v) => v.len(),
            Self::Int16(v) => v.len(),
            Self::Uint32(v) => v.len(),
            Self::Int32(v) => v.len(),
            Self::Float32(v) => v.len(),
            Self::Bool(v) => v.len(),
            Self::String(v) => v.len(),
            Self::Array(v) => v.len(),
            Self::Uint64(v) => v.len(),
            Self::Int64(v) => v.len(),
            Self::Float64(v) => v.len(),
        }
    }

    /// Returns `true` if the array has zero elements.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Typed GGUF v3 metadata value supporting all 13 GGUF value types.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum GgufValue {
    /// Unsigned 8-bit integer (`GGUF_TYPE_UINT8 = 0`).
    Uint8(u8),
    /// Signed 8-bit integer (`GGUF_TYPE_INT8 = 1`).
    Int8(i8),
    /// Unsigned 16-bit integer (`GGUF_TYPE_UINT16 = 2`).
    Uint16(u16),
    /// Signed 16-bit integer (`GGUF_TYPE_INT16 = 3`).
    Int16(i16),
    /// Unsigned 32-bit integer (`GGUF_TYPE_UINT32 = 4`).
    Uint32(u32),
    /// Signed 32-bit integer (`GGUF_TYPE_INT32 = 5`).
    Int32(i32),
    /// 32-bit floating point (`GGUF_TYPE_FLOAT32 = 6`).
    Float32(f32),
    /// Boolean (`GGUF_TYPE_BOOL = 7`).
    Bool(bool),
    /// UTF-8 string (`GGUF_TYPE_STRING = 8`).
    String(String),
    /// Typed array (`GGUF_TYPE_ARRAY = 9`).
    Array(GgufArray),
    /// Unsigned 64-bit integer (`GGUF_TYPE_UINT64 = 10`).
    Uint64(u64),
    /// Signed 64-bit integer (`GGUF_TYPE_INT64 = 11`).
    Int64(i64),
    /// 64-bit floating point (`GGUF_TYPE_FLOAT64 = 12`).
    Float64(f64),
}

impl GgufValue {
    /// Extracts a non-negative integer value as `u64` if lossless.
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::Uint8(v) => Some(u64::from(v)),
            Self::Uint16(v) => Some(u64::from(v)),
            Self::Uint32(v) => Some(u64::from(v)),
            Self::Uint64(v) => Some(v),
            Self::Int8(v) => u64::try_from(v).ok(),
            Self::Int16(v) => u64::try_from(v).ok(),
            Self::Int32(v) => u64::try_from(v).ok(),
            Self::Int64(v) => u64::try_from(v).ok(),
            Self::Float32(_) | Self::Float64(_) | Self::Bool(_) | Self::String(_) | Self::Array(_) => {
                None
            }
        }
    }

    /// Extracts a non-negative integer value as `u32` if in range.
    pub fn as_u32(&self) -> Option<u32> {
        self.as_u64().and_then(|v| u32::try_from(v).ok())
    }

    /// Extracts a non-negative integer value as `usize` if in range.
    pub fn as_usize(&self) -> Option<usize> {
        self.as_u64().and_then(|v| usize::try_from(v).ok())
    }

    /// Extracts a signed integer value as `i32` if in range.
    pub fn as_i32(&self) -> Option<i32> {
        match *self {
            Self::Int8(v) => Some(i32::from(v)),
            Self::Int16(v) => Some(i32::from(v)),
            Self::Int32(v) => Some(v),
            Self::Int64(v) => i32::try_from(v).ok(),
            Self::Uint8(v) => Some(i32::from(v)),
            Self::Uint16(v) => Some(i32::from(v)),
            Self::Uint32(v) => i32::try_from(v).ok(),
            Self::Uint64(v) => i32::try_from(v).ok(),
            Self::Float32(_) | Self::Float64(_) | Self::Bool(_) | Self::String(_) | Self::Array(_) => {
                None
            }
        }
    }

    /// Extracts a floating-point value as `f32`.
    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::Float32(v) => Some(v),
            _ => None,
        }
    }

    /// Extracts a floating-point value as `f64`.
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::Float32(v) => Some(f64::from(v)),
            Self::Float64(v) => Some(v),
            _ => None,
        }
    }

    /// Extracts a boolean value.
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(v) => Some(v),
            _ => None,
        }
    }

    /// Extracts a string slice.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// Extracts a string array slice.
    pub fn as_str_array(&self) -> Option<&[String]> {
        match self {
            Self::Array(GgufArray::String(v)) => Some(v.as_slice()),
            _ => None,
        }
    }

    /// Extracts an `i32` array slice.
    pub fn as_i32_array(&self) -> Option<&[i32]> {
        match self {
            Self::Array(GgufArray::Int32(v)) => Some(v.as_slice()),
            _ => None,
        }
    }

    /// Extracts a `u32` array slice.
    pub fn as_u32_array(&self) -> Option<&[u32]> {
        match self {
            Self::Array(GgufArray::Uint32(v)) => Some(v.as_slice()),
            _ => None,
        }
    }

    /// Extracts a `bool` array slice.
    pub fn as_bool_array(&self) -> Option<&[bool]> {
        match self {
            Self::Array(GgufArray::Bool(v)) => Some(v.as_slice()),
            _ => None,
        }
    }
}

/// Metadata entry describing one tensor in a GGUF file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    /// Tensor name (e.g. `"blk.0.attn_norm.weight"`).
    pub name: String,
    /// GGML dimension array (`dims[0]` is innermost contiguous dimension `ne0`).
    pub dims: Vec<u64>,
    /// GGML storage / quantization format.
    pub ggml_type: GgmlType,
    /// Byte offset relative to the start of the aligned tensor data section.
    pub offset: u64,
    /// Exact tensor payload length in bytes.
    pub byte_len: usize,
}

/// Zero-copy view of a tensor's descriptor and raw bytes inside a [`GgufFile`].
#[derive(Debug, Clone, Copy)]
pub struct TensorView<'a> {
    /// Parsed tensor descriptor (name, dimensions, type, offset, byte length).
    pub info: &'a TensorInfo,
    /// Raw tensor payload bytes backed directly by the memory-mapped GGUF file.
    pub data: &'a [u8],
}

/// Summary statistics for an `F32` tensor (used to verify norm weight offsets
/// such as whether `+1.0` `RMSNorm` scaling is baked into checkpoint weights).
#[derive(Debug, Clone, PartialEq)]
pub struct TensorF32Stats {
    /// Tensor name.
    pub name: String,
    /// Tensor dimensions.
    pub dims: Vec<u64>,
    /// Number of `f32` elements.
    pub count: usize,
    /// First up to 8 elements of the tensor.
    pub first8: Vec<f32>,
    /// Arithmetic mean of all elements in `f64`.
    pub mean: f64,
    /// Minimum element value.
    pub min: f32,
    /// Maximum element value.
    pub max: f32,
}

/// Typed model configuration extracted from a Qwen3.5 GGUF checkpoint's KV
/// metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen35Config {
    /// `general.architecture` (expected `"qwen35"`).
    pub architecture: String,
    /// Total `qwen35.block_count` (includes MTP layers if present, e.g. 65).
    pub block_count: usize,
    /// Number of trunk transformer/DeltaNet blocks (`block_count - nextn_predict_layers`, e.g. 64).
    pub trunk_layer_count: usize,
    /// `qwen35.nextn_predict_layers` (e.g. 1).
    pub nextn_predict_layers: usize,
    /// `qwen35.context_length` (e.g. 262,144).
    pub context_length: usize,
    /// `qwen35.embedding_length` (e.g. 5,120).
    pub embedding_length: usize,
    /// `qwen35.feed_forward_length` (e.g. 17,408).
    pub feed_forward_length: usize,
    /// `qwen35.attention.head_count` (e.g. 24).
    pub head_count: usize,
    /// `qwen35.attention.head_count_kv` (e.g. 4).
    pub head_count_kv: usize,
    /// `qwen35.attention.key_length` (e.g. 256).
    pub key_length: usize,
    /// `qwen35.attention.value_length` (e.g. 256).
    pub value_length: usize,
    /// `qwen35.attention.layer_norm_rms_epsilon` (e.g. `1e-6`).
    pub rms_norm_eps: f32,
    /// `qwen35.rope.freq_base` (e.g. `1e7`).
    pub rope_freq_base: f32,
    /// `qwen35.rope.dimension_count` (partial `RoPE` width, e.g. 64).
    pub rope_dimension_count: usize,
    /// `qwen35.rope.dimension_sections` (`MRoPE` / `IMRoPE` sections, e.g. `[11, 11, 10, 0]`).
    pub rope_dimension_sections: [u32; 4],
    /// `qwen35.full_attention_interval` (e.g. 4: every 4th layer `(il + 1) % 4 == 0` is GQA).
    pub full_attention_interval: usize,
    /// Per-layer recurrence flags (`true` = Gated `DeltaNet`, `false` = Full GQA).
    pub recurrent_layers: Vec<bool>,
    /// `qwen35.ssm.conv_kernel` (e.g. 4).
    pub ssm_conv_kernel: usize,
    /// `qwen35.ssm.state_size` (e.g. 128).
    pub ssm_state_size: usize,
    /// `qwen35.ssm.group_count` (K/Q head count for GDN, e.g. 16).
    pub ssm_group_count: usize,
    /// `qwen35.ssm.time_step_rank` (V head count for GDN, e.g. 48).
    pub ssm_time_step_rank: usize,
    /// `qwen35.ssm.inner_size` (`time_step_rank * state_size`, e.g. 6,144).
    pub ssm_inner_size: usize,
    /// Vocabulary size from `tokenizer.ggml.tokens` (e.g. 248,320).
    pub vocab_size: usize,
    /// `tokenizer.ggml.bos_token_id` (e.g. 248,044).
    pub bos_token_id: u32,
    /// `tokenizer.ggml.eos_token_id` (e.g. 248,046).
    pub eos_token_id: u32,
    /// `tokenizer.ggml.padding_token_id` (e.g. 248,044).
    pub pad_token_id: u32,
    /// `tokenizer.ggml.add_bos_token` (`false` for Qwen3.5).
    pub add_bos_token: bool,
    /// Default top-k from `general.sampling.top_k` (e.g. 20).
    pub default_top_k: i32,
    /// Default top-p from `general.sampling.top_p` (e.g. 0.95).
    pub default_top_p: f32,
    /// Default temperature from `general.sampling.temp` (e.g. 1.0).
    pub default_temp: f32,
}

impl Qwen35Config {
    /// Returns `true` if `layer_idx` is a full GQA attention layer, and `false`
    /// if it is a recurrent Gated `DeltaNet` layer.
    pub fn is_full_attention_layer(&self, layer_idx: usize) -> bool {
        if let Some(&is_recurrent) = self.recurrent_layers.get(layer_idx) {
            return !is_recurrent;
        }
        self.full_attention_interval > 0
            && (layer_idx + 1).is_multiple_of(self.full_attention_interval)
    }
}

/// Backing storage for [`GgufFile`] — either a zero-copy `mmap` or an owned
/// byte buffer (used by unit tests).
enum GgufStorage {
    Mmap(Mmap),
    #[cfg(test)]
    Bytes(Vec<u8>),
}

impl GgufStorage {
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Mmap(m) => m.as_ref(),
            #[cfg(test)]
            Self::Bytes(b) => b.as_slice(),
        }
    }
}

/// Zero-copy GGUF v3 file reader backed by [`memmap2::Mmap`].
pub struct GgufFile {
    storage: GgufStorage,
    version: u32,
    alignment: usize,
    data_offset: usize,
    metadata: BTreeMap<String, GgufValue>,
    tensors: Vec<TensorInfo>,
    tensor_index: HashMap<String, usize>,
}

impl fmt::Debug for GgufFile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GgufFile")
            .field("version", &self.version)
            .field("alignment", &self.alignment)
            .field("data_offset", &self.data_offset)
            .field("file_bytes", &self.storage.as_slice().len())
            .field("kv_count", &self.metadata.len())
            .field("tensor_count", &self.tensors.len())
            .finish_non_exhaustive()
    }
}

impl GgufFile {
    /// Opens and memory-maps a GGUF v3 file from disk, parsing its header,
    /// metadata KV pairs, and tensor table without copying tensor weights.
    ///
    /// # Errors
    ///
    /// Returns an error if the file cannot be opened or mapped, does not have a
    /// valid GGUF v3 header, contains malformed KV entries, or has out-of-bounds
    /// tensor descriptors.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path_ref = path.as_ref();
        let file = File::open(path_ref)
            .with_context(|| format!("failed to open GGUF file {}", path_ref.display()))?;
        // SAFETY: The file is opened read-only and treated as an immutable GGUF
        // checkpoint for the lifetime of the `Mmap`. All reads are bounds-checked
        // against the mapped slice length.
        let mmap = unsafe { Mmap::map(&file) }
            .with_context(|| format!("failed to mmap GGUF file {}", path_ref.display()))?;
        Self::parse_storage(GgufStorage::Mmap(mmap))
    }

    #[cfg(test)]
    pub(crate) fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        Self::parse_storage(GgufStorage::Bytes(bytes))
    }

    fn parse_storage(storage: GgufStorage) -> Result<Self> {
        let bytes = storage.as_slice();
        let mut cursor = ByteCursor::new(bytes);

        let magic = cursor.read_bytes(4)?;
        ensure!(
            magic == GGUF_MAGIC,
            "invalid GGUF magic bytes: expected {GGUF_MAGIC:?}, got {magic:?}"
        );

        let version = cursor.read_u32()?;
        ensure!(
            version == GGUF_VERSION_3,
            "unsupported GGUF version {version}; only GGUF v{GGUF_VERSION_3} is supported"
        );

        let tensor_count_u64 = cursor.read_u64()?;
        let kv_count_u64 = cursor.read_u64()?;
        let tensor_count =
            usize::try_from(tensor_count_u64).context("GGUF tensor_count overflows usize")?;
        let kv_count = usize::try_from(kv_count_u64).context("GGUF kv_count overflows usize")?;

        let mut metadata = BTreeMap::new();
        for idx in 0..kv_count {
            let key = cursor
                .read_string()
                .with_context(|| format!("failed to read GGUF KV key #{idx}"))?;
            let value_type = cursor
                .read_u32()
                .with_context(|| format!("failed to read value type for key '{key}'"))?;
            let value = read_gguf_value(&mut cursor, value_type)
                .with_context(|| format!("failed to read value for key '{key}'"))?;
            metadata.insert(key, value);
        }

        let alignment = match metadata.get("general.alignment") {
            Some(val) => {
                let a = val
                    .as_usize()
                    .context("general.alignment is not a valid non-negative integer")?;
                ensure!(
                    a > 0 && a.is_power_of_two(),
                    "general.alignment must be a power of two, got {a}"
                );
                a
            }
            None => DEFAULT_ALIGNMENT,
        };

        let mut tensors = Vec::with_capacity(tensor_count);
        let mut tensor_index = HashMap::with_capacity(tensor_count);
        for idx in 0..tensor_count {
            let info = read_tensor_info(&mut cursor, idx)?;
            ensure!(
                !tensor_index.contains_key(&info.name),
                "duplicate tensor name '{}' in GGUF header",
                info.name
            );
            tensor_index.insert(info.name.clone(), tensors.len());
            tensors.push(info);
        }

        let header_end = cursor.pos();
        let data_offset = align_up(header_end, alignment)?;
        validate_tensor_bounds(&tensors, data_offset, bytes.len())?;

        Ok(Self {
            storage,
            version,
            alignment,
            data_offset,
            metadata,
            tensors,
            tensor_index,
        })
    }

    /// Returns the GGUF format version (always `3`).
    pub const fn version(&self) -> u32 {
        self.version
    }

    /// Returns the tensor data alignment in bytes.
    pub const fn alignment(&self) -> usize {
        self.alignment
    }

    /// Returns the byte offset in the file where the aligned tensor data
    /// section begins.
    pub const fn data_offset(&self) -> usize {
        self.data_offset
    }

    /// Returns the total size of the mapped file in bytes.
    pub fn file_len(&self) -> usize {
        self.storage.as_slice().len()
    }

    /// Returns the number of tensors in the file.
    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    /// Returns the number of metadata KV entries in the file.
    pub fn kv_count(&self) -> usize {
        self.metadata.len()
    }

    /// Returns the full metadata KV map.
    pub const fn metadata(&self) -> &BTreeMap<String, GgufValue> {
        &self.metadata
    }

    /// Looks up a metadata entry by key.
    pub fn get_kv(&self, key: &str) -> Option<&GgufValue> {
        self.metadata.get(key)
    }

    /// Returns all parsed tensor descriptors in header order.
    pub fn tensor_infos(&self) -> &[TensorInfo] {
        &self.tensors
    }

    /// Looks up a tensor descriptor by exact name.
    pub fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensor_index.get(name).map(|&idx| &self.tensors[idx])
    }

    /// Returns an iterator over all tensor names in header order.
    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.iter().map(|t| t.name.as_str())
    }

    /// Looks up a tensor by name and returns a zero-copy [`TensorView`]
    /// borrowing directly from the memory-mapped file.
    ///
    /// # Errors
    ///
    /// Returns an error if no tensor named `name` exists in the file.
    pub fn tensor(&self, name: &str) -> Result<TensorView<'_>> {
        let info = self
            .tensor_info(name)
            .with_context(|| format!("missing GGUF tensor '{name}'"))?;
        let rel_offset = usize::try_from(info.offset)
            .with_context(|| format!("tensor '{name}' offset overflows usize"))?;
        let start = self
            .data_offset
            .checked_add(rel_offset)
            .with_context(|| format!("tensor '{name}' start offset overflow"))?;
        let end = start
            .checked_add(info.byte_len)
            .with_context(|| format!("tensor '{name}' end offset overflow"))?;
        let data = self
            .storage
            .as_slice()
            .get(start..end)
            .with_context(|| format!("tensor '{name}' slice {start}..{end} out of bounds"))?;
        Ok(TensorView { info, data })
    }

    /// Reads an `F32` tensor into a `Vec<f32>` in little-endian order.
    ///
    /// # Errors
    ///
    /// Returns an error if the tensor is missing or its [`GgmlType`] is not
    /// [`GgmlType::F32`].
    pub fn tensor_f32(&self, name: &str) -> Result<Vec<f32>> {
        let view = self.tensor(name)?;
        ensure!(
            view.info.ggml_type == GgmlType::F32,
            "expected F32 tensor for '{name}', got {:?}",
            view.info.ggml_type
        );
        let (chunks, remainder) = view.data.as_chunks::<4>();
        ensure!(
            remainder.is_empty(),
            "F32 tensor '{name}' byte length {} is not a multiple of 4",
            view.data.len()
        );
        let mut out = Vec::with_capacity(chunks.len());
        for &bytes in chunks {
            out.push(f32::from_le_bytes(bytes));
        }
        Ok(out)
    }

    /// Inspects an `F32` tensor and returns its shape, first 8 values, mean,
    /// min, and max.
    ///
    /// # Errors
    ///
    /// Returns an error if the tensor is missing, not `F32`, or empty.
    pub fn inspect_f32_tensor(&self, name: &str) -> Result<TensorF32Stats> {
        let view = self.tensor(name)?;
        let values = self.tensor_f32(name)?;
        ensure!(!values.is_empty(), "F32 tensor '{name}' is empty");

        let mut sum = 0.0_f64;
        let mut min_val = f32::INFINITY;
        let mut max_val = f32::NEG_INFINITY;
        for &v in &values {
            sum += f64::from(v);
            if v < min_val {
                min_val = v;
            }
            if v > max_val {
                max_val = v;
            }
        }
        let count_u32 = u32::try_from(values.len())
            .with_context(|| format!("F32 tensor '{name}' element count overflows u32"))?;
        let mean = sum / f64::from(count_u32);
        let first8 = values.iter().take(8).copied().collect();

        Ok(TensorF32Stats {
            name: view.info.name.clone(),
            dims: view.info.dims.clone(),
            count: values.len(),
            first8,
            mean,
            min: min_val,
            max: max_val,
        })
    }

    /// Extracts a validated [`Qwen35Config`] from the GGUF metadata table.
    ///
    /// # Errors
    ///
    /// Returns an error if `general.architecture` is not `"qwen35"` or any
    /// required `qwen35.*` / `tokenizer.ggml.*` metadata key is missing or has
    /// an unexpected type.
    pub fn qwen35_config(&self) -> Result<Qwen35Config> {
        let architecture = self.require_str("general.architecture")?.to_owned();
        ensure!(
            architecture == "qwen35",
            "expected general.architecture == \"qwen35\", got \"{architecture}\""
        );

        let block_count = self.require_usize("qwen35.block_count")?;
        let nextn_predict_layers = self
            .get_kv("qwen35.nextn_predict_layers")
            .and_then(GgufValue::as_usize)
            .unwrap_or(0);
        let trunk_layer_count = block_count
            .checked_sub(nextn_predict_layers)
            .context("qwen35.nextn_predict_layers exceeds qwen35.block_count")?;

        let rope_dimension_sections = self.parse_rope_dimension_sections()?;
        let full_attention_interval = self.require_usize("qwen35.full_attention_interval")?;
        let recurrent_layers =
            self.parse_recurrent_layers(block_count, full_attention_interval)?;

        let vocab_size = self
            .get_kv("tokenizer.ggml.tokens")
            .and_then(GgufValue::as_str_array)
            .context("missing or invalid tokenizer.ggml.tokens string array")?
            .len();
        let bos_token_id = self.require_u32("tokenizer.ggml.bos_token_id")?;

        Ok(Qwen35Config {
            architecture,
            block_count,
            trunk_layer_count,
            nextn_predict_layers,
            context_length: self.require_usize("qwen35.context_length")?,
            embedding_length: self.require_usize("qwen35.embedding_length")?,
            feed_forward_length: self.require_usize("qwen35.feed_forward_length")?,
            head_count: self.require_usize("qwen35.attention.head_count")?,
            head_count_kv: self.require_usize("qwen35.attention.head_count_kv")?,
            key_length: self.require_usize("qwen35.attention.key_length")?,
            value_length: self.require_usize("qwen35.attention.value_length")?,
            rms_norm_eps: self.require_f32("qwen35.attention.layer_norm_rms_epsilon")?,
            rope_freq_base: self.require_f32("qwen35.rope.freq_base")?,
            rope_dimension_count: self.require_usize("qwen35.rope.dimension_count")?,
            rope_dimension_sections,
            full_attention_interval,
            recurrent_layers,
            ssm_conv_kernel: self.require_usize("qwen35.ssm.conv_kernel")?,
            ssm_state_size: self.require_usize("qwen35.ssm.state_size")?,
            ssm_group_count: self.require_usize("qwen35.ssm.group_count")?,
            ssm_time_step_rank: self.require_usize("qwen35.ssm.time_step_rank")?,
            ssm_inner_size: self.require_usize("qwen35.ssm.inner_size")?,
            vocab_size,
            bos_token_id,
            eos_token_id: self.require_u32("tokenizer.ggml.eos_token_id")?,
            pad_token_id: self
                .get_kv("tokenizer.ggml.padding_token_id")
                .and_then(GgufValue::as_u32)
                .unwrap_or(bos_token_id),
            add_bos_token: self
                .get_kv("tokenizer.ggml.add_bos_token")
                .and_then(GgufValue::as_bool)
                .unwrap_or(false),
            default_top_k: self
                .get_kv("general.sampling.top_k")
                .and_then(GgufValue::as_i32)
                .unwrap_or(20),
            default_top_p: self
                .get_kv("general.sampling.top_p")
                .and_then(GgufValue::as_f32)
                .unwrap_or(0.95),
            default_temp: self
                .get_kv("general.sampling.temp")
                .and_then(GgufValue::as_f32)
                .unwrap_or(1.0),
        })
    }

    fn parse_rope_dimension_sections(&self) -> Result<[u32; 4]> {
        let Some(v) = self.get_kv("qwen35.rope.dimension_sections") else {
            return Ok([0, 0, 0, 0]);
        };
        let vals: Vec<u32> = match v {
            GgufValue::Array(GgufArray::Uint32(slice)) => slice.clone(),
            GgufValue::Array(GgufArray::Int32(slice)) => slice
                .iter()
                .map(|&x| {
                    u32::try_from(x).with_context(|| {
                        format!("negative qwen35.rope.dimension_sections entry: {x}")
                    })
                })
                .collect::<Result<Vec<u32>>>()?,
            _ => bail!("qwen35.rope.dimension_sections must be a u32 or i32 array"),
        };
        ensure!(
            vals.len() == 4,
            "qwen35.rope.dimension_sections must have 4 elements, got {}",
            vals.len()
        );
        Ok([vals[0], vals[1], vals[2], vals[3]])
    }

    fn parse_recurrent_layers(
        &self,
        block_count: usize,
        full_attention_interval: usize,
    ) -> Result<Vec<bool>> {
        match self.get_kv("qwen35.attention.recurrent_layers") {
            Some(v) => Ok(v
                .as_bool_array()
                .context("qwen35.attention.recurrent_layers must be a bool array")?
                .to_vec()),
            None => Ok((0..block_count)
                .map(|i| !(i + 1).is_multiple_of(full_attention_interval))
                .collect()),
        }
    }

    fn require_str(&self, key: &str) -> Result<&str> {
        self.get_kv(key)
            .and_then(GgufValue::as_str)
            .with_context(|| format!("missing or non-string GGUF KV '{key}'"))
    }

    fn require_usize(&self, key: &str) -> Result<usize> {
        self.get_kv(key)
            .and_then(GgufValue::as_usize)
            .with_context(|| format!("missing or non-usize GGUF KV '{key}'"))
    }

    fn require_u32(&self, key: &str) -> Result<u32> {
        self.get_kv(key)
            .and_then(GgufValue::as_u32)
            .with_context(|| format!("missing or non-u32 GGUF KV '{key}'"))
    }

    fn require_f32(&self, key: &str) -> Result<f32> {
        self.get_kv(key)
            .and_then(GgufValue::as_f32)
            .with_context(|| format!("missing or non-f32 GGUF KV '{key}'"))
    }
}

/// Little-endian bounds-checked byte cursor for GGUF header parsing.
struct ByteCursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    const fn pos(&self) -> usize {
        self.pos
    }

    fn read_bytes(&mut self, len: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(len)
            .context("GGUF cursor offset overflow")?;
        let slice = self.data.get(self.pos..end).with_context(|| {
            format!(
                "unexpected EOF in GGUF header: needed {len} bytes at {}, file size {}",
                self.pos,
                self.data.len()
            )
        })?;
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_i8(&mut self) -> Result<i8> {
        Ok(i8::from_le_bytes([self.read_u8()?]))
    }

    fn read_u16(&mut self) -> Result<u16> {
        let b: [u8; 2] = self.read_bytes(2)?.try_into().context("short u16 read")?;
        Ok(u16::from_le_bytes(b))
    }

    fn read_i16(&mut self) -> Result<i16> {
        let b: [u8; 2] = self.read_bytes(2)?.try_into().context("short i16 read")?;
        Ok(i16::from_le_bytes(b))
    }

    fn read_u32(&mut self) -> Result<u32> {
        let b: [u8; 4] = self.read_bytes(4)?.try_into().context("short u32 read")?;
        Ok(u32::from_le_bytes(b))
    }

    fn read_i32(&mut self) -> Result<i32> {
        let b: [u8; 4] = self.read_bytes(4)?.try_into().context("short i32 read")?;
        Ok(i32::from_le_bytes(b))
    }

    fn read_u64(&mut self) -> Result<u64> {
        let b: [u8; 8] = self.read_bytes(8)?.try_into().context("short u64 read")?;
        Ok(u64::from_le_bytes(b))
    }

    fn read_i64(&mut self) -> Result<i64> {
        let b: [u8; 8] = self.read_bytes(8)?.try_into().context("short i64 read")?;
        Ok(i64::from_le_bytes(b))
    }

    fn read_f32(&mut self) -> Result<f32> {
        let b: [u8; 4] = self.read_bytes(4)?.try_into().context("short f32 read")?;
        Ok(f32::from_le_bytes(b))
    }

    fn read_f64(&mut self) -> Result<f64> {
        let b: [u8; 8] = self.read_bytes(8)?.try_into().context("short f64 read")?;
        Ok(f64::from_le_bytes(b))
    }

    fn read_bool(&mut self) -> Result<bool> {
        let raw = self.read_u8()?;
        match raw {
            0 => Ok(false),
            1 => Ok(true),
            other => bail!("invalid GGUF bool byte: {other}"),
        }
    }

    fn read_string(&mut self) -> Result<String> {
        let len_u64 = self.read_u64()?;
        let len = usize::try_from(len_u64).context("GGUF string length overflows usize")?;
        let raw = self.read_bytes(len)?;
        match std::str::from_utf8(raw) {
            Ok(s) => Ok(s.to_owned()),
            Err(_) => Ok(String::from_utf8_lossy(raw).into_owned()),
        }
    }
}

fn read_gguf_value(cursor: &mut ByteCursor<'_>, value_type: u32) -> Result<GgufValue> {
    match value_type {
        0 => Ok(GgufValue::Uint8(cursor.read_u8()?)),
        1 => Ok(GgufValue::Int8(cursor.read_i8()?)),
        2 => Ok(GgufValue::Uint16(cursor.read_u16()?)),
        3 => Ok(GgufValue::Int16(cursor.read_i16()?)),
        4 => Ok(GgufValue::Uint32(cursor.read_u32()?)),
        5 => Ok(GgufValue::Int32(cursor.read_i32()?)),
        6 => Ok(GgufValue::Float32(cursor.read_f32()?)),
        7 => Ok(GgufValue::Bool(cursor.read_bool()?)),
        8 => Ok(GgufValue::String(cursor.read_string()?)),
        9 => Ok(GgufValue::Array(read_gguf_array(cursor)?)),
        10 => Ok(GgufValue::Uint64(cursor.read_u64()?)),
        11 => Ok(GgufValue::Int64(cursor.read_i64()?)),
        12 => Ok(GgufValue::Float64(cursor.read_f64()?)),
        other => bail!("unknown GGUF value type discriminant: {other}"),
    }
}

fn read_gguf_array(cursor: &mut ByteCursor<'_>) -> Result<GgufArray> {
    let elem_type = cursor.read_u32()?;
    let count_u64 = cursor.read_u64()?;
    let count = usize::try_from(count_u64).context("GGUF array length overflows usize")?;

    match elem_type {
        0 => {
            let raw = cursor.read_bytes(count)?;
            Ok(GgufArray::Uint8(raw.to_vec()))
        }
        1 => {
            let raw = cursor.read_bytes(count)?;
            let mut out = Vec::with_capacity(count);
            for &b in raw {
                out.push(i8::from_le_bytes([b]));
            }
            Ok(GgufArray::Int8(out))
        }
        2 => {
            let mut out = Vec::with_capacity(count);
            for _ in 0..count {
                out.push(cursor.read_u16()?);
            }
            Ok(GgufArray::Uint16(out))
        }
        3 => {
            let mut out = Vec::with_capacity(count);
            for _ in 0..count {
                out.push(cursor.read_i16()?);
            }
            Ok(GgufArray::Int16(out))
        }
        4 => {
            let mut out = Vec::with_capacity(count);
            for _ in 0..count {
                out.push(cursor.read_u32()?);
            }
            Ok(GgufArray::Uint32(out))
        }
        5 => {
            let mut out = Vec::with_capacity(count);
            for _ in 0..count {
                out.push(cursor.read_i32()?);
            }
            Ok(GgufArray::Int32(out))
        }
        6 => {
            let mut out = Vec::with_capacity(count);
            for _ in 0..count {
                out.push(cursor.read_f32()?);
            }
            Ok(GgufArray::Float32(out))
        }
        7 => {
            let mut out = Vec::with_capacity(count);
            for _ in 0..count {
                out.push(cursor.read_bool()?);
            }
            Ok(GgufArray::Bool(out))
        }
        8 => {
            let mut out = Vec::with_capacity(count);
            for _ in 0..count {
                out.push(cursor.read_string()?);
            }
            Ok(GgufArray::String(out))
        }
        9 => {
            let mut out = Vec::with_capacity(count);
            for _ in 0..count {
                out.push(read_gguf_array(cursor)?);
            }
            Ok(GgufArray::Array(out))
        }
        10 => {
            let mut out = Vec::with_capacity(count);
            for _ in 0..count {
                out.push(cursor.read_u64()?);
            }
            Ok(GgufArray::Uint64(out))
        }
        11 => {
            let mut out = Vec::with_capacity(count);
            for _ in 0..count {
                out.push(cursor.read_i64()?);
            }
            Ok(GgufArray::Int64(out))
        }
        12 => {
            let mut out = Vec::with_capacity(count);
            for _ in 0..count {
                out.push(cursor.read_f64()?);
            }
            Ok(GgufArray::Float64(out))
        }
        other => bail!("unknown GGUF array element type discriminant: {other}"),
    }
}

fn read_tensor_info(cursor: &mut ByteCursor<'_>, idx: usize) -> Result<TensorInfo> {
    let name = cursor
        .read_string()
        .with_context(|| format!("failed to read tensor name #{idx}"))?;
    let n_dims_u32 = cursor
        .read_u32()
        .with_context(|| format!("failed to read n_dims for tensor '{name}'"))?;
    let n_dims = usize::try_from(n_dims_u32).context("tensor n_dims overflows usize")?;
    ensure!(
        (1..=4).contains(&n_dims),
        "tensor '{name}' has unsupported n_dims={n_dims}"
    );
    let mut dims = Vec::with_capacity(n_dims);
    for _ in 0..n_dims {
        dims.push(cursor.read_u64()?);
    }
    let raw_type = cursor.read_u32()?;
    let ggml_type = GgmlType::from_u32(raw_type)
        .with_context(|| format!("tensor '{name}' has unsupported GGML type {raw_type}"))?;
    let offset = cursor.read_u64()?;
    let byte_len = ggml_type
        .byte_size(&dims)
        .with_context(|| format!("invalid shape for tensor '{name}'"))?;
    Ok(TensorInfo {
        name,
        dims,
        ggml_type,
        offset,
        byte_len,
    })
}

fn validate_tensor_bounds(
    tensors: &[TensorInfo],
    data_offset: usize,
    file_len: usize,
) -> Result<()> {
    ensure!(
        data_offset <= file_len,
        "GGUF data section offset {data_offset} exceeds file length {file_len}"
    );
    for info in tensors {
        let rel_offset = usize::try_from(info.offset)
            .with_context(|| format!("tensor '{}' offset overflows usize", info.name))?;
        let start = data_offset
            .checked_add(rel_offset)
            .with_context(|| format!("tensor '{}' start offset overflow", info.name))?;
        let end = start
            .checked_add(info.byte_len)
            .with_context(|| format!("tensor '{}' end offset overflow", info.name))?;
        ensure!(
            end <= file_len,
            "tensor '{}' range {start}..{end} exceeds file length {file_len}",
            info.name
        );
    }
    Ok(())
}

fn align_up(offset: usize, alignment: usize) -> Result<usize> {
    let rem = offset % alignment;
    if rem == 0 {
        Ok(offset)
    } else {
        offset
            .checked_add(alignment - rem)
            .context("GGUF alignment offset overflow")
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::{GgmlType, GgufArray, GgufFile, GgufValue};

    const SPARK_MODEL_PATH: &str =
        "/home/slx-dgx/models/qwen38-blend/Qwen3.8-3.6-27B-blend-Q5_K_M.gguf";

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        let len = u64::try_from(s.len()).expect("len fits u64");
        buf.extend_from_slice(&len.to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn build_synthetic_gguf() -> (Vec<u8>, usize) {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3_u32.to_le_bytes());
        buf.extend_from_slice(&2_u64.to_le_bytes()); // 2 tensors
        buf.extend_from_slice(&14_u64.to_le_bytes()); // 14 KVs

        push_str(&mut buf, "k.u8");
        buf.extend_from_slice(&0_u32.to_le_bytes());
        buf.push(7);
        push_str(&mut buf, "k.i8");
        buf.extend_from_slice(&1_u32.to_le_bytes());
        buf.extend_from_slice(&(-5_i8).to_le_bytes());
        push_str(&mut buf, "k.u16");
        buf.extend_from_slice(&2_u32.to_le_bytes());
        buf.extend_from_slice(&1024_u16.to_le_bytes());
        push_str(&mut buf, "k.i16");
        buf.extend_from_slice(&3_u32.to_le_bytes());
        buf.extend_from_slice(&(-2048_i16).to_le_bytes());
        push_str(&mut buf, "general.alignment");
        buf.extend_from_slice(&4_u32.to_le_bytes());
        buf.extend_from_slice(&64_u32.to_le_bytes());
        push_str(&mut buf, "k.i32");
        buf.extend_from_slice(&5_u32.to_le_bytes());
        buf.extend_from_slice(&(-42_i32).to_le_bytes());
        push_str(&mut buf, "k.f32");
        buf.extend_from_slice(&6_u32.to_le_bytes());
        buf.extend_from_slice(&1.5_f32.to_le_bytes());
        push_str(&mut buf, "k.bool");
        buf.extend_from_slice(&7_u32.to_le_bytes());
        buf.push(1);
        push_str(&mut buf, "k.str");
        buf.extend_from_slice(&8_u32.to_le_bytes());
        push_str(&mut buf, "hello-gguf");
        push_str(&mut buf, "k.arr_u32");
        buf.extend_from_slice(&9_u32.to_le_bytes());
        buf.extend_from_slice(&4_u32.to_le_bytes());
        buf.extend_from_slice(&3_u64.to_le_bytes());
        for v in [11_u32, 11, 10] {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        push_str(&mut buf, "k.u64");
        buf.extend_from_slice(&10_u32.to_le_bytes());
        buf.extend_from_slice(&9_000_000_000_u64.to_le_bytes());
        push_str(&mut buf, "k.i64");
        buf.extend_from_slice(&11_u32.to_le_bytes());
        buf.extend_from_slice(&(-9_000_000_000_i64).to_le_bytes());
        push_str(&mut buf, "k.f64");
        buf.extend_from_slice(&12_u32.to_le_bytes());
        buf.extend_from_slice(&3.25_f64.to_le_bytes());
        push_str(&mut buf, "k.arr_str");
        buf.extend_from_slice(&9_u32.to_le_bytes());
        buf.extend_from_slice(&8_u32.to_le_bytes());
        buf.extend_from_slice(&2_u64.to_le_bytes());
        push_str(&mut buf, "a");
        push_str(&mut buf, "b");

        push_str(&mut buf, "t.norm");
        buf.extend_from_slice(&1_u32.to_le_bytes());
        buf.extend_from_slice(&4_u64.to_le_bytes());
        buf.extend_from_slice(&GgmlType::F32.as_u32().to_le_bytes());
        buf.extend_from_slice(&0_u64.to_le_bytes());

        push_str(&mut buf, "t.q5k");
        buf.extend_from_slice(&2_u32.to_le_bytes());
        buf.extend_from_slice(&256_u64.to_le_bytes());
        buf.extend_from_slice(&2_u64.to_le_bytes());
        buf.extend_from_slice(&GgmlType::Q5_K.as_u32().to_le_bytes());
        buf.extend_from_slice(&64_u64.to_le_bytes());

        while !buf.len().is_multiple_of(64) {
            buf.push(0);
        }
        let data_start = buf.len();
        for f in [1.0_f32, 2.0, 3.0, 4.0] {
            buf.extend_from_slice(&f.to_le_bytes());
        }
        buf.resize(data_start + 64 + 352, 0xAB);
        (buf, data_start)
    }

    #[test]
    fn parses_synthetic_gguf_all_value_types_and_alignment() {
        let (buf, data_start) = build_synthetic_gguf();

        let gguf = GgufFile::from_bytes(buf).expect("synthetic GGUF parses");
        assert_eq!(gguf.version(), 3, "version must be 3");
        assert_eq!(gguf.alignment(), 64, "alignment must respect general.alignment");
        assert_eq!(gguf.data_offset(), data_start, "data offset must align to 64");
        assert_eq!(gguf.kv_count(), 14, "expected 14 KV entries");
        assert_eq!(gguf.tensor_count(), 2, "expected 2 tensors");

        assert_eq!(gguf.get_kv("k.u8"), Some(&GgufValue::Uint8(7)), "u8 mismatch");
        assert_eq!(gguf.get_kv("k.i8"), Some(&GgufValue::Int8(-5)), "i8 mismatch");
        assert_eq!(gguf.get_kv("k.u16"), Some(&GgufValue::Uint16(1024)), "u16 mismatch");
        assert_eq!(gguf.get_kv("k.i16"), Some(&GgufValue::Int16(-2048)), "i16 mismatch");
        assert_eq!(gguf.get_kv("k.i32"), Some(&GgufValue::Int32(-42)), "i32 mismatch");
        assert_eq!(gguf.get_kv("k.f32"), Some(&GgufValue::Float32(1.5)), "f32 mismatch");
        assert_eq!(gguf.get_kv("k.bool"), Some(&GgufValue::Bool(true)), "bool mismatch");
        assert_eq!(
            gguf.get_kv("k.str").and_then(GgufValue::as_str),
            Some("hello-gguf"),
            "str mismatch"
        );
        assert_eq!(
            gguf.get_kv("k.arr_u32"),
            Some(&GgufValue::Array(GgufArray::Uint32(vec![11, 11, 10]))),
            "u32 array mismatch"
        );
        assert_eq!(
            gguf.get_kv("k.u64"),
            Some(&GgufValue::Uint64(9_000_000_000)),
            "u64 mismatch"
        );
        assert_eq!(
            gguf.get_kv("k.i64"),
            Some(&GgufValue::Int64(-9_000_000_000)),
            "i64 mismatch"
        );
        assert_eq!(gguf.get_kv("k.f64"), Some(&GgufValue::Float64(3.25)), "f64 mismatch");

        let stats = gguf.inspect_f32_tensor("t.norm").expect("inspect f32");
        assert_eq!(stats.count, 4, "count mismatch");
        assert_eq!(stats.first8, vec![1.0, 2.0, 3.0, 4.0], "first8 mismatch");
        assert!((stats.mean - 2.5).abs() < 1e-12, "mean mismatch");

        let q5k = gguf.tensor("t.q5k").expect("q5k view");
        assert_eq!(q5k.info.ggml_type, GgmlType::Q5_K, "type mismatch");
        assert_eq!(q5k.data.len(), 352, "Q5_K byte len mismatch");
        assert!(q5k.data.iter().all(|&b| b == 0xAB), "Q5_K bytes mismatch");
    }

    #[test]
    fn ggml_type_byte_sizes_match_spec() {
        assert_eq!(GgmlType::F32.byte_size(&[5120]).expect("f32"), 20_480, "F32 size");
        assert_eq!(GgmlType::F16.byte_size(&[5120]).expect("f16"), 10_240, "F16 size");
        assert_eq!(GgmlType::BF16.byte_size(&[5120]).expect("bf16"), 10_240, "BF16 size");
        assert_eq!(GgmlType::Q8_0.byte_size(&[256, 2]).expect("q8_0"), 544, "Q8_0 size");
        assert_eq!(GgmlType::Q4_K.byte_size(&[5120, 1024]).expect("q4_k"), 2_949_120, "Q4_K size");
        assert_eq!(GgmlType::Q5_K.byte_size(&[5120, 17408]).expect("q5_k"), 61_276_160, "Q5_K size");
        assert_eq!(GgmlType::Q6_K.byte_size(&[5120, 248_320]).expect("q6_k"), 1_042_944_000, "Q6_K size");
    }

    #[test]
    fn spark_qwen35_gguf_loads_and_verifies_norm_offsets() {
        if !Path::new(SPARK_MODEL_PATH).exists() {
            return;
        }
        let gguf = GgufFile::open(SPARK_MODEL_PATH).expect("open real Qwen3.5 GGUF");
        assert_eq!(gguf.version(), 3, "GGUF v3 expected");
        assert_eq!(gguf.tensor_count(), 866, "expected 866 tensors");
        assert_eq!(gguf.kv_count(), 49, "expected 49 KV pairs");
        assert_eq!(gguf.alignment(), 32, "expected 32B alignment");

        let cfg = gguf.qwen35_config().expect("parse Qwen35Config");
        assert_eq!(cfg.architecture, "qwen35", "arch");
        assert_eq!(cfg.block_count, 65, "block_count");
        assert_eq!(cfg.trunk_layer_count, 64, "trunk layers");
        assert_eq!(cfg.nextn_predict_layers, 1, "mtp layers");
        assert_eq!(cfg.context_length, 262_144, "context_length");
        assert_eq!(cfg.embedding_length, 5120, "embedding_length");
        assert_eq!(cfg.feed_forward_length, 17_408, "feed_forward_length");
        assert_eq!(cfg.head_count, 24, "head_count");
        assert_eq!(cfg.head_count_kv, 4, "head_count_kv");
        assert_eq!(cfg.key_length, 256, "key_length");
        assert_eq!(cfg.value_length, 256, "value_length");
        assert_eq!(cfg.rope_dimension_count, 64, "rope_dimension_count");
        assert_eq!(cfg.rope_dimension_sections, [11, 11, 10, 0], "rope sections");
        assert_eq!(cfg.full_attention_interval, 4, "full_attention_interval");
        assert_eq!(cfg.ssm_conv_kernel, 4, "ssm_conv_kernel");
        assert_eq!(cfg.ssm_state_size, 128, "ssm_state_size");
        assert_eq!(cfg.ssm_group_count, 16, "ssm_group_count");
        assert_eq!(cfg.ssm_time_step_rank, 48, "ssm_time_step_rank");
        assert_eq!(cfg.ssm_inner_size, 6144, "ssm_inner_size");
        assert_eq!(cfg.vocab_size, 248_320, "vocab_size");
        assert_eq!(cfg.bos_token_id, 248_044, "bos_token_id");
        assert_eq!(cfg.eos_token_id, 248_046, "eos_token_id");
        assert!(!cfg.add_bos_token, "add_bos_token must be false");

        assert!(!cfg.is_full_attention_layer(0), "layer 0 is DeltaNet");
        assert!(cfg.is_full_attention_layer(3), "layer 3 is Full GQA");

        let blk0_norm = gguf
            .inspect_f32_tensor("blk.0.attn_norm.weight")
            .expect("inspect blk.0.attn_norm.weight");
        assert_eq!(blk0_norm.dims, vec![5120], "blk.0.attn_norm dims");
        assert!(
            (blk0_norm.mean - 0.971_398).abs() < 1e-4,
            "blk.0.attn_norm.weight mean should confirm +1.0 offset is baked in (~0.9714), got {}",
            blk0_norm.mean
        );

        let blk3_q_norm = gguf
            .inspect_f32_tensor("blk.3.attn_q_norm.weight")
            .expect("inspect blk.3.attn_q_norm.weight");
        assert_eq!(blk3_q_norm.dims, vec![256], "blk.3.attn_q_norm dims");
        assert!(
            (blk3_q_norm.mean - 1.226_014).abs() < 1e-4,
            "blk.3.attn_q_norm.weight mean should confirm +1.0 offset is baked in (~1.2260), got {}",
            blk3_q_norm.mean
        );

        let embd = gguf.tensor("token_embd.weight").expect("token_embd");
        assert_eq!(embd.info.ggml_type, GgmlType::Q5_K, "token_embd is Q5_K");
        assert_eq!(embd.info.dims, vec![5120, 248_320], "token_embd dims");

        let out = gguf.tensor("output.weight").expect("output.weight");
        assert_eq!(out.info.ggml_type, GgmlType::Q6_K, "output.weight is Q6_K");
        assert_eq!(out.info.dims, vec![5120, 248_320], "output.weight dims");
    }
}
