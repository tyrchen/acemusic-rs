//! Direct-`pread` `.safetensors` loader targeting unified-memory [`MetalBuffer`] allocations,
//! plus group-32 INT8/INT4 linear quantization (`clade:DES-438`).
// Direct `File::read_at` (`pread`) runs during model load / `spawn_blocking` for zero-copy GPU I/O.
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

use std::{
    collections::{BTreeMap, HashMap},
    fs::File,
    io::Read as _,
    os::unix::fs::FileExt as _,
    path::{Path, PathBuf},
};

use ace_music_rs_core::WeightPrecision;
use half::{bf16, f16};
use serde::{Deserialize, Serialize};

use crate::{
    MetalError, MetalResult,
    context::{MetalBuffer, MetalContext, MetalResidencySet},
};

/// Maximum safetensors JSON header size accepted (64 MiB) to guard against malformed inputs.
const MAX_HEADER_BYTES: usize = 64 * 1024 * 1024;
/// Fixed quantization group size matching upstream `ACE-Music-V1-Flash` checkpoints.
pub const QUANT_GROUP_SIZE: usize = 32;

#[derive(Debug, Clone, Deserialize)]
struct RawTensorEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

/// Metadata for a tensor stored inside one of the opened `.safetensors` files.
#[derive(Debug, Clone)]
pub struct TensorInfo {
    file_idx: usize,
    /// Safetensors dtype tag (e.g. `"BF16"`, `"F16"`, `"F32"`, `"I32"`, `"U8"`).
    pub dtype: String,
    /// Tensor dimensions.
    pub shape: Vec<usize>,
    abs_offset: u64,
    /// Raw byte length of the tensor payload.
    pub byte_len: usize,
}

/// High-level summary of an opened `.safetensors` checkpoint.
#[derive(Debug, Clone, Serialize)]
pub struct CheckpointSummary {
    /// Total tensor count (excluding `__metadata__`).
    pub total_tensors: usize,
    /// Total tensor payload size in bytes.
    pub total_bytes: u64,
    /// Breakdown of `(dtype -> (tensor_count, total_bytes))`.
    pub dtype_breakdown: BTreeMap<String, (usize, u64)>,
    /// Top-level `__metadata__` keys present in the header.
    pub metadata_keys: Vec<String>,
}

/// Loaded GPU linear layer weight supporting dense BF16, group-32 symmetric INT8, and group-32
/// affine INT4.
#[derive(Debug)]
#[non_exhaustive]
pub enum LinearWeight {
    /// Unquantized BF16 weight `[out_features, in_features]` + optional BF16 bias `[out_features]`.
    Bf16 {
        /// Weight matrix `[N, K]` in BF16.
        weight: MetalBuffer,
        /// Optional bias `[N]` in BF16.
        bias: Option<MetalBuffer>,
        /// Input features (`K`).
        in_features: usize,
        /// Output features (`N`).
        out_features: usize,
    },
    /// Group-32 symmetric INT8 weight `[N, K]` + BF16 `scales[N, K/32]`.
    Int8G32 {
        /// Signed INT8 weight matrix `[N, K]`.
        weight: MetalBuffer,
        /// Per-group BF16 scales `[N, K/32]`.
        scales: MetalBuffer,
        /// Optional bias `[N]` in BF16.
        bias: Option<MetalBuffer>,
        /// Input features (`K`, multiple of 32).
        in_features: usize,
        /// Output features (`N`).
        out_features: usize,
    },
    /// Group-32 affine INT4 weight: `packed[N, K/8]: u32` (8 unsigned nibbles LSB-first),
    /// `scales[N, K/32]: bf16`, `q_biases[N, K/32]: bf16` (`w = q * scale + q_bias`).
    Int4G32 {
        /// Packed 4-bit weights `[N, K/8]` in `u32`.
        packed: MetalBuffer,
        /// Per-group BF16 scales `[N, K/32]`.
        scales: MetalBuffer,
        /// Per-group BF16 affine offsets `[N, K/32]`.
        q_biases: MetalBuffer,
        /// Optional bias `[N]` in BF16.
        bias: Option<MetalBuffer>,
        /// Input features (`K`, multiple of 32).
        in_features: usize,
        /// Output features (`N`).
        out_features: usize,
    },
}

impl LinearWeight {
    /// Input feature dimension (`K`).
    #[must_use]
    pub const fn in_features(&self) -> usize {
        match self {
            Self::Bf16 { in_features, .. }
            | Self::Int8G32 { in_features, .. }
            | Self::Int4G32 { in_features, .. } => *in_features,
        }
    }

    /// Output feature dimension (`N`).
    #[must_use]
    pub const fn out_features(&self) -> usize {
        match self {
            Self::Bf16 { out_features, .. }
            | Self::Int8G32 { out_features, .. }
            | Self::Int4G32 { out_features, .. } => *out_features,
        }
    }

    /// Total GPU bytes occupied by this linear layer.
    #[must_use]
    pub const fn byte_len(&self) -> usize {
        match self {
            Self::Bf16 { weight, bias, .. } => {
                weight.byte_len()
                    + match bias {
                        Some(b) => b.byte_len(),
                        None => 0,
                    }
            }
            Self::Int8G32 {
                weight,
                scales,
                bias,
                ..
            } => {
                weight.byte_len()
                    + scales.byte_len()
                    + match bias {
                        Some(b) => b.byte_len(),
                        None => 0,
                    }
            }
            Self::Int4G32 {
                packed,
                scales,
                q_biases,
                bias,
                ..
            } => {
                packed.byte_len()
                    + scales.byte_len()
                    + q_biases.byte_len()
                    + match bias {
                        Some(b) => b.byte_len(),
                        None => 0,
                    }
            }
        }
    }

    /// Registers all GPU buffers belonging to this linear layer into a [`MetalResidencySet`].
    pub fn add_to_residency(&self, residency: &mut MetalResidencySet) {
        match self {
            Self::Bf16 { weight, bias, .. } => {
                residency.add_buffer(weight);
                if let Some(b) = bias {
                    residency.add_buffer(b);
                }
            }
            Self::Int8G32 {
                weight,
                scales,
                bias,
                ..
            } => {
                residency.add_buffer(weight);
                residency.add_buffer(scales);
                if let Some(b) = bias {
                    residency.add_buffer(b);
                }
            }
            Self::Int4G32 {
                packed,
                scales,
                q_biases,
                bias,
                ..
            } => {
                residency.add_buffer(packed);
                residency.add_buffer(scales);
                residency.add_buffer(q_biases);
                if let Some(b) = bias {
                    residency.add_buffer(b);
                }
            }
        }
    }
}

/// Direct-`pread` reader over one or more `.safetensors` shard files.
#[derive(Debug)]
pub struct SafetensorsReader {
    files: Vec<(PathBuf, File)>,
    tensors: HashMap<String, TensorInfo>,
    metadata_keys: Vec<String>,
}

impl SafetensorsReader {
    /// Opens a single `.safetensors` file and parses its header index.
    ///
    /// # Errors
    /// Returns [`MetalError::Io`] or [`MetalError::Safetensors`].
    pub fn open(path: &Path) -> MetalResult<Self> {
        Self::open_sharded(&[path.to_path_buf()])
    }

    /// Opens one or more `.safetensors` shard files and builds a unified tensor index.
    ///
    /// # Errors
    /// Returns [`MetalError::Io`] or [`MetalError::Safetensors`].
    pub fn open_sharded(paths: &[PathBuf]) -> MetalResult<Self> {
        if paths.is_empty() {
            return Err(MetalError::Safetensors(
                "at least one safetensors path is required".to_owned(),
            ));
        }

        let mut files = Vec::with_capacity(paths.len());
        let mut tensors = HashMap::new();
        let mut metadata_keys = Vec::new();

        for (file_idx, path) in paths.iter().enumerate() {
            let file = parse_shard_file(file_idx, path, &mut tensors, &mut metadata_keys)?;
            files.push((path.clone(), file));
        }

        metadata_keys.sort();
        metadata_keys.dedup();
        Ok(Self {
            files,
            tensors,
            metadata_keys,
        })
    }

    /// Returns metadata for tensor `name`, if present.
    #[must_use]
    pub fn info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.get(name)
    }

    /// Whether tensor `name` exists in the checkpoint.
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// Produces a summary of tensor counts, dtypes, and payload sizes.
    #[must_use]
    pub fn summary(&self) -> CheckpointSummary {
        let mut dtype_breakdown: BTreeMap<String, (usize, u64)> = BTreeMap::new();
        let mut total_bytes = 0u64;
        for info in self.tensors.values() {
            let b = u64::try_from(info.byte_len).unwrap_or(u64::MAX);
            total_bytes = total_bytes.saturating_add(b);
            let entry = dtype_breakdown.entry(info.dtype.clone()).or_insert((0, 0));
            entry.0 += 1;
            entry.1 = entry.1.saturating_add(b);
        }
        CheckpointSummary {
            total_tensors: self.tensors.len(),
            total_bytes,
            dtype_breakdown,
            metadata_keys: self.metadata_keys.clone(),
        }
    }

    /// Directly `pread`s tensor `name` into a newly allocated unified-memory [`MetalBuffer`].
    ///
    /// # Errors
    /// Returns [`MetalError::Safetensors`] if missing or [`MetalError::Io`] on read failure.
    pub fn load_buffer(&self, ctx: &MetalContext, name: &str) -> MetalResult<MetalBuffer> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| MetalError::Safetensors(format!("missing tensor '{name}'")))?;
        let mut buf = ctx.alloc_buffer(info.byte_len)?;
        if info.byte_len > 0 {
            let (path, file) = self
                .files
                .get(info.file_idx)
                .ok_or_else(|| MetalError::Safetensors("invalid shard index".to_owned()))?;
            let dst = buf.as_mut_bytes().get_mut(..info.byte_len).ok_or_else(|| {
                MetalError::Shape("buffer shorter than tensor payload".to_owned())
            })?;
            pread_exact(file, path, dst, info.abs_offset)?;
        }
        Ok(buf)
    }

    /// Reads raw bytes of tensor `name` into host memory (useful for small vectors or
    /// quantization).
    ///
    /// # Errors
    /// Returns [`MetalError::Safetensors`] or [`MetalError::Io`].
    pub fn read_raw_bytes(&self, name: &str) -> MetalResult<Vec<u8>> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| MetalError::Safetensors(format!("missing tensor '{name}'")))?;
        let mut out = vec![0u8; info.byte_len];
        if info.byte_len > 0 {
            let (path, file) = self
                .files
                .get(info.file_idx)
                .ok_or_else(|| MetalError::Safetensors("invalid shard index".to_owned()))?;
            pread_exact(file, path, &mut out, info.abs_offset)?;
        }
        Ok(out)
    }

    /// Loads a 2D BF16 linear layer `[out_features, in_features]` into [`LinearWeight`], applying
    /// on-load group-32 quantization when `precision` is [`WeightPrecision::Int8`] or
    /// [`WeightPrecision::Int4`].
    ///
    /// # Errors
    /// Returns [`MetalError`] on shape, dtype, or I/O mismatch.
    pub fn load_bf16_linear(
        &self,
        ctx: &MetalContext,
        weight_name: &str,
        bias_name: Option<&str>,
        precision: WeightPrecision,
    ) -> MetalResult<LinearWeight> {
        let info = self
            .tensors
            .get(weight_name)
            .ok_or_else(|| MetalError::Safetensors(format!("missing tensor '{weight_name}'")))?;
        if info.dtype != "BF16" {
            return Err(MetalError::Safetensors(format!(
                "expected BF16 for '{weight_name}', got '{}'",
                info.dtype
            )));
        }
        let &[out_features, in_features] = info.shape.as_slice() else {
            return Err(MetalError::Shape(format!(
                "expected 2D matrix for '{weight_name}', got {:?}",
                info.shape
            )));
        };

        let bias = match bias_name {
            Some(bname) if self.contains(bname) => {
                let binfo = self
                    .tensors
                    .get(bname)
                    .ok_or_else(|| MetalError::Safetensors(format!("missing bias '{bname}'")))?;
                if binfo.dtype != "BF16" {
                    return Err(MetalError::Safetensors(format!(
                        "expected BF16 bias '{bname}', got '{}'",
                        binfo.dtype
                    )));
                }
                if binfo.shape.as_slice() != [out_features] || binfo.byte_len != out_features * 2 {
                    return Err(MetalError::Shape(format!(
                        "bias '{bname}' shape {:?} ({}B) != [{out_features}] ({}B)",
                        binfo.shape,
                        binfo.byte_len,
                        out_features * 2
                    )));
                }
                Some(self.load_buffer(ctx, bname)?)
            }
            _ => None,
        };

        match precision {
            WeightPrecision::Bf16 => {
                let weight = self.load_buffer(ctx, weight_name)?;
                Ok(LinearWeight::Bf16 {
                    weight,
                    bias,
                    in_features,
                    out_features,
                })
            }
            WeightPrecision::Int8 => {
                let raw = self.read_raw_bytes(weight_name)?;
                let bf16_vals = bytes_to_bf16_vec(&raw)?;
                quantize_bf16_to_int8_g32(ctx, &bf16_vals, out_features, in_features, bias)
            }
            WeightPrecision::Int4 => {
                let raw = self.read_raw_bytes(weight_name)?;
                let bf16_vals = bytes_to_bf16_vec(&raw)?;
                quantize_bf16_to_int4_g32(ctx, &bf16_vals, out_features, in_features, bias)
            }
        }
    }

    /// Reads tensor `name` into a host `Vec<f32>`, converting from `F32`, `BF16`, or `F16`.
    ///
    /// # Errors
    /// Returns [`MetalError`] if the tensor is missing or has an unsupported float dtype.
    pub fn load_f32_vec(&self, name: &str) -> MetalResult<Vec<f32>> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| MetalError::Safetensors(format!("missing tensor '{name}'")))?;
        let raw = self.read_raw_bytes(name)?;
        match info.dtype.as_str() {
            "F32" => {
                let (chunks, rem) = raw.as_chunks::<4>();
                if !rem.is_empty() {
                    return Err(MetalError::Safetensors(format!(
                        "F32 tensor '{name}' byte length not divisible by 4"
                    )));
                }
                Ok(chunks.iter().copied().map(f32::from_le_bytes).collect())
            }
            "BF16" => {
                let vals = bytes_to_bf16_vec(&raw)?;
                Ok(vals.into_iter().map(bf16::to_f32).collect())
            }
            "F16" => {
                let (chunks, rem) = raw.as_chunks::<2>();
                if !rem.is_empty() {
                    return Err(MetalError::Safetensors(format!(
                        "F16 tensor '{name}' byte length not divisible by 2"
                    )));
                }
                Ok(chunks
                    .iter()
                    .copied()
                    .map(|b| f16::from_le_bytes(b).to_f32())
                    .collect())
            }
            other => Err(MetalError::Safetensors(format!(
                "expected float tensor for '{name}', got '{other}'"
            ))),
        }
    }

    /// Loads tensor `name` into a unified-memory `f32` [`MetalBuffer`].
    ///
    /// # Errors
    /// Returns [`MetalError`] on missing tensor, unsupported dtype, or allocation failure.
    pub fn load_f32_buffer(&self, ctx: &MetalContext, name: &str) -> MetalResult<MetalBuffer> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| MetalError::Safetensors(format!("missing tensor '{name}'")))?;
        if info.dtype == "F32" {
            return self.load_buffer(ctx, name);
        }
        let vals = self.load_f32_vec(name)?;
        ctx.buffer_from_slice(&vals)
    }

    /// Loads tensor `name` into a unified-memory `bf16` [`MetalBuffer`].
    ///
    /// # Errors
    /// Returns [`MetalError`] on missing tensor, unsupported dtype, or allocation failure.
    pub fn load_bf16_buffer(&self, ctx: &MetalContext, name: &str) -> MetalResult<MetalBuffer> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| MetalError::Safetensors(format!("missing tensor '{name}'")))?;
        if info.dtype == "BF16" {
            return self.load_buffer(ctx, name);
        }
        let vals: Vec<bf16> = self
            .load_f32_vec(name)?
            .into_iter()
            .map(bf16::from_f32)
            .collect();
        ctx.buffer_from_slice(&vals)
    }

    /// Loads tensor `name` into a unified-memory `f16` [`MetalBuffer`].
    ///
    /// # Errors
    /// Returns [`MetalError`] on missing tensor, unsupported dtype, or allocation failure.
    pub fn load_f16_buffer(&self, ctx: &MetalContext, name: &str) -> MetalResult<MetalBuffer> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| MetalError::Safetensors(format!("missing tensor '{name}'")))?;
        if info.dtype == "F16" {
            return self.load_buffer(ctx, name);
        }
        let vals: Vec<f16> = self
            .load_f32_vec(name)?
            .into_iter()
            .map(f16::from_f32)
            .collect();
        ctx.buffer_from_slice(&vals)
    }

    /// Loads a 2D `[out, in]` or 1x1-conv `[out, in, 1]` (or transposed `[in, out, 1]`) linear
    /// weight into [`LinearWeight`], supporting `BF16`, `F16`, or `F32` source tensors and optional
    /// group-32 INT8/INT4 quantization.
    ///
    /// # Errors
    /// Returns [`MetalError`] on missing tensor, shape mismatch, or I/O failure.
    pub fn load_linear_flex(
        &self,
        ctx: &MetalContext,
        weight_name: &str,
        bias_name: Option<&str>,
        transpose_2d: bool,
        precision: WeightPrecision,
    ) -> MetalResult<LinearWeight> {
        let info = self
            .tensors
            .get(weight_name)
            .ok_or_else(|| MetalError::Safetensors(format!("missing tensor '{weight_name}'")))?;
        let (raw_rows, raw_cols) = match info.shape.as_slice() {
            &[r, c] | &[r, c, 1] => (r, c),
            other => {
                return Err(MetalError::Shape(format!(
                    "expected 2D or [R, C, 1] tensor for '{weight_name}', got {other:?}"
                )));
            }
        };
        let (out_features, in_features) = if transpose_2d {
            (raw_cols, raw_rows)
        } else {
            (raw_rows, raw_cols)
        };

        // Fast path: non-transposed BF16 2D matrix directly uses `load_bf16_linear`.
        if !transpose_2d && info.dtype == "BF16" && info.shape.len() == 2 {
            return self.load_bf16_linear(ctx, weight_name, bias_name, precision);
        }

        let bias = match bias_name {
            Some(bname) if self.contains(bname) => {
                let binfo = self
                    .tensors
                    .get(bname)
                    .ok_or_else(|| MetalError::Safetensors(format!("missing bias '{bname}'")))?;
                if binfo.shape.as_slice() != [out_features] {
                    return Err(MetalError::Shape(format!(
                        "bias '{bname}' shape {:?} != [{out_features}]",
                        binfo.shape
                    )));
                }
                Some(self.load_bf16_buffer(ctx, bname)?)
            }
            _ => None,
        };

        let vals_f32 = self.load_f32_vec(weight_name)?;
        let mut bf16_vals = Vec::with_capacity(out_features.saturating_mul(in_features));
        if transpose_2d {
            for r in 0..out_features {
                for c in 0..in_features {
                    let v = vals_f32
                        .get(c.saturating_mul(out_features).saturating_add(r))
                        .copied()
                        .unwrap_or(0.0);
                    bf16_vals.push(bf16::from_f32(v));
                }
            }
        } else {
            bf16_vals.extend(vals_f32.into_iter().map(bf16::from_f32));
        }

        match precision {
            WeightPrecision::Bf16 => {
                let weight = ctx.buffer_from_slice(&bf16_vals)?;
                Ok(LinearWeight::Bf16 {
                    weight,
                    bias,
                    in_features,
                    out_features,
                })
            }
            WeightPrecision::Int8 => {
                quantize_bf16_to_int8_g32(ctx, &bf16_vals, out_features, in_features, bias)
            }
            WeightPrecision::Int4 => {
                quantize_bf16_to_int4_g32(ctx, &bf16_vals, out_features, in_features, bias)
            }
        }
    }
}

fn parse_shard_file(
    file_idx: usize,
    path: &Path,
    tensors: &mut HashMap<String, TensorInfo>,
    metadata_keys: &mut Vec<String>,
) -> MetalResult<File> {
    let mut file = File::open(path).map_err(|source| MetalError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let file_len = file
        .metadata()
        .map_err(|source| MetalError::Io {
            path: path.to_path_buf(),
            source,
        })?
        .len();

    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)
        .map_err(|source| MetalError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    let header_len_u64 = u64::from_le_bytes(len_buf);
    let header_len = usize::try_from(header_len_u64)
        .map_err(|_| MetalError::Safetensors(format!("invalid header length {header_len_u64}")))?;
    if header_len == 0 || header_len > MAX_HEADER_BYTES {
        return Err(MetalError::Safetensors(format!(
            "header length {header_len} exceeds limit {MAX_HEADER_BYTES}"
        )));
    }
    let data_start = 8u64
        .checked_add(header_len_u64)
        .ok_or_else(|| MetalError::Safetensors("header data offset overflow".to_owned()))?;
    if data_start > file_len {
        return Err(MetalError::Safetensors(format!(
            "truncated safetensors header in '{}'",
            path.display()
        )));
    }

    let mut header_bytes = vec![0u8; header_len];
    file.read_exact(&mut header_bytes)
        .map_err(|source| MetalError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    let raw_map: HashMap<String, serde_json::Value> = serde_json::from_slice(&header_bytes)
        .map_err(|e| {
            MetalError::Safetensors(format!("invalid JSON header in '{}': {e}", path.display()))
        })?;

    for (key, value) in raw_map {
        if key == "__metadata__" {
            if let Some(obj) = value.as_object() {
                metadata_keys.extend(obj.keys().cloned());
            }
            continue;
        }
        let info = parse_tensor_entry(file_idx, &key, value, data_start, file_len)?;
        tensors.insert(key, info);
    }

    Ok(file)
}

fn parse_tensor_entry(
    file_idx: usize,
    key: &str,
    value: serde_json::Value,
    data_start: u64,
    file_len: u64,
) -> MetalResult<TensorInfo> {
    let entry: RawTensorEntry = serde_json::from_value(value)
        .map_err(|e| MetalError::Safetensors(format!("invalid entry '{key}': {e}")))?;
    let [start, end] = entry.data_offsets;
    if end < start {
        return Err(MetalError::Safetensors(format!(
            "invalid data_offsets [{start}, {end}] for '{key}'"
        )));
    }
    let byte_len = end - start;
    if let Some(elem_bytes) = dtype_element_bytes(&entry.dtype) {
        let expected_elems = entry
            .shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| {
                MetalError::Safetensors(format!("shape element overflow for '{key}'"))
            })?;
        let expected_bytes = expected_elems.checked_mul(elem_bytes).ok_or_else(|| {
            MetalError::Safetensors(format!("shape byte size overflow for '{key}'"))
        })?;
        if expected_bytes != byte_len {
            return Err(MetalError::Safetensors(format!(
                "tensor '{key}' byte_len {byte_len} != shape {:?} * {elem_bytes} \
                 ({expected_bytes})",
                entry.shape
            )));
        }
    }
    let abs_offset = data_start
        .checked_add(u64::try_from(start).unwrap_or(u64::MAX))
        .ok_or_else(|| MetalError::Safetensors(format!("offset overflow for '{key}'")))?;
    let abs_end = abs_offset
        .checked_add(u64::try_from(byte_len).unwrap_or(u64::MAX))
        .ok_or_else(|| MetalError::Safetensors(format!("end overflow for '{key}'")))?;
    if abs_end > file_len {
        return Err(MetalError::Safetensors(format!(
            "tensor '{key}' exceeds file length ({abs_end} > {file_len})"
        )));
    }
    Ok(TensorInfo {
        file_idx,
        dtype: entry.dtype,
        shape: entry.shape,
        abs_offset,
        byte_len,
    })
}

fn dtype_element_bytes(dtype: &str) -> Option<usize> {
    match dtype {
        "F64" | "I64" | "U64" => Some(8),
        "F32" | "I32" | "U32" => Some(4),
        "F16" | "BF16" | "I16" | "U16" => Some(2),
        "I8" | "U8" | "F8_E4M3" | "F8_E5M2" | "BOOL" => Some(1),
        _ => None,
    }
}

fn pread_exact(file: &File, path: &Path, mut buf: &mut [u8], mut offset: u64) -> MetalResult<()> {
    while !buf.is_empty() {
        let n = match file.read_at(buf, offset) {
            Ok(n) => n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(source) => {
                return Err(MetalError::Io {
                    path: path.to_path_buf(),
                    source,
                });
            }
        };
        if n == 0 {
            return Err(MetalError::Safetensors(format!(
                "unexpected EOF reading '{}' at offset {offset}",
                path.display()
            )));
        }
        let Some(rest) = buf.get_mut(n..) else {
            return Err(MetalError::Safetensors(
                "pread returned byte count exceeding buffer".to_owned(),
            ));
        };
        buf = rest;
        offset = offset.saturating_add(u64::try_from(n).unwrap_or(u64::MAX));
    }
    Ok(())
}

fn bytes_to_bf16_vec(bytes: &[u8]) -> MetalResult<Vec<bf16>> {
    let (chunks, rem) = bytes.as_chunks::<2>();
    if !rem.is_empty() {
        return Err(MetalError::Safetensors(
            "BF16 tensor byte length must be even".to_owned(),
        ));
    }
    Ok(chunks.iter().copied().map(bf16::from_le_bytes).collect())
}

/// Quantizes a row-major BF16 weight matrix `[out_features, in_features]` into group-32 symmetric
/// INT8 (`LinearWeight::Int8G32`).
///
/// # Errors
/// Returns [`MetalError::Shape`] if `in_features` is not a multiple of 32 or slice length
/// mismatches.
pub fn quantize_bf16_to_int8_g32(
    ctx: &MetalContext,
    weights: &[bf16],
    out_features: usize,
    in_features: usize,
    bias: Option<MetalBuffer>,
) -> MetalResult<LinearWeight> {
    if !in_features.is_multiple_of(QUANT_GROUP_SIZE) {
        return Err(MetalError::Shape(format!(
            "in_features={in_features} must be a multiple of {QUANT_GROUP_SIZE}"
        )));
    }
    if weights.len() != out_features.saturating_mul(in_features) {
        return Err(MetalError::Shape(format!(
            "weight len {} != {out_features} * {in_features}",
            weights.len()
        )));
    }

    if let Some(ref b) = bias
        && b.byte_len() < out_features.saturating_mul(2)
    {
        return Err(MetalError::Shape(format!(
            "bias buffer too small: {}B < {}B",
            b.byte_len(),
            out_features.saturating_mul(2)
        )));
    }
    let (groups, rem) = weights.as_chunks::<QUANT_GROUP_SIZE>();
    if !rem.is_empty() {
        return Err(MetalError::Shape(
            "weight buffer not aligned to QUANT_GROUP_SIZE".to_owned(),
        ));
    }

    let mut q_weights = Vec::with_capacity(weights.len());
    let mut scales = Vec::with_capacity(groups.len());

    for group in groups {
        let mut max_abs = 0.0f32;
        for &v in group {
            let f = v.to_f32();
            if !f.is_finite() {
                return Err(MetalError::Safetensors(
                    "non-finite BF16 weight encountered during INT8 quantization".to_owned(),
                ));
            }
            max_abs = max_abs.max(f.abs());
        }
        let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
        let scale_bf16 = bf16::from_f32(scale);
        let eff_scale = scale_bf16.to_f32();
        let inv = if eff_scale > 0.0 {
            1.0 / eff_scale
        } else {
            0.0
        };
        scales.push(scale_bf16);

        for &v in group {
            let q = (v.to_f32() * inv).round().clamp(-127.0, 127.0);
            #[allow(clippy::cast_possible_truncation)]
            q_weights.push(q as i8);
        }
    }

    let weight_buf = ctx.buffer_from_slice(&q_weights)?;
    let scales_buf = ctx.buffer_from_slice(&scales)?;
    Ok(LinearWeight::Int8G32 {
        weight: weight_buf,
        scales: scales_buf,
        bias,
        in_features,
        out_features,
    })
}

/// Quantizes a row-major BF16 weight matrix `[out_features, in_features]` into group-32 affine
/// INT4 (`LinearWeight::Int4G32`, `w = float(q) * scale + q_bias`, 8 unsigned nibbles per `u32`).
///
/// # Errors
/// Returns [`MetalError::Shape`] if `in_features` is not a multiple of 32 or slice length
/// mismatches.
pub fn quantize_bf16_to_int4_g32(
    ctx: &MetalContext,
    weights: &[bf16],
    out_features: usize,
    in_features: usize,
    bias: Option<MetalBuffer>,
) -> MetalResult<LinearWeight> {
    if !in_features.is_multiple_of(QUANT_GROUP_SIZE) {
        return Err(MetalError::Shape(format!(
            "in_features={in_features} must be a multiple of {QUANT_GROUP_SIZE}"
        )));
    }
    if weights.len() != out_features.saturating_mul(in_features) {
        return Err(MetalError::Shape(format!(
            "weight len {} != {out_features} * {in_features}",
            weights.len()
        )));
    }

    if let Some(ref b) = bias
        && b.byte_len() < out_features.saturating_mul(2)
    {
        return Err(MetalError::Shape(format!(
            "bias buffer too small: {}B < {}B",
            b.byte_len(),
            out_features.saturating_mul(2)
        )));
    }
    let (groups, rem) = weights.as_chunks::<QUANT_GROUP_SIZE>();
    if !rem.is_empty() {
        return Err(MetalError::Shape(
            "weight buffer not aligned to QUANT_GROUP_SIZE".to_owned(),
        ));
    }

    let mut packed = Vec::with_capacity(weights.len() / 8);
    let mut scales = Vec::with_capacity(groups.len());
    let mut q_biases = Vec::with_capacity(groups.len());

    for group in groups {
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;
        for &v in group {
            let f = f64::from(v.to_f32());
            if !f.is_finite() {
                return Err(MetalError::Safetensors(
                    "non-finite BF16 weight encountered during INT4 quantization".to_owned(),
                ));
            }
            min_v = min_v.min(f);
            max_v = max_v.max(f);
        }
        let span = max_v - min_v;
        #[allow(clippy::cast_possible_truncation)]
        let scale_bf16 = bf16::from_f32(if span > 0.0 {
            (span / 15.0) as f32
        } else {
            1.0
        });
        #[allow(clippy::cast_possible_truncation)]
        let bias_bf16 = bf16::from_f32(min_v as f32);
        let eff_scale = f64::from(scale_bf16.to_f32());
        let eff_bias = f64::from(bias_bf16.to_f32());
        let inv = if span > 0.0 && eff_scale > 0.0 {
            1.0 / eff_scale
        } else {
            0.0
        };

        scales.push(scale_bf16);
        q_biases.push(bias_bf16);

        let (nib_chunks, _) = group.as_chunks::<8>();
        for chunk in nib_chunks {
            let mut word = 0u32;
            for (nib, &val) in chunk.iter().enumerate() {
                let q = ((f64::from(val.to_f32()) - eff_bias) * inv)
                    .round()
                    .clamp(0.0, 15.0);
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let q_u32 = q as u32;
                word |= (q_u32 & 0xF) << (nib * 4);
            }
            packed.push(word);
        }
    }

    let packed_buf = ctx.buffer_from_slice(&packed)?;
    let scales_buf = ctx.buffer_from_slice(&scales)?;
    let biases_buf = ctx.buffer_from_slice(&q_biases)?;
    Ok(LinearWeight::Int4G32 {
        packed: packed_buf,
        scales: scales_buf,
        q_biases: biases_buf,
        bias,
        in_features,
        out_features,
    })
}

#[cfg(test)]
#[allow(clippy::cast_precision_loss)]
mod tests {
    use std::io::Write as _;

    use tempfile::NamedTempFile;

    use super::*;

    fn write_test_safetensors(tensors: &[(&str, &str, &[usize], &[u8])]) -> Option<NamedTempFile> {
        let mut header_obj = serde_json::Map::new();
        let mut payload = Vec::new();
        for &(name, dtype, shape, bytes) in tensors {
            let start = payload.len();
            payload.extend_from_slice(bytes);
            let end = payload.len();
            header_obj.insert(
                name.to_owned(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end]
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&header_obj).ok()?;
        let mut f = NamedTempFile::new().ok()?;
        let len_u64 = u64::try_from(header_bytes.len()).ok()?;
        f.write_all(&len_u64.to_le_bytes()).ok()?;
        f.write_all(&header_bytes).ok()?;
        f.write_all(&payload).ok()?;
        f.flush().ok()?;
        Some(f)
    }

    #[test]
    fn test_should_pread_bf16_and_quantize_on_load() {
        let ctx = MetalContext::new();
        assert!(ctx.is_ok());
        if let Ok(ctx) = ctx {
            let rows = 4usize;
            let cols = 64usize;
            let vals: Vec<bf16> = (0..rows * cols)
                .map(|i| bf16::from_f32(((i % 19) as f32 - 9.0) * 0.125))
                .collect();
            let raw_bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();

            let file = write_test_safetensors(&[("w.weight", "BF16", &[rows, cols], &raw_bytes)]);
            assert!(file.is_some());
            if let Some(file) = file {
                let reader = SafetensorsReader::open(file.path());
                assert!(reader.is_ok());
                if let Ok(reader) = reader {
                    let summary = reader.summary();
                    assert_eq!(summary.total_tensors, 1);

                    let w_bf16 =
                        reader.load_bf16_linear(&ctx, "w.weight", None, WeightPrecision::Bf16);
                    assert!(w_bf16.is_ok());
                    let w_q8 =
                        reader.load_bf16_linear(&ctx, "w.weight", None, WeightPrecision::Int8);
                    assert!(w_q8.is_ok());
                    let w_q4 =
                        reader.load_bf16_linear(&ctx, "w.weight", None, WeightPrecision::Int4);
                    assert!(w_q4.is_ok());
                    if let (Ok(w_bf16), Ok(w_q8), Ok(w_q4)) = (w_bf16, w_q8, w_q4) {
                        assert!(w_q8.byte_len() < w_bf16.byte_len());
                        assert!(w_q4.byte_len() < w_q8.byte_len());
                    }
                }
            }
        }
    }
}
