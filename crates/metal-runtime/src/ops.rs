//! Safe, bounds-checked GPU compute dispatch wrappers over `dense_ops.metal` (`clade:DES-438`).

use crate::{
    MetalError, MetalResult,
    context::{BufferSlice, CommandBatch, MetalContext},
    loader::{LinearWeight, QUANT_GROUP_SIZE},
};

fn checked_u32(val: usize, name: &str) -> MetalResult<u32> {
    u32::try_from(val).map_err(|_| MetalError::Shape(format!("{name}={val} exceeds u32::MAX")))
}

fn check_slice_bytes(slice: BufferSlice<'_>, min_bytes: usize, name: &str) -> MetalResult<()> {
    if slice.byte_len() < min_bytes {
        return Err(MetalError::Shape(format!(
            "{name} buffer too small: have {}B, need {min_bytes}B",
            slice.byte_len()
        )));
    }
    Ok(())
}

/// Dispatches a linear projection `y[m, n] = x[m, k] @ weight^T + bias` for any [`LinearWeight`]
/// variant, automatically choosing `bf16_gemv` (`m == 1`), Metal 4 NAX (`m >= 16` on M5+), or
/// Metal 3 tiled GEMM (`bf16_gemm_m3`).
///
/// # Errors
/// Returns [`MetalError`] if dimensions mismatch, buffers are too small, or pipeline lookup fails.
pub fn encode_linear(
    ctx: &MetalContext,
    batch: &CommandBatch,
    input: BufferSlice<'_>,
    weight: &LinearWeight,
    output: BufferSlice<'_>,
    rows: usize,
) -> MetalResult<()> {
    if rows == 0 {
        return Ok(());
    }
    let in_features = weight.in_features();
    let out_features = weight.out_features();
    check_slice_bytes(
        input,
        rows.saturating_mul(in_features).saturating_mul(2),
        "input",
    )?;
    check_slice_bytes(
        output,
        rows.saturating_mul(out_features).saturating_mul(2),
        "output",
    )?;

    match weight {
        LinearWeight::Bf16 {
            weight: w_buf,
            bias,
            ..
        } => encode_linear_bf16(
            ctx,
            batch,
            input,
            w_buf.as_slice(),
            bias.as_ref().map(crate::MetalBuffer::as_slice),
            output,
            rows,
            in_features,
            out_features,
        ),
        LinearWeight::Int8G32 {
            weight: w_buf,
            scales,
            bias,
            ..
        } => {
            if !in_features.is_multiple_of(QUANT_GROUP_SIZE) {
                return Err(MetalError::Shape(format!(
                    "Int8G32 requires in_features={in_features} multiple of {QUANT_GROUP_SIZE}"
                )));
            }
            let pso = ctx.pipeline("qmm_int8_g32_bf16")?;
            let m_u32 = checked_u32(rows, "rows")?;
            let k_u32 = checked_u32(in_features, "in_features")?;
            let n_u32 = checked_u32(out_features, "out_features")?;
            let has_bias: u32 = u32::from(bias.is_some());
            let bias_slice = bias.as_ref().map_or(input, crate::MetalBuffer::as_slice);

            batch.set_pipeline(&pso);
            batch.set_slice(0, input);
            batch.set_buffer(1, w_buf);
            batch.set_buffer(2, scales);
            batch.set_slice(3, bias_slice);
            batch.set_slice(4, output);
            batch.set_bytes(5, &m_u32);
            batch.set_bytes(6, &k_u32);
            batch.set_bytes(7, &n_u32);
            batch.set_bytes(8, &has_bias);
            batch.dispatch_threadgroups((out_features.div_ceil(4), rows, 1), (128, 1, 1));
            Ok(())
        }
        LinearWeight::Int4G32 {
            packed,
            scales,
            q_biases,
            bias,
            ..
        } => {
            if !in_features.is_multiple_of(QUANT_GROUP_SIZE) {
                return Err(MetalError::Shape(format!(
                    "Int4G32 requires in_features={in_features} multiple of {QUANT_GROUP_SIZE}"
                )));
            }
            let pso = ctx.pipeline("qmm_int4_g32_bf16")?;
            let m_u32 = checked_u32(rows, "rows")?;
            let k_u32 = checked_u32(in_features, "in_features")?;
            let n_u32 = checked_u32(out_features, "out_features")?;
            let has_bias: u32 = u32::from(bias.is_some());
            let bias_slice = bias.as_ref().map_or(input, crate::MetalBuffer::as_slice);

            batch.set_pipeline(&pso);
            batch.set_slice(0, input);
            batch.set_buffer(1, packed);
            batch.set_buffer(2, scales);
            batch.set_buffer(3, q_biases);
            batch.set_slice(4, bias_slice);
            batch.set_slice(5, output);
            batch.set_bytes(6, &m_u32);
            batch.set_bytes(7, &k_u32);
            batch.set_bytes(8, &n_u32);
            batch.set_bytes(9, &has_bias);
            batch.dispatch_threadgroups((out_features.div_ceil(4), rows, 1), (128, 1, 1));
            Ok(())
        }
    }
}

/// Dispatches dense BF16 projection `output[rows, out_features] = input[rows, in_features] @
/// weight^T + bias`.
///
/// # Errors
/// Returns [`MetalError`] if dimensions or buffers are invalid.
#[allow(clippy::too_many_arguments)]
pub fn encode_linear_bf16(
    ctx: &MetalContext,
    batch: &CommandBatch,
    input: BufferSlice<'_>,
    weight: BufferSlice<'_>,
    bias: Option<BufferSlice<'_>>,
    output: BufferSlice<'_>,
    rows: usize,
    in_features: usize,
    out_features: usize,
) -> MetalResult<()> {
    if rows == 0 || out_features == 0 {
        return Ok(());
    }
    check_slice_bytes(
        input,
        rows.saturating_mul(in_features).saturating_mul(2),
        "input",
    )?;
    check_slice_bytes(
        weight,
        out_features.saturating_mul(in_features).saturating_mul(2),
        "weight",
    )?;
    check_slice_bytes(
        output,
        rows.saturating_mul(out_features).saturating_mul(2),
        "output",
    )?;
    if let Some(b) = bias {
        check_slice_bytes(b, out_features.saturating_mul(2), "bias")?;
    }

    let k_u32 = checked_u32(in_features, "in_features")?;
    let n_u32 = checked_u32(out_features, "out_features")?;
    let has_bias: u32 = u32::from(bias.is_some());
    let bias_slice = bias.unwrap_or(input);

    if rows == 1 {
        let pso = ctx.pipeline("bf16_gemv")?;
        batch.set_pipeline(&pso);
        batch.set_slice(0, input);
        batch.set_slice(1, weight);
        batch.set_slice(2, bias_slice);
        batch.set_slice(3, output);
        batch.set_bytes(4, &k_u32);
        batch.set_bytes(5, &n_u32);
        batch.set_bytes(6, &has_bias);
        batch.dispatch_threadgroups((out_features.div_ceil(4), 1, 1), (128, 1, 1));
        return Ok(());
    }

    let m_u32 = checked_u32(rows, "rows")?;
    if ctx.supports_nax() && rows >= 16 && out_features >= 16 {
        let (kernel, tile) = if rows >= 64 && out_features >= 64 {
            ("bf16_gemm_nax_64", 64usize)
        } else {
            ("bf16_gemm_nax_32", 32usize)
        };
        let pso = ctx.pipeline(kernel)?;
        batch.set_pipeline(&pso);
        batch.set_slice(0, input);
        batch.set_slice(1, weight);
        batch.set_slice(2, bias_slice);
        batch.set_slice(3, output);
        batch.set_bytes(4, &m_u32);
        batch.set_bytes(5, &k_u32);
        batch.set_bytes(6, &n_u32);
        batch.set_bytes(7, &has_bias);
        batch.dispatch_threadgroups(
            (out_features.div_ceil(tile), rows.div_ceil(tile), 1),
            (128, 1, 1),
        );
        return Ok(());
    }

    let pso = ctx.pipeline("bf16_gemm_m3")?;
    batch.set_pipeline(&pso);
    batch.set_slice(0, input);
    batch.set_slice(1, weight);
    batch.set_slice(2, bias_slice);
    batch.set_slice(3, output);
    batch.set_bytes(4, &m_u32);
    batch.set_bytes(5, &k_u32);
    batch.set_bytes(6, &n_u32);
    batch.set_bytes(7, &has_bias);
    batch.dispatch_threadgroups(
        (out_features.div_ceil(16), rows.div_ceil(16), 1),
        (16, 16, 1),
    );
    Ok(())
}

/// Dispatches BF16 embedding lookup `out[seq_len, hidden_size] = table[token_ids]`.
///
/// # Errors
/// Returns [`MetalError`] if buffers are undersized.
#[allow(clippy::too_many_arguments)]
pub fn encode_embed_lookup_bf16(
    ctx: &MetalContext,
    batch: &CommandBatch,
    table: BufferSlice<'_>,
    token_ids: BufferSlice<'_>,
    out: BufferSlice<'_>,
    seq_len: usize,
    hidden_size: usize,
    vocab_size: usize,
) -> MetalResult<()> {
    if seq_len == 0 {
        return Ok(());
    }
    check_slice_bytes(
        table,
        vocab_size.saturating_mul(hidden_size).saturating_mul(2),
        "table",
    )?;
    check_slice_bytes(token_ids, seq_len.saturating_mul(4), "token_ids")?;
    check_slice_bytes(
        out,
        seq_len.saturating_mul(hidden_size).saturating_mul(2),
        "out",
    )?;

    let pso = ctx.pipeline("embed_lookup_bf16")?;
    let s_u32 = checked_u32(seq_len, "seq_len")?;
    let h_u32 = checked_u32(hidden_size, "hidden_size")?;
    let v_u32 = checked_u32(vocab_size, "vocab_size")?;

    batch.set_pipeline(&pso);
    batch.set_slice(0, table);
    batch.set_slice(1, token_ids);
    batch.set_slice(2, out);
    batch.set_bytes(3, &s_u32);
    batch.set_bytes(4, &h_u32);
    batch.set_bytes(5, &v_u32);
    batch.dispatch_threads((hidden_size, seq_len, 1), (hidden_size.min(256), 1, 1));
    Ok(())
}

/// Dispatches Qwen3.5 zero-centered `RMSNorm` `(1 + weight) * x / rms(x)` in FP32.
///
/// # Errors
/// Returns [`MetalError`] if buffers are undersized.
#[allow(clippy::too_many_arguments)]
pub fn encode_rmsnorm_offset_bf16(
    ctx: &MetalContext,
    batch: &CommandBatch,
    x: BufferSlice<'_>,
    weight: BufferSlice<'_>,
    y: BufferSlice<'_>,
    num_rows: usize,
    dim: usize,
    eps: f32,
) -> MetalResult<()> {
    if num_rows == 0 {
        return Ok(());
    }
    check_slice_bytes(x, num_rows.saturating_mul(dim).saturating_mul(2), "x")?;
    check_slice_bytes(weight, dim.saturating_mul(2), "weight")?;
    check_slice_bytes(y, num_rows.saturating_mul(dim).saturating_mul(2), "y")?;

    let pso = ctx.pipeline("rmsnorm_offset_bf16")?;
    let r_u32 = checked_u32(num_rows, "num_rows")?;
    let d_u32 = checked_u32(dim, "dim")?;

    batch.set_pipeline(&pso);
    batch.set_slice(0, x);
    batch.set_slice(1, weight);
    batch.set_slice(2, y);
    batch.set_bytes(3, &r_u32);
    batch.set_bytes(4, &d_u32);
    batch.set_bytes(5, &eps);
    batch.dispatch_threadgroups((num_rows, 1, 1), (256, 1, 1));
    Ok(())
}

/// Dispatches GDN `Qwen35RMSNormGated` (plain `weight`, NO `+1`, multiplied by FP32 `SiLU(z)`).
///
/// # Errors
/// Returns [`MetalError`] if buffers are undersized.
#[allow(clippy::too_many_arguments)]
pub fn encode_rmsnorm_gated_bf16(
    ctx: &MetalContext,
    batch: &CommandBatch,
    x_f32: BufferSlice<'_>,
    z_bf16: BufferSlice<'_>,
    weight: BufferSlice<'_>,
    y: BufferSlice<'_>,
    num_rows: usize,
    head_dim: usize,
    eps: f32,
) -> MetalResult<()> {
    if num_rows == 0 {
        return Ok(());
    }
    check_slice_bytes(
        x_f32,
        num_rows.saturating_mul(head_dim).saturating_mul(4),
        "x_f32",
    )?;
    check_slice_bytes(
        z_bf16,
        num_rows.saturating_mul(head_dim).saturating_mul(2),
        "z_bf16",
    )?;
    check_slice_bytes(weight, head_dim.saturating_mul(2), "weight")?;
    check_slice_bytes(y, num_rows.saturating_mul(head_dim).saturating_mul(2), "y")?;

    let pso = ctx.pipeline("rmsnorm_gated_bf16")?;
    let r_u32 = checked_u32(num_rows, "num_rows")?;
    let d_u32 = checked_u32(head_dim, "head_dim")?;

    batch.set_pipeline(&pso);
    batch.set_slice(0, x_f32);
    batch.set_slice(1, z_bf16);
    batch.set_slice(2, weight);
    batch.set_slice(3, y);
    batch.set_bytes(4, &r_u32);
    batch.set_bytes(5, &d_u32);
    batch.set_bytes(6, &eps);
    batch.dispatch_threadgroups((num_rows, 1, 1), (128, 1, 1));
    Ok(())
}

/// Dispatches fused `SwiGLU` `silu(gate) * up`.
///
/// # Errors
/// Returns [`MetalError`] if buffers are undersized.
pub fn encode_swiglu_bf16(
    ctx: &MetalContext,
    batch: &CommandBatch,
    gate: BufferSlice<'_>,
    up: BufferSlice<'_>,
    out: BufferSlice<'_>,
    count: usize,
) -> MetalResult<()> {
    if count == 0 {
        return Ok(());
    }
    let bytes = count.saturating_mul(2);
    check_slice_bytes(gate, bytes, "gate")?;
    check_slice_bytes(up, bytes, "up")?;
    check_slice_bytes(out, bytes, "out")?;

    let pso = ctx.pipeline("swiglu_bf16")?;
    let c_u32 = checked_u32(count, "count")?;
    batch.set_pipeline(&pso);
    batch.set_slice(0, gate);
    batch.set_slice(1, up);
    batch.set_slice(2, out);
    batch.set_bytes(3, &c_u32);
    batch.dispatch_threads((count, 1, 1), (count.min(256), 1, 1));
    Ok(())
}

/// Dispatches BF16 elementwise addition `out = a + b` (safe in-place).
///
/// # Errors
/// Returns [`MetalError`] if buffers are undersized.
pub fn encode_add_bf16(
    ctx: &MetalContext,
    batch: &CommandBatch,
    a: BufferSlice<'_>,
    b: BufferSlice<'_>,
    out: BufferSlice<'_>,
    count: usize,
) -> MetalResult<()> {
    if count == 0 {
        return Ok(());
    }
    let bytes = count.saturating_mul(2);
    check_slice_bytes(a, bytes, "a")?;
    check_slice_bytes(b, bytes, "b")?;
    check_slice_bytes(out, bytes, "out")?;

    let pso = ctx.pipeline("add_bf16")?;
    let c_u32 = checked_u32(count, "count")?;
    batch.set_pipeline(&pso);
    batch.set_slice(0, a);
    batch.set_slice(1, b);
    batch.set_slice(2, out);
    batch.set_bytes(3, &c_u32);
    batch.dispatch_threads((count, 1, 1), (count.min(256), 1, 1));
    Ok(())
}

/// Dispatches Looped Qwen3.5 boundary orthogonal injection (`clade:RES-186`).
///
/// # Errors
/// Returns [`MetalError`] if buffers are undersized.
#[allow(clippy::too_many_arguments)]
pub fn encode_loop_ortho_inject_bf16(
    ctx: &MetalContext,
    batch: &CommandBatch,
    state: BufferSlice<'_>,
    write_buf: BufferSlice<'_>,
    decay_f32: BufferSlice<'_>,
    out: BufferSlice<'_>,
    num_rows: usize,
    dim: usize,
    ortho_eps: Option<f32>,
) -> MetalResult<()> {
    if num_rows == 0 {
        return Ok(());
    }
    let mat_bytes = num_rows.saturating_mul(dim).saturating_mul(2);
    check_slice_bytes(state, mat_bytes, "state")?;
    check_slice_bytes(write_buf, mat_bytes, "write_buf")?;
    check_slice_bytes(decay_f32, dim.saturating_mul(4), "decay_f32")?;
    check_slice_bytes(out, mat_bytes, "out")?;

    let pso = ctx.pipeline("loop_ortho_inject_bf16")?;
    let r_u32 = checked_u32(num_rows, "num_rows")?;
    let d_u32 = checked_u32(dim, "dim")?;
    let (use_ortho, eps): (u32, f32) = match ortho_eps {
        Some(e) => (1, e),
        None => (0, 1e-6),
    };

    batch.set_pipeline(&pso);
    batch.set_slice(0, state);
    batch.set_slice(1, write_buf);
    batch.set_slice(2, decay_f32);
    batch.set_slice(3, out);
    batch.set_bytes(4, &r_u32);
    batch.set_bytes(5, &d_u32);
    batch.set_bytes(6, &eps);
    batch.set_bytes(7, &use_ortho);
    batch.dispatch_threadgroups((num_rows, 1, 1), (256, 1, 1));
    Ok(())
}

#[cfg(test)]
#[allow(
    clippy::cast_precision_loss,
    clippy::indexing_slicing,
    clippy::similar_names
)]
mod tests {
    use half::bf16;
    use rstest::rstest;

    use super::*;
    use crate::{
        context::ScratchArena,
        loader::{quantize_bf16_to_int4_g32, quantize_bf16_to_int8_g32},
    };

    fn make_ctx(force_metal3: bool) -> MetalResult<MetalContext> {
        if force_metal3 {
            MetalContext::new_metal3()
        } else {
            MetalContext::new()
        }
    }

    fn max_abs_diff(a: &[bf16], b: &[f64]) -> f64 {
        a.iter()
            .zip(b.iter())
            .map(|(x, &y)| (f64::from(x.to_f32()) - y).abs())
            .fold(0.0f64, f64::max)
    }

    #[rstest]
    #[case(false)]
    #[case(true)]
    fn test_should_match_cpu_reference_for_bf16_gemv_and_gemm(#[case] force_m3: bool) {
        let ctx = make_ctx(force_m3);
        assert!(ctx.is_ok());
        if let Ok(ctx) = ctx {
            // Test M=1 (GEMV) and M=37 (non-tile-aligned GEMM exercising Metal 4 NAX & Metal 3)
            for (m, k, n) in [(1usize, 128usize, 96usize), (37usize, 128usize, 96usize)] {
                let x_vals: Vec<bf16> = (0..m * k)
                    .map(|i| bf16::from_f32(((i % 13) as f32 - 6.0) * 0.05))
                    .collect();
                let w_vals: Vec<bf16> = (0..n * k)
                    .map(|i| bf16::from_f32((((i * 7) % 17) as f32 - 8.0) * 0.04))
                    .collect();
                let b_vals: Vec<bf16> = (0..n)
                    .map(|i| bf16::from_f32((i as f32 - 40.0) * 0.01))
                    .collect();

                let mut expected = vec![0.0f64; m * n];
                for r in 0..m {
                    for c in 0..n {
                        let mut acc = f64::from(b_vals[c].to_f32());
                        for kk in 0..k {
                            acc += f64::from(x_vals[r * k + kk].to_f32())
                                * f64::from(w_vals[c * k + kk].to_f32());
                        }
                        expected[r * n + c] = acc;
                    }
                }

                let x_buf = ctx.buffer_from_slice(&x_vals);
                let w_buf = ctx.buffer_from_slice(&w_vals);
                let b_buf = ctx.buffer_from_slice(&b_vals);
                let arena = ScratchArena::new(&ctx, 1024 * 1024);
                assert!(x_buf.is_ok() && w_buf.is_ok() && b_buf.is_ok() && arena.is_ok());
                if let (Ok(x_buf), Ok(w_buf), Ok(b_buf), Ok(arena)) = (x_buf, w_buf, b_buf, arena) {
                    let y_slice = arena.alloc_elems::<bf16>(m * n);
                    let batch = ctx.begin_batch();
                    assert!(y_slice.is_ok() && batch.is_ok());
                    if let (Ok(y_slice), Ok(batch)) = (y_slice, batch) {
                        let enc = encode_linear_bf16(
                            &ctx,
                            &batch,
                            x_buf.as_slice(),
                            w_buf.as_slice(),
                            Some(b_buf.as_slice()),
                            y_slice,
                            m,
                            k,
                            n,
                        );
                        assert!(enc.is_ok());
                        assert!(batch.commit_and_wait().is_ok());
                        let got = y_slice.read_vec::<bf16>(m * n);
                        assert!(got.is_ok());
                        if let Ok(got) = got {
                            let err = max_abs_diff(&got, &expected);
                            assert!(err < 1e-2, "m={m} force_m3={force_m3} max_abs_diff={err}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_should_match_cpu_reference_for_int8_and_int4_g32_linear() {
        let ctx = MetalContext::new();
        assert!(ctx.is_ok());
        if let Ok(ctx) = ctx {
            let (m, k, n) = (3usize, 128usize, 64usize);
            let x_vals: Vec<bf16> = (0..m * k)
                .map(|i| bf16::from_f32(((i % 11) as f32 - 5.0) * 0.08))
                .collect();
            let w_vals: Vec<bf16> = (0..n * k)
                .map(|i| bf16::from_f32((((i * 5) % 15) as f32 - 7.0) * 0.05))
                .collect();

            let mut expected = vec![0.0f64; m * n];
            for r in 0..m {
                for c in 0..n {
                    let mut acc = 0.0f64;
                    for kk in 0..k {
                        acc += f64::from(x_vals[r * k + kk].to_f32())
                            * f64::from(w_vals[c * k + kk].to_f32());
                    }
                    expected[r * n + c] = acc;
                }
            }

            let x_buf = ctx.buffer_from_slice(&x_vals);
            let w_q8 = quantize_bf16_to_int8_g32(&ctx, &w_vals, n, k, None);
            let w_q4 = quantize_bf16_to_int4_g32(&ctx, &w_vals, n, k, None);
            let y_q8 = ctx.alloc_buffer(m * n * 2);
            let y_q4 = ctx.alloc_buffer(m * n * 2);
            assert!(x_buf.is_ok() && w_q8.is_ok() && w_q4.is_ok() && y_q8.is_ok() && y_q4.is_ok());
            if let (Ok(x_buf), Ok(w_q8), Ok(w_q4), Ok(y_q8), Ok(y_q4)) =
                (x_buf, w_q8, w_q4, y_q8, y_q4)
            {
                let batch = ctx.begin_batch();
                assert!(batch.is_ok());
                if let Ok(batch) = batch {
                    assert!(
                        encode_linear(&ctx, &batch, x_buf.as_slice(), &w_q8, y_q8.as_slice(), m)
                            .is_ok()
                    );
                    assert!(
                        encode_linear(&ctx, &batch, x_buf.as_slice(), &w_q4, y_q4.as_slice(), m)
                            .is_ok()
                    );
                    assert!(batch.commit_and_wait().is_ok());
                }
                if let (Ok(got8), Ok(got4)) = (
                    y_q8.read_vec::<bf16>(0, m * n),
                    y_q4.read_vec::<bf16>(0, m * n),
                ) {
                    let err8 = max_abs_diff(&got8, &expected);
                    let err4 = max_abs_diff(&got4, &expected);
                    assert!(err8 < 0.03, "INT8 g32 err={err8}");
                    assert!(err4 < 0.25, "INT4 g32 err={err4}");
                }
            }
        }
    }

    #[test]
    fn test_should_match_cpu_reference_for_norms_and_loop_ortho_inject() {
        let ctx = MetalContext::new();
        assert!(ctx.is_ok());
        if let Ok(ctx) = ctx {
            // 1) Qwen3.5 zero-centered RMSNorm (1 + weight)
            let rows = 2usize;
            let dim = 256usize;
            let eps = 1e-6f32;
            let x_vals: Vec<bf16> = (0..rows * dim)
                .map(|i| bf16::from_f32(((i % 23) as f32 - 11.0) * 0.1))
                .collect();
            let w_vals: Vec<bf16> = (0..dim)
                .map(|i| bf16::from_f32((i as f32 / dim as f32) * 0.2 - 0.1))
                .collect();

            let mut expected_norm = vec![0.0f64; rows * dim];
            for r in 0..rows {
                let mut sum_sq = 0.0f64;
                for d in 0..dim {
                    let v = f64::from(x_vals[r * dim + d].to_f32());
                    sum_sq += v * v;
                }
                let inv = 1.0 / (sum_sq / dim as f64 + f64::from(eps)).sqrt();
                for d in 0..dim {
                    expected_norm[r * dim + d] = f64::from(x_vals[r * dim + d].to_f32())
                        * inv
                        * (1.0 + f64::from(w_vals[d].to_f32()));
                }
            }

            // 2) Loop orthogonal injection
            let write_vals: Vec<bf16> = (0..rows * dim)
                .map(|i| bf16::from_f32(((i % 17) as f32 - 8.0) * 0.07))
                .collect();
            let decay_vals: Vec<f32> = (0..dim)
                .map(|i| 0.5 + 0.4 * (i as f32 / dim as f32))
                .collect();
            let mut expected_loop = vec![0.0f64; rows * dim];
            for r in 0..rows {
                let mut rw = 0.0f64;
                let mut ww = 0.0f64;
                for d in 0..dim {
                    let rv = f64::from(x_vals[r * dim + d].to_f32()) * f64::from(decay_vals[d]);
                    let wv = f64::from(write_vals[r * dim + d].to_f32());
                    rw += rv * wv;
                    ww += wv * wv;
                }
                let alpha = rw / (ww + f64::from(eps));
                for d in 0..dim {
                    let rv = f64::from(x_vals[r * dim + d].to_f32()) * f64::from(decay_vals[d]);
                    let wv = f64::from(write_vals[r * dim + d].to_f32());
                    expected_loop[r * dim + d] = (rv - alpha * wv) + wv;
                }
            }

            let x_buf = ctx.buffer_from_slice(&x_vals);
            let w_buf = ctx.buffer_from_slice(&w_vals);
            let wr_buf = ctx.buffer_from_slice(&write_vals);
            let dec_buf = ctx.buffer_from_slice(&decay_vals);
            let out_norm = ctx.alloc_buffer(rows * dim * 2);
            let out_loop = ctx.alloc_buffer(rows * dim * 2);

            if let (Ok(x_buf), Ok(w_buf), Ok(wr_buf), Ok(dec_buf), Ok(out_norm), Ok(out_loop)) =
                (x_buf, w_buf, wr_buf, dec_buf, out_norm, out_loop)
            {
                let batch = ctx.begin_batch();
                assert!(batch.is_ok());
                if let Ok(batch) = batch {
                    assert!(
                        encode_rmsnorm_offset_bf16(
                            &ctx,
                            &batch,
                            x_buf.as_slice(),
                            w_buf.as_slice(),
                            out_norm.as_slice(),
                            rows,
                            dim,
                            eps,
                        )
                        .is_ok()
                    );
                    assert!(
                        encode_loop_ortho_inject_bf16(
                            &ctx,
                            &batch,
                            x_buf.as_slice(),
                            wr_buf.as_slice(),
                            dec_buf.as_slice(),
                            out_loop.as_slice(),
                            rows,
                            dim,
                            Some(eps),
                        )
                        .is_ok()
                    );
                    assert!(batch.commit_and_wait().is_ok());
                }
                if let (Ok(got_n), Ok(got_l)) = (
                    out_norm.read_vec::<bf16>(0, rows * dim),
                    out_loop.read_vec::<bf16>(0, rows * dim),
                ) {
                    assert!(max_abs_diff(&got_n, &expected_norm) < 2e-2);
                    assert!(max_abs_diff(&got_l, &expected_loop) < 2e-2);
                }
            }
        }
    }

    #[test]
    fn test_should_match_cpu_reference_for_gated_rmsnorm_without_plus_one() {
        let ctx = MetalContext::new();
        assert!(ctx.is_ok());
        if let Ok(ctx) = ctx {
            let rows = 4usize;
            let head_dim = 128usize;
            let eps = 1e-6f32;
            let x_vals: Vec<f32> = (0..rows * head_dim)
                .map(|i| ((i % 19) as f32 - 9.0) * 0.15)
                .collect();
            let z_vals: Vec<bf16> = (0..rows * head_dim)
                .map(|i| bf16::from_f32(((i % 13) as f32 - 6.0) * 0.2))
                .collect();
            let w_vals: Vec<bf16> = (0..head_dim)
                .map(|i| bf16::from_f32(0.8 + 0.4 * (i as f32 / head_dim as f32)))
                .collect();

            let mut expected = vec![0.0f64; rows * head_dim];
            for r in 0..rows {
                let mut sum_sq = 0.0f64;
                for d in 0..head_dim {
                    let v = f64::from(x_vals[r * head_dim + d]);
                    sum_sq += v * v;
                }
                let inv = 1.0 / (sum_sq / head_dim as f64 + f64::from(eps)).sqrt();
                for d in 0..head_dim {
                    let xv = f64::from(x_vals[r * head_dim + d]);
                    let zv = f64::from(z_vals[r * head_dim + d].to_f32());
                    let silu_z = zv / (1.0 + (-zv).exp());
                    expected[r * head_dim + d] = xv * inv * f64::from(w_vals[d].to_f32()) * silu_z;
                }
            }

            if let (Ok(x_buf), Ok(z_buf), Ok(w_buf), Ok(out)) = (
                ctx.buffer_from_slice(&x_vals),
                ctx.buffer_from_slice(&z_vals),
                ctx.buffer_from_slice(&w_vals),
                ctx.alloc_buffer(rows * head_dim * 2),
            ) {
                let batch = ctx.begin_batch();
                assert!(batch.is_ok());
                if let Ok(batch) = batch {
                    assert!(
                        encode_rmsnorm_gated_bf16(
                            &ctx,
                            &batch,
                            x_buf.as_slice(),
                            z_buf.as_slice(),
                            w_buf.as_slice(),
                            out.as_slice(),
                            rows,
                            head_dim,
                            eps,
                        )
                        .is_ok()
                    );
                    assert!(batch.commit_and_wait().is_ok());
                }
                if let Ok(got) = out.read_vec::<bf16>(0, rows * head_dim) {
                    assert!(max_abs_diff(&got, &expected) < 2e-2);
                }
            }
        }
    }
}
