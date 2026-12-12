//! Zero-MLX native Apple Metal 3/4 NAX runtime for `ace-music-rs` (`clade:DES-438`).
//!
//! This crate is the **only** crate in the workspace permitted to contain `unsafe` FFI code
//! (`objc2-metal` protocol calls and unified-memory buffer views). All upper model crates and
//! applications enforce `#![forbid(unsafe_code)]`.

pub mod context;
pub mod decoder_ops;
pub mod dit_ops;
pub mod error;
pub mod gdn_attn;
pub mod loader;
pub mod ops;

pub use context::{
    BufferSlice, CommandBatch, InflightBatch, MetalBuffer, MetalContext, MetalResidencySet,
    PodElement, ScratchArena,
};
pub use error::{MetalError, MetalResult};
pub use loader::{
    CheckpointSummary, LinearWeight, QUANT_GROUP_SIZE, SafetensorsReader, TensorInfo,
    quantize_bf16_to_int4_g32, quantize_bf16_to_int8_g32,
};

/// Embedded AOT-compiled portable Metal 3.1/3.2 compute shader library.
pub(crate) const EMBEDDED_METALLIB_METAL3: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/acemusic_metal3.metallib"));

/// Optional embedded AOT-compiled Metal 4.0 NAX compute shader library (M5+/macOS 26+).
#[cfg(has_metal4_metallib)]
pub(crate) const EMBEDDED_METALLIB_METAL4: Option<&[u8]> = Some(include_bytes!(concat!(
    env!("OUT_DIR"),
    "/acemusic_metal4.metallib"
)));

/// Fallback when compiled on an SDK without `-std=metal4.0` support.
#[cfg(not(has_metal4_metallib))]
pub(crate) const EMBEDDED_METALLIB_METAL4: Option<&[u8]> = None;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_should_initialize_metal_context_and_report_metallib_size() {
        let ctx = MetalContext::new();
        assert!(ctx.is_ok(), "Metal GPU must initialize on Apple Silicon");
        if let Ok(ctx) = ctx {
            assert_ne!(ctx.device_name(), "");
            assert!(ctx.aot_metallib_bytes() > 0);
            assert!(
                ctx.aot_metallib_bytes() < 1024 * 1024,
                "embedded metallib must stay under 1 MiB, got {}B",
                ctx.aot_metallib_bytes()
            );
        }

        let ctx_m3 = MetalContext::new_metal3();
        assert!(ctx_m3.is_ok());
        if let Ok(ctx_m3) = ctx_m3 {
            assert!(!ctx_m3.supports_nax());
        }
    }
}
