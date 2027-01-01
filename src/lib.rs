#![cfg(any(target_os = "linux", target_os = "fullrust"))]
//! Linux NVIDIA NVDEC + NVENC hardware decode/encode bridge.
//!
//! This crate is a **runtime-loaded** bridge to NVIDIA's proprietary
//! Linux video toolchain:
//!
//! * `libcuda.so.1` — CUDA driver API (context, device memory).
//! * `libnvcuvid.so.1` — NVDEC (hardware video decode).
//! * `libnvidia-encode.so.1` — NVENC (hardware video encode).
//!
//! All three are opened via [`dlsym`] on first use, so:
//!
//! * Linux builds have **no compile-time link dependency** on the
//!   CUDA SDK; if any library can't be loaded, the registered
//!   factories return `Error::Unsupported` and the framework registry
//!   falls back to the pure-Rust codec implementation.
//! * No bindgen, no `*-sys` crate. Symbol resolution and `CUresult` /
//!   `NVENCSTATUS` propagation is all done by hand.
//!
//! The crate is gated to Linux and fullrust (`cfg(any(target_os = "linux",
//! target_os = "fullrust"))`) at the source
//! level: on macOS / Windows the entire crate compiles to an empty
//! rlib, and consumers (umbrella `oxideav`) gate the `register` call
//! behind the same cfg.
//!
//! With the `registry` feature, NVDEC decodes H.264, HEVC, AV1,
//! VP9 and MPEG-2 video. NVENC encodes H.264, HEVC and AV1.
//! Actual codec support depends on the selected GPU and driver.
//! Use `engine_info()` to query each device's capabilities.
//!
//! The CUDA wrappers and NVDEC capability query remain available
//! with default features disabled.
//!
//! # Workspace policy
//!
//! Calling a system OS / driver API via FFI is the same shape as
//! calling `libc::malloc` — it's the platform, not a copied
//! algorithm. The workspace's clean-room rule (no embedding source
//! from libvpx, libwebp, libjxl, etc.) doesn't apply here.

pub mod device;
pub mod nvdec;
// internal — raw dlopen FFI plumbing; not part of the stable API
// (the intended `CudaVideoCodec` type stays visible via the root re-export)
#[doc(hidden)]
pub mod sys;

#[cfg(feature = "registry")]
pub mod decoder;

#[cfg(feature = "registry")]
mod framing;

#[cfg(feature = "registry")]
pub mod encoder;

#[cfg(feature = "registry")]
pub mod engine;

pub use device::{Cuda, CudaContext, CudaDevice, CudaErrorKind, NvError};
pub use nvdec::{NvdecCaps, nvdec_caps};
pub use sys::CudaVideoCodec;

#[cfg(feature = "registry")]
pub use decoder::{
    Av1NvDecoder, H264NvDecoder, HevcNvDecoder, Mpeg2NvDecoder, NvDecoder, Vp9NvDecoder,
};

#[cfg(feature = "registry")]
pub use encoder::{Av1NvEncoder, H264NvEncoder, HevcNvEncoder, NvEncoder};

#[cfg(feature = "registry")]
pub use engine::engine_info;

/// Register the NVDEC and NVENC factories with the codec registry.
///
/// Registration checks for the driver libraries. Opening a factory
/// checks whether the selected device supports the requested codec.
#[cfg(feature = "registry")]
pub fn register(ctx: &mut oxideav_core::RuntimeContext) {
    if let Err(e) = sys::framework() {
        eprintln!("oxideav-nvidia: library unavailable, skipping registration: {e}");
        return;
    }
    register_factories(ctx);
}

#[cfg(feature = "registry")]
fn register_factories(ctx: &mut oxideav_core::RuntimeContext) {
    use oxideav_core::{CodecCapabilities, CodecId, CodecInfo, CodecTag};

    // ── H.264 decoder via NVDEC ────────────────────────────────────────────
    let h264_caps = CodecCapabilities::video("h264_nvdec")
        .with_lossy(true)
        .with_intra_only(false)
        .with_hardware(true)
        // Lower numeric priority wins over software fallbacks.
        .with_priority(5);

    ctx.codecs.register(
        CodecInfo::new(CodecId::new("h264"))
            .capabilities(h264_caps.with_decode())
            .decoder(decoder::H264NvDecoder::make)
            .tags([
                CodecTag::fourcc(b"H264"),
                CodecTag::fourcc(b"h264"),
                CodecTag::fourcc(b"AVC1"),
                CodecTag::fourcc(b"avc1"),
                CodecTag::fourcc(b"X264"),
                CodecTag::matroska("V_MPEG4/ISO/AVC"),
            ])
            .with_engine_id("nvidia")
            .with_engine_probe(engine::engine_info),
    );

    // ── H.264 encoder via NVENC ────────────────────────────────────────────
    ctx.codecs.register(
        CodecInfo::new(CodecId::new("h264"))
            .capabilities(
                CodecCapabilities::video("h264_nvenc")
                    .with_lossy(true)
                    .with_intra_only(false)
                    .with_hardware(true)
                    .with_priority(5)
                    .with_encode(),
            )
            .encoder(encoder::H264NvEncoder::make)
            .with_engine_id("nvidia")
            .with_engine_probe(engine::engine_info),
    );

    // ── HEVC decoder via NVDEC ─────────────────────────────────────────────
    let hevc_caps = CodecCapabilities::video("hevc_nvdec")
        .with_lossy(true)
        .with_intra_only(false)
        .with_hardware(true)
        .with_priority(5);

    ctx.codecs.register(
        CodecInfo::new(CodecId::new("hevc"))
            .capabilities(hevc_caps.with_decode())
            .decoder(decoder::HevcNvDecoder::make)
            .tags([
                CodecTag::fourcc(b"hvc1"),
                CodecTag::fourcc(b"hev1"),
                CodecTag::fourcc(b"HEVC"),
                CodecTag::fourcc(b"H265"),
                CodecTag::matroska("V_MPEGH/ISO/HEVC"),
            ])
            .with_engine_id("nvidia")
            .with_engine_probe(engine::engine_info),
    );

    // ── HEVC encoder via NVENC ─────────────────────────────────────────────
    ctx.codecs.register(
        CodecInfo::new(CodecId::new("hevc"))
            .capabilities(
                CodecCapabilities::video("hevc_nvenc")
                    .with_lossy(true)
                    .with_intra_only(false)
                    .with_hardware(true)
                    .with_priority(5)
                    .with_encode(),
            )
            .encoder(encoder::HevcNvEncoder::make)
            .with_engine_id("nvidia")
            .with_engine_probe(engine::engine_info),
    );

    // ── AV1 decoder via NVDEC ─────────────────────────────────
    let av1_caps = CodecCapabilities::video("av1_nvdec")
        .with_lossy(true)
        .with_intra_only(false)
        .with_hardware(true)
        .with_priority(5);

    ctx.codecs.register(
        CodecInfo::new(CodecId::new("av1"))
            .capabilities(av1_caps.with_decode())
            .decoder(decoder::Av1NvDecoder::make)
            .tags([
                CodecTag::fourcc(b"AV01"),
                CodecTag::fourcc(b"av01"),
                CodecTag::matroska("V_AV1"),
            ])
            .with_engine_id("nvidia")
            .with_engine_probe(engine::engine_info),
    );

    ctx.codecs.register(
        CodecInfo::new(CodecId::new("av1"))
            .capabilities(
                CodecCapabilities::video("av1_nvenc")
                    .with_lossy(true)
                    .with_intra_only(false)
                    .with_hardware(true)
                    .with_priority(5)
                    .with_encode(),
            )
            .encoder(encoder::Av1NvEncoder::make)
            .with_engine_id("nvidia")
            .with_engine_probe(engine::engine_info),
    );

    // ── VP9 decoder via NVDEC (Maxwell GM206+) ────────────────────────────
    // Tags cover MP4 (`vp09`), legacy fourcc shorthand (`VP90`), and
    // Matroska/WebM (`V_VP9`). VP9 NVENC does not exist (NVIDIA chose
    // not to ship one); only the decode side is registered.
    let vp9_caps = CodecCapabilities::video("vp9_nvdec")
        .with_lossy(true)
        .with_intra_only(false)
        .with_hardware(true)
        .with_priority(5);

    ctx.codecs.register(
        CodecInfo::new(CodecId::new("vp9"))
            .capabilities(vp9_caps.with_decode())
            .decoder(decoder::Vp9NvDecoder::make)
            .tags([
                CodecTag::fourcc(b"vp09"),
                CodecTag::fourcc(b"VP90"),
                CodecTag::matroska("V_VP9"),
            ])
            .with_engine_id("nvidia")
            .with_engine_probe(engine::engine_info),
    );

    // ── MPEG-2 Video decoder via NVDEC ────────────────────────────────────
    // Tags cover the QuickTime / MP4 fourcc family (`mp2v`, `MPG2`,
    // `mpg2`, `hdv2`, `m2v1`) and Matroska (`V_MPEG2`). Encode is not
    // wired: NVENC does not support MPEG-2 output.
    let mpeg2_caps = CodecCapabilities::video("mpeg2_nvdec")
        .with_lossy(true)
        .with_intra_only(false)
        .with_hardware(true)
        .with_priority(5);

    ctx.codecs.register(
        CodecInfo::new(CodecId::new("mpeg2video"))
            .capabilities(mpeg2_caps.with_decode())
            .decoder(decoder::Mpeg2NvDecoder::make)
            .tags([
                CodecTag::fourcc(b"mp2v"),
                CodecTag::fourcc(b"MPG2"),
                CodecTag::fourcc(b"mpg2"),
                CodecTag::fourcc(b"hdv2"),
                CodecTag::fourcc(b"m2v1"),
                CodecTag::matroska("V_MPEG2"),
            ])
            .with_engine_id("nvidia")
            .with_engine_probe(engine::engine_info),
    );
}

#[cfg(feature = "registry")]
oxideav_core::register!("nvidia", register);

#[cfg(all(test, feature = "registry"))]
mod tests {
    use oxideav_core::{CodecId, CodecTag, RuntimeContext};
    #[test]
    fn factories_cover_supported_codecs_without_opening_a_device() {
        let mut ctx = RuntimeContext::new();
        super::register_factories(&mut ctx);
        for (id, tag, encode) in [
            ("h264", b"avc1", true),
            ("hevc", b"hvc1", true),
            ("av1", b"av01", true),
            ("vp9", b"vp09", false),
            ("mpeg2video", b"mp2v", false),
        ] {
            let codec = CodecId::new(id);
            assert!(ctx.codecs.has_decoder(&codec));
            assert_eq!(ctx.codecs.has_encoder(&codec), encode);
            assert!(
                ctx.codecs
                    .all_tag_registrations()
                    .any(|(t, c)| *t == CodecTag::fourcc(tag) && c == &codec)
            );
            for imp in ctx.codecs.implementations(&codec) {
                assert_eq!(imp.engine_id, Some("nvidia"));
                assert!(imp.engine_probe.is_some());
                assert!(imp.caps.hardware_accelerated);
                assert_eq!(imp.caps.priority, 5);
                assert_eq!(imp.caps.encode, imp.make_encoder.is_some());
                assert_eq!(imp.caps.decode, imp.make_decoder.is_some());
            }
        }
        assert_eq!(ctx.codecs.all_implementations().count(), 8);
    }

    #[test]
    fn registration_depends_only_on_libraries() {
        let mut ctx = RuntimeContext::new();
        super::register(&mut ctx);
        assert_eq!(
            ctx.codecs.all_implementations().count(),
            if super::sys::framework().is_ok() {
                8
            } else {
                0
            }
        );
    }
}
