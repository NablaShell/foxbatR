//! Isolated AI background-removal, post-processing, and `.mdaa` asset-prep crate.

pub mod anim_decode;
pub mod birefnet;
pub mod inference;
pub mod pack_writer;
pub mod pipeline;
pub mod postprocess;

pub use anim_decode::{
    decode_animation_asset, decode_animation_asset_from_path, slice_sprite_sheet,
};

pub use birefnet::{
    detect_birefnet_artifacts, discover_birefnet_candidates, resolve_birefnet_artifacts_from,
    BirefNetArtifacts, BirefNetEngine, BirefNetManager, SegmentationEngine,
    BIREFNET_INPUT_SIDE, BIREFNET_PLAN_FILENAME, BIREFNET_WEIGHTS_FILENAME,
    DEFAULT_BIREFNET_IDLE_TIMEOUT,
};
pub use inference::{
    detect_model_weights, discover_model_weights, AiSessionManager, BurnBackend, ExecutionBackend,
    InferenceResolution, ModelKind, SegmentationBackend,
};
pub use pack_writer::{
    sanitize_entry_path, save_asset_into_mdaa, save_track_chroma_key_into_mdaa, ChromaKeyPatch,
    PackAssetInsert,
};
pub use pipeline::{
    auto_crop_media_to_asset, decode_apng_frames, decode_apng_frames_from_path,
    decode_media_frame_at, decode_media_frames, decode_webp_bytes, downscale_rgba_max_side,
    downscale_rgba_max_side_ref, encode_animated_webp, encode_webm_vp9, is_animated_apng_file,
    run_matting_pipeline, run_matting_pipeline_with_birefnet, scaled_dimensions_max_side,
    start_matting_job, start_matting_job_with_birefnet, AnimationFrame, EncodedAsset,
    MattingConfig, MattingProgress, OutputFormat, PreviewFrameDecode,
};
pub use postprocess::{
    apply_mask_and_decontaminate, erode_alpha, erode_soft_f32, gaussian_blur_f32, smoothstep,
    trim_transparent_frames, CropRect, MattingParams, ProcessedFrame, TemporalMaskEma,
};
