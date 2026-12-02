//! The stage code of the pipeline, as ops (moved from `pipeline.rs`, WORKFLOW_GRAPH_PLAN.md
//! §3). Each op runs on a loaded model; loading, admission and release are the
//! interpreter's.

pub mod decode;
pub mod image;
pub mod pixel;
pub mod reference;
pub mod sample;
pub mod text;
pub mod upscale;
