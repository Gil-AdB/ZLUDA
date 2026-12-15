//! Record CUDA kernel launches together with the device memory they can see,
//! then replay them on another driver and compare the results.
//!
//! The intended workflow is differential testing of ZLUDA against a real NVIDIA
//! driver:
//! * `zluda_trace` (with `ZLUDA_CAPTURE=1`) uses [`record::Recorder`] to write a
//!   capture directory while an application runs on the reference driver
//! * `zluda_replay` uses [`replay::replay_launch`] to run every captured launch
//!   on the driver under test and [`diff`] to compare the memory afterwards
//!
//! Nothing in this crate talks to CUDA directly. The recorder reads device
//! memory through [`record::Device`] and the replayer drives the GPU through
//! [`replay::Driver`], so both can be tested without a GPU.

pub mod diff;
pub mod format;
pub mod ptx_params;
pub mod record;
pub mod replay;
