//! Records the self test through zluda_trace on the fake CUDA driver, then
//! replays the capture.
//!
//! Needs `libzluda_trace` and `libkernel_replay_mock` to be built already, and
//! skips itself if they are not. From the workspace root:
//! ```text
//! cargo build -p zluda_trace -p kernel_replay_mock
//! cargo test -p zluda_replay
//! ```
#![cfg(unix)]

use std::path::PathBuf;
use std::process::Command;

fn library(name: &str) -> Option<PathBuf> {
    // target/<profile>/deps/end_to_end-<hash> -> target/<profile>/lib<name>.so
    let mut path = std::env::current_exe().ok()?;
    path.pop();
    path.pop();
    path.push(format!("lib{name}.so"));
    path.exists().then_some(path)
}

fn replay(capture: &PathBuf, mock: &PathBuf, factor: &str, extra: &[&str]) -> (i32, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_zluda_replay"))
        .arg("run")
        .arg(capture)
        .arg("--cuda")
        .arg(mock)
        .args(extra)
        .env("MOCK_CUDA_FACTOR", factor)
        .output()
        .unwrap();
    (
        output.status.code().unwrap(),
        String::from_utf8_lossy(&output.stdout).into_owned(),
    )
}

#[test]
fn record_through_trace_and_replay() {
    let (Some(trace), Some(mock)) = (library("zluda_trace"), library("kernel_replay_mock")) else {
        eprintln!("skipped: build zluda_trace and kernel_replay_mock first");
        return;
    };
    for no_sync_read in ["0", "1"] {
        let capture = std::env::temp_dir().join(format!(
            "zluda_replay_e2e_{}_{}",
            std::process::id(),
            no_sync_read
        ));
        std::fs::remove_dir_all(&capture).ok();
        let status = Command::new(env!("CARGO_BIN_EXE_zluda_replay"))
            .args(["selftest", "--cuda"])
            .arg(&trace)
            .env("ZLUDA_CUDA_LIB", &mock)
            .env("ZLUDA_CAPTURE_DIR", &capture)
            .env("MOCK_CUDA_NO_SYNC_READ", no_sync_read)
            .env_remove("ZLUDA_LOG_DIR")
            .output()
            .unwrap()
            .status;
        assert!(status.success());

        let (code, output) = replay(&capture, &mock, "2", &[]);
        assert_eq!(code, 0, "{output}");
        assert!(output.contains("1 exact"), "{output}");

        let (code, output) = replay(&capture, &mock, "2.00001", &[]);
        assert_eq!(code, 0, "{output}");
        assert!(output.contains("1 within tolerance"), "{output}");

        let (code, output) = replay(&capture, &mock, "2.00001", &["--exact"]);
        assert_eq!(code, 1, "{output}");

        let (code, output) = replay(&capture, &mock, "2.5", &[]);
        assert_eq!(code, 1, "{output}");
        assert!(output.contains("MISMATCH"), "{output}");

        std::fs::remove_dir_all(&capture).ok();
    }
}
