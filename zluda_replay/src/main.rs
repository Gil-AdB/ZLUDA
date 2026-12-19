mod cuda;
mod selftest;

use kernel_replay::diff::Tolerance;
use kernel_replay::format::{CaptureInfo, Launch, RegionKind, Store};
use kernel_replay::replay::{replay_launch, LaunchReport, Options, Status};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const USAGE: &str = "\
Replays kernel launches captured by zluda_trace and compares the results.

USAGE:
    zluda_replay list <CAPTURE_DIR>
    zluda_replay run <CAPTURE_DIR> [OPTIONS]
    zluda_replay selftest [--cuda <PATH>] [--device <N>]

A capture is recorded by running an application under zluda_trace with the
environment variable ZLUDA_CAPTURE=1 (or ZLUDA_CAPTURE_DIR=<dir>).

OPTIONS for run:
    --cuda <PATH>          CUDA driver library to replay on
                           (default: the system nvcuda.dll on Windows,
                           libcuda.so.1 on Linux)
    --device <N>           CUDA device ordinal (default: 0)
    --kernel <TEXT>        Replay only kernels whose name contains TEXT
    --launch <SEQ>         Replay only the launch with this sequence number
    --rtol <X>             Relative tolerance for floats (default: 1e-4)
    --atol <X>             Absolute tolerance for floats (default: 1e-6)
    --exact                Treat every difference as a mismatch
    --relocate-embedded    Also rewrite pointers stored inside input memory
    --relocate-globals     Like --relocate-embedded, but only inside module
                           globals (pointer tables in constant memory)
    --relocate-align N     With --relocate-embedded, only rewrite values that are
                           a multiple of N (fewer floats mistaken for pointers)
    --kernel-params        Pass arguments as kernelParams (one pointer each,
                           layout from the PTX) instead of a packed buffer
    --json <FILE>          Write a machine readable report
    --from <SEQ>           Only launches from this one on
    --same-addresses       Give allocations their recorded addresses where the
                           driver allows (ZLUDA 32-bit: sets
                           ZLUDA_32BIT_ADDRESS_BASE), so stored pointers need
                           no rewriting. Combine with --relocate-embedded for
                           pointers to module globals
    --pad <MIB>            Keep this much device memory allocated during the
                           replay, so allocations land away from their recorded
                           addresses (a control for relocation mistakes)
    --dump <DIR>           Save the replayed contents of every region that
                           differs, as <DIR>/<SEQ>_region<ID>.bin
    --time <N>             Time each launch on the GPU, then restore its input
                           memory and time it N more times; prints the median
                           and a summary of the slowest kernels (use N >= 4 on
                           AMD, where single timings are noisy)

selftest runs a small built-in kernel and checks its output. Run it under
zluda_trace with ZLUDA_CAPTURE=1 to produce a minimal capture.

EXIT CODE:
    0  every replayed launch matched
    1  at least one launch mismatched
    2  at least one launch could not be replayed, or another error
";

// On Windows a bare "nvcuda.dll" is searched in the application directory
// first. zluda_replay.exe ships next to ZLUDA's nvcuda.dll, so on an NVIDIA
// machine the bare name would load ZLUDA instead of the NVIDIA driver. The
// full system path avoids that, and zluda.exe still redirects it because it
// matches loads by file name. A 32-bit process gets SysWOW64 through WOW64
// file system redirection.
fn default_cuda_library() -> String {
    if cfg!(windows) {
        let system_root = std::env::var("SystemRoot").unwrap_or_else(|_| r"C:\Windows".to_string());
        format!(r"{system_root}\System32\nvcuda.dll")
    } else {
        "libcuda.so.1".to_string()
    }
}

struct RunArgs {
    capture: PathBuf,
    cuda: String,
    device: i32,
    kernel: Option<String>,
    launch: Option<u64>,
    from: Option<u64>,
    options: Options,
    json: Option<PathBuf>,
    dump: Option<PathBuf>,
    pad_mib: u64,
}

fn parse<T: std::str::FromStr>(flag: &str, value: Option<String>) -> Result<T, String> {
    let value = value.ok_or_else(|| format!("{flag} needs a value"))?;
    value
        .parse()
        .map_err(|_| format!("invalid value {value:?} for {flag}"))
}

fn parse_run_args(mut args: impl Iterator<Item = String>) -> Result<RunArgs, String> {
    let mut capture = None;
    let mut result = RunArgs {
        capture: PathBuf::new(),
        cuda: default_cuda_library(),
        device: 0,
        kernel: None,
        launch: None,
        from: None,
        options: Options::default(),
        json: None,
        dump: None,
        pad_mib: 0,
    };
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--cuda" => result.cuda = parse(&arg, args.next())?,
            "--device" => result.device = parse(&arg, args.next())?,
            "--kernel" => result.kernel = Some(parse(&arg, args.next())?),
            "--launch" => result.launch = Some(parse(&arg, args.next())?),
            "--rtol" => result.options.tolerance.rtol = parse(&arg, args.next())?,
            "--atol" => result.options.tolerance.atol = parse(&arg, args.next())?,
            "--exact" => result.options.tolerance = Tolerance::EXACT,
            "--relocate-embedded" => result.options.relocate_embedded = true,
            "--relocate-globals" => {
                result.options.relocate_embedded = true;
                result.options.relocate_globals_only = true;
            }
            "--relocate-align" => result.options.relocate_align = parse(&arg, args.next())?,
            "--kernel-params" => result.options.kernel_params = true,
            "--json" => result.json = Some(PathBuf::from(parse::<String>(&arg, args.next())?)),
            "--from" => result.from = Some(parse(&arg, args.next())?),
            "--same-addresses" => result.options.same_addresses = true,
            "--pad" => result.pad_mib = parse(&arg, args.next())?,
            "--time" => {
                result.options.time = true;
                result.options.time_repeats = parse(&arg, args.next())?;
            }
            "--dump" => {
                result.dump = Some(PathBuf::from(parse::<String>(&arg, args.next())?));
                result.options.keep_actual = true;
            }
            flag if flag.starts_with("--") => return Err(format!("unknown option {flag}")),
            _ if capture.is_none() => capture = Some(PathBuf::from(arg)),
            _ => return Err(format!("unexpected argument {arg:?}")),
        }
    }
    result.capture = capture.ok_or("missing capture directory")?;
    Ok(result)
}

fn open(capture: &Path) -> Result<(Store, CaptureInfo, Vec<Launch>), String> {
    let (store, info) =
        Store::open(capture).map_err(|e| format!("opening {}: {e}", capture.display()))?;
    let launches = store
        .launches()
        .map_err(|e| format!("reading launches: {e}"))?;
    Ok((store, info, launches))
}

fn list(capture: &Path) -> Result<ExitCode, String> {
    let (_, info, launches) = open(capture)?;
    println!(
        "{}: {} launches, {}-bit pointers, recorded from {}",
        capture.display(),
        launches.len(),
        info.pointer_size as u32 * 8,
        info.executable
    );
    println!(
        "{:>6}  {:>7}  {:>10}  {:>10}  {:>4}  kernel",
        "seq", "regions", "input", "changed", "tex"
    );
    for launch in &launches {
        let total: u64 = launch.regions.iter().map(|r| r.size).sum();
        let changed: u64 = launch
            .regions
            .iter()
            .filter(|r| r.is_output())
            .map(|r| r.size)
            .sum();
        let globals = launch
            .regions
            .iter()
            .filter(|r| matches!(r.kind, RegionKind::Global { .. }))
            .count();
        let mut flags = String::new();
        if globals > 0 {
            flags.push_str(&format!(" [{globals} globals]"));
        }
        if launch.result != 0 {
            flags.push_str(&format!(" [failed: {}]", launch.result));
        }
        if launch.regions.iter().any(|r| r.error.is_some()) {
            flags.push_str(" [incomplete]");
        }
        println!(
            "{:>6}  {:>7}  {:>10}  {:>10}  {:>4}  {}{}",
            launch.seq,
            launch.regions.len(),
            human_size(total),
            human_size(changed),
            launch.textures.len(),
            launch.kernel,
            flags
        );
    }
    Ok(ExitCode::SUCCESS)
}

fn human_size(bytes: u64) -> String {
    if bytes >= 1 << 20 {
        format!("{:.1} MiB", bytes as f64 / (1 << 20) as f64)
    } else if bytes >= 1 << 10 {
        format!("{:.1} KiB", bytes as f64 / (1 << 10) as f64)
    } else {
        format!("{bytes} B")
    }
}

fn print_report(report: &LaunchReport) {
    let status = match report.status {
        Status::Exact => "exact",
        Status::WithinTolerance => "within tolerance",
        Status::Mismatch => "MISMATCH",
        Status::Error => "ERROR",
    };
    match report.gpu_us_median {
        Some(us) => println!(
            "{:>6}  {:<16} {:>9.1} us  {}",
            report.seq, status, us, report.kernel
        ),
        None => println!("{:>6}  {:<16}  {}", report.seq, status, report.kernel),
    }
    if let Some(error) = &report.error {
        println!("          {error}");
    }
    for diff in &report.regions {
        println!(
            "          region {} ({}{}): {} words mismatched, {} within tolerance, max error {:e}",
            diff.region,
            human_size(diff.size),
            if diff.is_output { ", output" } else { "" },
            diff.words_mismatched,
            diff.words_within_tolerance,
            diff.max_abs_error
        );
        for sample in &diff.samples {
            println!(
                "            +{:#010x}: expected {:#010x} ({:e}), got {:#010x} ({:e})",
                sample.offset,
                sample.expected,
                f32::from_bits(sample.expected),
                sample.actual,
                f32::from_bits(sample.actual)
            );
        }
    }
    if report.no_recorded_output && report.status != Status::Error {
        println!("          note: the recorded launch changed no memory");
    }
    if report.embedded_pointer_candidates > 0
        && !report.embedded_pointers_relocated
        && matches!(report.status, Status::Mismatch | Status::Error)
    {
        println!(
            "          note: {} words of input memory look like device pointers, try --relocate-embedded",
            report.embedded_pointer_candidates
        );
    }
    for note in &report.notes {
        println!("          note: {note}");
    }
}

#[derive(serde::Serialize)]
struct JsonReport<'a> {
    capture: String,
    cuda_library: &'a str,
    device: &'a str,
    exact: usize,
    within_tolerance: usize,
    mismatched: usize,
    errors: usize,
    launches: &'a [LaunchReport],
}

fn run(args: RunArgs) -> Result<ExitCode, String> {
    let (store, info, launches) = open(&args.capture)?;
    if info.pointer_size as usize != std::mem::size_of::<usize>() {
        return Err(format!(
            "the capture comes from a {}-bit process, replay it with the {}-bit zluda_replay",
            info.pointer_size as u32 * 8,
            info.pointer_size as u32 * 8
        ));
    }
    let selected = launches
        .iter()
        .filter(|l| args.launch.is_none_or(|seq| l.seq == seq))
        .filter(|l| args.from.is_none_or(|seq| l.seq >= seq))
        .filter(|l| args.kernel.as_ref().is_none_or(|k| l.kernel.contains(k)))
        .collect::<Vec<_>>();
    if selected.is_empty() {
        return Err("no launches to replay".to_string());
    }
    if args.options.same_addresses {
        // ZLUDA's 32-bit memory is a 512 MiB window. Start its addresses a
        // little below the lowest recorded allocation, leaving room for the
        // module's globals, which are allocated first.
        const GLOBALS_ROOM: u64 = 16 << 20;
        let lowest = selected
            .iter()
            .flat_map(|l| &l.regions)
            .filter(|r| matches!(r.kind, kernel_replay::format::RegionKind::Alloc))
            .map(|r| r.addr)
            .min()
            .unwrap_or(0);
        let base = lowest.saturating_sub(GLOBALS_ROOM) & !0xffff;
        if base > 0 && std::env::var_os("ZLUDA_32BIT_ADDRESS_BASE").is_none() {
            println!("ZLUDA 32-bit addresses start at {base:#x}");
            // SAFETY: no other threads yet
            unsafe { std::env::set_var("ZLUDA_32BIT_ADDRESS_BASE", format!("{base:#x}")) };
        }
    }
    let mut driver = cuda::Cuda::new(&args.cuda, args.device)?;
    println!("Replaying on {} ({})", driver.device_name, args.cuda);
    // Moves every replayed allocation away from its recorded address. Replayed
    // on the recording GPU, relocation mistakes then show up as mismatches.
    let _pad = if args.pad_mib > 0 {
        Some(kernel_replay::replay::Driver::alloc(
            &mut driver,
            args.pad_mib * 1024 * 1024,
        )?)
    } else {
        None
    };
    let mut reports = Vec::with_capacity(selected.len());
    for launch in selected {
        let mut report = replay_launch(&store, &info, launch, &mut driver, args.options);
        print_report(&report);
        if let Some(dir) = &args.dump {
            for (region, data) in report.actual.drain(..) {
                std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
                let file = dir.join(format!("{:06}_region{region}.bin", report.seq));
                std::fs::write(&file, data).map_err(|e| format!("{}: {e}", file.display()))?;
            }
        }
        reports.push(report);
    }
    let count = |status: Status| reports.iter().filter(|r| r.status == status).count();
    let (exact, within, mismatched, errors) = (
        count(Status::Exact),
        count(Status::WithinTolerance),
        count(Status::Mismatch),
        count(Status::Error),
    );
    println!(
        "\n{} launches: {exact} exact, {within} within tolerance, {mismatched} mismatched, {errors} errors",
        reports.len()
    );
    print_time_summary(&reports);
    if let Some(path) = &args.json {
        let json = JsonReport {
            capture: args.capture.display().to_string(),
            cuda_library: &args.cuda,
            device: &driver.device_name,
            exact,
            within_tolerance: within,
            mismatched,
            errors,
            launches: &reports,
        };
        let text = serde_json::to_string_pretty(&json).map_err(|e| e.to_string())?;
        std::fs::write(path, text).map_err(|e| format!("writing {}: {e}", path.display()))?;
    }
    Ok(if errors > 0 {
        ExitCode::from(2)
    } else if mismatched > 0 {
        ExitCode::from(1)
    } else {
        ExitCode::SUCCESS
    })
}

/// GPU time per kernel over all its replayed launches, slowest first
fn print_time_summary(reports: &[LaunchReport]) {
    let mut kernels: BTreeMap<&str, (u32, f64)> = BTreeMap::new();
    for report in reports {
        if let Some(us) = report.gpu_us_median {
            let entry = kernels.entry(&report.kernel).or_default();
            entry.0 += 1;
            entry.1 += us;
        }
    }
    if kernels.is_empty() {
        return;
    }
    let mut kernels = kernels.into_iter().collect::<Vec<_>>();
    kernels.sort_by(|a, b| b.1 .1.total_cmp(&a.1 .1));
    println!("\nGPU time per kernel (median run of each launch):");
    for (kernel, (launches, us)) in kernels.iter().take(40) {
        println!(
            "  {:10.1} us total {launches:6} launches {:9.1} us each  {kernel}",
            us,
            us / *launches as f64
        );
    }
}

fn selftest(mut args: impl Iterator<Item = String>) -> Result<ExitCode, String> {
    let mut cuda = default_cuda_library();
    let mut device = 0;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--cuda" => cuda = parse(&arg, args.next())?,
            "--device" => device = parse(&arg, args.next())?,
            _ => return Err(format!("unexpected argument {arg:?}")),
        }
    }
    let mut driver = cuda::Cuda::new(&cuda, device)?;
    println!("Running self test on {} ({cuda})", driver.device_name);
    selftest::run(&mut driver)?;
    println!("Self test passed");
    Ok(ExitCode::SUCCESS)
}

fn main() -> ExitCode {
    let mut args = std::env::args().skip(1);
    let result = match args.next().as_deref() {
        Some("list") => match (args.next(), args.next()) {
            (Some(capture), None) => list(Path::new(&capture)),
            _ => Err("list takes exactly one capture directory".to_string()),
        },
        Some("run") => parse_run_args(args).and_then(run),
        Some("selftest") => selftest(args),
        Some("--help") | Some("-h") | Some("help") => {
            print!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        _ => {
            eprint!("{USAGE}");
            return ExitCode::from(2);
        }
    };
    match result {
        Ok(code) => code,
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::from(2)
        }
    }
}
