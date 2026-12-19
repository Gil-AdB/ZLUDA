// Prevent the console window from appearing when running the server on Windows
#![windows_subsystem = "windows"]

use cuda_macros::cuda_function_declarations;
use cuda_types::cuda::*;
use dark_api::FunctionArgInfo;
use rkyv::{
    rend::{u32_le, u64_le},
    Archive, Portable, Serialize,
};
use rustc_hash::FxHashMap;
use slab::Slab;
use std::{
    collections::BTreeMap,
    ffi::{c_void, CStr},
    mem,
    ops::Range,
    ptr,
    rc::Rc,
};
use windows::Win32::System::Threading::*;
use zluda_server_common::*;

struct State {
    ctx: CUcontext,
    device: i32,
    handles: HandlePool,
    devmemory: Allocator,
    modules: ModuleLaunchData,
    /// Texture reference state last passed to the driver, by handle
    texrefs: FxHashMap<u32, TexrefState>,
    /// False when nothing was queued on the GPU since the last wait
    gpu_busy: bool,
    /// Pinned memory for asynchronous uploads, allocated on first use (null
    /// if that failed) and the bytes of it the queued uploads still read
    staging: Option<*mut u8>,
    staging_used: usize,
    /// Launches since the GPU was last given the queued work, see
    /// `FastSettings::flush_every`
    unflushed: u32,
    /// `FastSettings::texref`: a texture object for every binding used
    texobjects: FxHashMap<TexObjectKey, CUtexObject>,
    /// Mapped host memory and kernel for `FastSettings::download`, set up on
    /// first use (None inside if that failed)
    readback: Option<Option<Readback>>,
    profiler: Option<Profiler>,
    stats: Stats,
}

/// HIP on Windows keeps launches in a software queue and only hands them to
/// the GPU when something waits, or now and then in chunks. Each hand-off
/// costs ~73 us of GPU time on an RX 9070 XT, and every wait for the GPU
/// costs one, so a download after a wait for queued work costs two.
///
/// `ZLUDA_32BIT_FAST`, a comma separated list of the following. `download`
/// and `texref` are on by default, `nodownload`, `notexref` and `none` turn
/// them off (Arkham Origins, High PhysX, RX 9070 XT: 55 fps average, 41
/// minimum without them; 60 average, the frame cap, and 58 minimum with them)
/// * `download`: downloads of up to `READBACK_SIZE` bytes are done by a small
///   kernel that writes the data and then a flag into mapped host memory,
///   with one hand-off, while the server spins on the flag. The kernel runs
///   in order with the work before it, so the wait before downloads (see
///   `SyncSettings`) is left out, unless `ZLUDA_32BIT_SYNC` names `download`
/// * `flush` or `flush=N`: hand queued work to the GPU after every N launches
///   (default 16), so it runs while the game goes on. No faster in Arkham
///   Origins, and without `texref` there it makes cloth explode
/// * `texref`: bind textures without `cuTexRefSetAddress`, which waits for
///   all queued GPU work (~75 us or more, PhysX binds ~3000 times a second).
///   The server creates a texture object per binding once and writes its
///   handle into the texture reference's `textureReference` in GPU memory
///   with a queued upload, so launches see the bindings they were queued with
struct FastSettings {
    download: bool,
    flush_every: u32,
    texref: bool,
}

impl FastSettings {
    fn get() -> &'static FastSettings {
        static SETTINGS: std::sync::OnceLock<FastSettings> = std::sync::OnceLock::new();
        SETTINGS.get_or_init(|| {
            let mut settings = FastSettings {
                download: true,
                flush_every: 0,
                texref: true,
            };
            let text = std::env::var("ZLUDA_32BIT_FAST").unwrap_or_default();
            for word in text
                .split(',')
                .map(str::trim)
                .filter(|w| !w.is_empty() && *w != "0")
            {
                match word.split_once('=') {
                    None if word == "download" => settings.download = true,
                    None if word == "texref" => settings.texref = true,
                    None if word == "nodownload" => settings.download = false,
                    None if word == "notexref" => settings.texref = false,
                    None if word == "none" => {
                        settings.download = false;
                        settings.texref = false;
                        settings.flush_every = 0;
                    }
                    None if word == "flush" => settings.flush_every = 16,
                    Some(("flush", n)) if n.parse::<u32>().is_ok() => {
                        settings.flush_every = n.parse().unwrap()
                    }
                    _ => eprintln!("zluda64_server: ignoring {word:?} in ZLUDA_32BIT_FAST"),
                }
            }
            settings
        })
    }
}

const READBACK_SIZE: usize = 1024 * 1024;
/// Data starts after the flag, on its own cache lines
const READBACK_DATA: usize = 256;

struct Readback {
    host: *mut u8,
    device: CUdeviceptr,
    kernel: CUfunction,
    seq: u32,
}

const READBACK_PTX: &str = "
.version 6.5
.target sm_30
.address_size 64
.visible .entry zluda_readback(.param .u64 host, .param .u64 src, .param .u32 len, .param .u32 seq)
{
    .reg .u64 %rh; .reg .u64 %rs; .reg .u64 %a; .reg .u64 %b; .reg .u64 %x;
    .reg .u32 %i; .reg .u32 %n; .reg .u32 %len; .reg .u32 %s; .reg .u32 %v; .reg .u16 %h; .reg .pred %p;
    ld.param.u64 %rh, [host]; ld.param.u64 %rs, [src]; ld.param.u32 %len, [len]; ld.param.u32 %s, [seq];
    add.u64 %rh, %rh, 256;
    mov.u32 %i, %tid.x;
    cvt.u64.u32 %x, %len; or.b64 %x, %x, %rs; and.b64 %x, %x, 3;
    setp.ne.u64 %p, %x, 0; @%p bra BYTES;
    shr.u32 %n, %len, 2;
WORDS:
    setp.ge.u32 %p, %i, %n; @%p bra DONE;
    mul.wide.u32 %a, %i, 4; add.u64 %b, %rs, %a; ld.global.u32 %v, [%b];
    add.u64 %b, %rh, %a; st.global.u32 [%b], %v;
    add.u32 %i, %i, 1024; bra WORDS;
BYTES:
    setp.ge.u32 %p, %i, %len; @%p bra DONE;
    cvt.u64.u32 %a, %i; add.u64 %b, %rs, %a; ld.global.u8 %h, [%b];
    add.u64 %b, %rh, %a; st.global.u8 [%b], %h;
    add.u32 %i, %i, 1024; bra BYTES;
DONE:
    membar.sys;
    bar.sync 0;
    mov.u32 %i, %tid.x; setp.ne.u32 %p, %i, 0; @%p bra END;
    sub.u64 %rh, %rh, 256;
    st.volatile.global.u32 [%rh], %s;
END:
    ret;
}
\0";

impl Readback {
    fn new() -> Result<Self, CUerror> {
        let mut host = ptr::null_mut();
        // CU_MEMHOSTALLOC_DEVICEMAP
        unsafe { cuMemHostAlloc(&mut host, READBACK_DATA + READBACK_SIZE, 2) }?;
        let mut device = unsafe { mem::zeroed() };
        unsafe { cuMemHostGetDevicePointer_v2(&mut device, host, 0) }?;
        let mut module = unsafe { mem::zeroed() };
        unsafe { cuModuleLoadData(&mut module, READBACK_PTX.as_ptr().cast()) }?;
        let mut kernel = unsafe { mem::zeroed() };
        unsafe { cuModuleGetFunction(&mut kernel, module, c"zluda_readback".as_ptr()) }?;
        unsafe { ptr::write_volatile(host.cast::<u32>(), 0) };
        Ok(Readback {
            host: host.cast(),
            device,
            kernel,
            seq: 0,
        })
    }

    /// Copies `len` bytes at `src` into `out` once the work queued on
    /// `stream` before it is done
    fn read(
        &mut self,
        stream: CUstream,
        src: CUdeviceptr_v2,
        out: &mut [u8],
    ) -> Result<(), CUerror> {
        self.seq = self.seq.wrapping_add(1).max(1);
        let mut host = self.device.0 as u64;
        let mut src = src.0 as u64;
        let mut len = out.len() as u32;
        let mut seq = self.seq;
        let mut params = [
            ptr::from_mut(&mut host).cast::<c_void>(),
            ptr::from_mut(&mut src).cast(),
            ptr::from_mut(&mut len).cast(),
            ptr::from_mut(&mut seq).cast(),
        ];
        unsafe {
            cuLaunchKernel(
                self.kernel,
                1,
                1,
                1,
                1024,
                1,
                1,
                0,
                stream,
                params.as_mut_ptr(),
                ptr::null_mut(),
            )
        }?;
        // Hands the queued work to the GPU, the answer (not ready) is ignored
        let _ = unsafe { cuStreamQuery(stream) };
        let flag = self.host.cast::<u32>();
        let start = std::time::Instant::now();
        loop {
            if unsafe { ptr::read_volatile(flag) } == self.seq {
                break;
            }
            std::hint::spin_loop();
            if start.elapsed().as_secs() >= 2 {
                // Something failed on the GPU: let the driver say what
                unsafe { cuStreamSynchronize(stream) }?;
                if unsafe { ptr::read_volatile(flag) } != self.seq {
                    return Err(CUerror::UNKNOWN);
                }
                break;
            }
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
        unsafe {
            ptr::copy_nonoverlapping(self.host.add(READBACK_DATA), out.as_mut_ptr(), out.len())
        };
        Ok(())
    }
}

/// Uploads from pageable memory take ~75 us each on the RX 9070 XT, because
/// the driver waits for the copy; from pinned memory ~8 us
const STAGING_SIZE: usize = 16 * 1024 * 1024;

#[derive(Default)]
struct TexrefState {
    address: Option<(u32, u32, u32)>,
    format: Option<(u32, i32)>,
    flags: Option<u32>,
    /// `FastSettings::texref`: address of the texture reference's
    /// `textureReference` in GPU memory, None if unknown
    global: Option<CUdeviceptr_v2>,
    /// The texture object whose handle was last written there
    written: Option<CUtexObject>,
}

/// Offset of `textureObject` in HIP's `textureReference` (17 four byte
/// fields, then the 8 byte aligned handle), the only field ZLUDA's texture
/// functions read
const TEXREF_OBJECT_OFFSET: u64 = 72;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct TexObjectKey {
    address: u64,
    bytes: u32,
    format: (u32, i32),
    flags: u32,
}

#[derive(Clone, Copy)]
enum WaitReason {
    Setting,
    Free,
    Texref,
    Staging,
}

/// Counters written to the file named by `ZLUDA_32BIT_STATS` every few
/// seconds, to see where the server spends its time
struct Stats {
    path: Option<std::path::PathBuf>,
    start: std::time::Instant,
    last_write: std::time::Instant,
    calls: BTreeMap<&'static str, u64>,
    /// Per reason: waits, waits skipped because the GPU was idle, microseconds
    waits: [(u64, u64, u64); 4],
    staged_uploads: u64,
    /// `FastSettings`: downloads through the readback kernel and their
    /// microseconds, hand-offs of queued launches
    readbacks: (u64, u64),
    flushes: u64,
    texobjects_created: u64,
    texobjects_destroyed: u64,
    texref_fast: u64,
    texref_applied: u64,
    texref_skipped: u64,
    /// GPU time of each kernel with `ZLUDA_32BIT_PROFILE`: launches, ms
    kernels: FxHashMap<Rc<str>, (u64, f64)>,
    kernel_ms: f64,
}

/// With `ZLUDA_32BIT_STATS` and `ZLUDA_32BIT_PROFILE` set, every launch is
/// bracketed by two events and its GPU time added up per kernel
struct Profiler {
    free_events: Vec<CUevent>,
    /// Launches whose events have not been read yet, in launch order
    pending: std::collections::VecDeque<(Rc<str>, CUevent, CUevent)>,
}

impl Profiler {
    fn enabled() -> bool {
        std::env::var_os("ZLUDA_32BIT_STATS").is_some()
            && std::env::var_os("ZLUDA_32BIT_PROFILE").is_some_and(|v| !v.is_empty() && v != "0")
    }

    fn event(&mut self) -> Result<CUevent, CUerror> {
        if let Some(event) = self.free_events.pop() {
            return Ok(event);
        }
        let mut event = unsafe { mem::zeroed() };
        unsafe { cuEventCreate(&mut event, 0) }?;
        Ok(event)
    }

    /// Adds up the launches that finished. `idle` says that all of them did
    fn collect(&mut self, stats: &mut Stats, idle: bool) {
        while let Some((_, _, end)) = self.pending.front() {
            if !idle && unsafe { cuEventQuery(*end) }.is_err() {
                break;
            }
            let (name, start, end) = self.pending.pop_front().unwrap();
            let mut ms = 0f32;
            if unsafe { cuEventElapsedTime(&mut ms, start, end) }.is_ok() {
                let entry = stats.kernels.entry(name).or_default();
                entry.0 += 1;
                entry.1 += ms as f64;
                stats.kernel_ms += ms as f64;
            }
            self.free_events.push(start);
            self.free_events.push(end);
        }
    }
}

impl Stats {
    fn new() -> Self {
        let now = std::time::Instant::now();
        let path: Option<std::path::PathBuf> =
            std::env::var_os("ZLUDA_32BIT_STATS").map(Into::into);
        // A new run starts a new series
        if let Some(path) = &path {
            let mut series = path.clone().into_os_string();
            series.push(".csv");
            let _ = std::fs::remove_file(series);
        }
        Stats {
            path,
            start: now,
            last_write: now,
            calls: BTreeMap::new(),
            waits: [(0, 0, 0); 4],
            staged_uploads: 0,
            readbacks: (0, 0),
            flushes: 0,
            texobjects_created: 0,
            texobjects_destroyed: 0,
            texref_fast: 0,
            texref_applied: 0,
            texref_skipped: 0,
            kernels: FxHashMap::default(),
            kernel_ms: 0.0,
        }
    }

    fn call(&mut self, opcode: Option<Opcode>) {
        let Some(path) = &self.path else {
            return;
        };
        let name = opcode.map_or("unknown", Into::into);
        *self.calls.entry(name).or_default() += 1;
        if self.last_write.elapsed().as_secs() < 5 {
            return;
        }
        self.last_write = std::time::Instant::now();
        let mut text = format!("seconds {}\n", self.start.elapsed().as_secs());
        for (reason, (waits, skipped, micros)) in ["setting", "free", "texref", "staging full"]
            .iter()
            .zip(self.waits)
        {
            text += &format!(
                "wait {reason}: {waits} waits, {skipped} skipped (GPU idle), {} ms\n",
                micros / 1000
            );
        }
        text += &format!(
            "texref changes: {} applied, {} skipped (unchanged or unbind)\n",
            self.texref_applied, self.texref_skipped
        );
        text += &format!("uploads through pinned memory: {}\n", self.staged_uploads);
        text += &format!(
            "downloads through the readback kernel: {}, {} ms; flushes: {}\n",
            self.readbacks.0,
            self.readbacks.1 / 1000,
            self.flushes
        );
        text += &format!(
            "texture bindings without the driver: {}, texture objects created: {}, destroyed: {}\n",
            self.texref_fast, self.texobjects_created, self.texobjects_destroyed
        );
        if !self.kernels.is_empty() {
            text += &format!("kernel GPU time: {:.0} ms\n", self.kernel_ms);
            let mut kernels = self.kernels.iter().collect::<Vec<_>>();
            kernels.sort_by(|a, b| b.1 .1.total_cmp(&a.1 .1));
            for (name, (launches, ms)) in kernels.iter().take(60) {
                text += &format!(
                    "  {ms:10.1} ms {launches:9} launches {:8.1} us/launch  {name}\n",
                    ms * 1000.0 / *launches as f64
                );
            }
        }
        for (name, count) in &self.calls {
            text += &format!("{name} {count}\n");
        }
        let _ = std::fs::write(path, text);
        // The same totals over time, to tell the menus from the benchmark
        let mut series = path.clone().into_os_string();
        series.push(".csv");
        let new_file = !std::path::Path::new(&series).exists();
        if let Ok(mut file) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&series)
        {
            use std::io::Write;
            if new_file {
                let _ = writeln!(
                    file,
                    "seconds,calls,launches,copy_waits,copy_wait_ms,texref_waits,texref_wait_ms,free_wait_ms,texref_applied,texref_skipped,kernel_gpu_ms"
                );
            }
            let [setting, free, texref, _] = self.waits;
            let _ = writeln!(
                file,
                "{},{},{},{},{},{},{},{},{},{},{:.0}",
                self.start.elapsed().as_secs(),
                self.calls.values().sum::<u64>(),
                self.calls.get("cuLaunchKernel").copied().unwrap_or(0),
                setting.0,
                setting.2 / 1000,
                texref.0,
                texref.2 / 1000,
                free.2 / 1000,
                self.texref_applied,
                self.texref_skipped,
                self.kernel_ms
            );
        }
    }
}

struct HandlePool {
    handles: Slab<usize>,
}

impl HandlePool {
    const OFFSET: u32 = 512 * 1024 * 1024;

    fn new() -> Self {
        Self {
            handles: Slab::new(),
        }
    }

    fn insert<T: Sized>(&mut self, handle: *mut T) -> u32 {
        (self.handles.insert(handle as usize) as u32) + Self::OFFSET
    }

    fn get<T: Sized>(&self, id: u32) -> Result<*mut T, CUerror> {
        if id == 0 {
            return Ok(ptr::null_mut());
        }
        let idx = id.checked_sub(Self::OFFSET).ok_or(CUerror::INVALID_VALUE)? as usize;
        self.handles
            .get(idx)
            .map(|&handle| handle as *mut T)
            .ok_or(CUerror::INVALID_VALUE)
    }

    fn remove<T: Sized>(&mut self, id: u32) -> Result<*mut T, CUerror> {
        if id == 0 {
            return Err(CUerror::INVALID_VALUE);
        }
        let idx = id.checked_sub(Self::OFFSET).ok_or(CUerror::INVALID_VALUE)? as usize;
        self.handles
            .try_remove(idx)
            .map(|handle| handle as *mut T)
            .ok_or(CUerror::INVALID_VALUE)
    }
}

struct ModuleLaunchData {
    dark_api: dark_api::zluda32::Zluda32Internal,
    modules: FxHashMap<CUmodule, Module>,
    functions: FxHashMap<CUfunction, Function>,
}

impl ModuleLaunchData {
    fn new() -> Result<Self, CUerror> {
        let mut zluda32_ptr = unsafe { mem::zeroed() };
        unsafe { cuGetExportTable(&mut zluda32_ptr, &dark_api::zluda32::Zluda32Internal::GUID) }?;
        let zluda32 = unsafe { dark_api::zluda32::Zluda32Internal::new(zluda32_ptr) };
        Ok(Self {
            dark_api: zluda32,
            modules: FxHashMap::default(),
            functions: FxHashMap::default(),
        })
    }

    unsafe fn new_module(
        &mut self,
        devmemory: &mut Allocator,
        module: CUmodule,
    ) -> Result<(), CUerror> {
        let mut count = 0;
        self.dark_api.get_module_globals(
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
            &mut count,
            module,
        )?;
        let mut names = vec![mem::zeroed(); count as usize];
        let mut initializers = vec![mem::zeroed(); count as usize];
        let mut sizes = vec![mem::zeroed(); count as usize];
        let mut alignments = vec![mem::zeroed(); count as usize];
        self.dark_api.get_module_globals(
            names.as_mut_ptr(),
            initializers.as_mut_ptr(),
            sizes.as_mut_ptr(),
            alignments.as_mut_ptr(),
            &mut count,
            module,
        )?;
        let globals = (0..count as usize)
            .map(|i| {
                if alignments[i] > Allocator::ALLOCATION_UNIT {
                    return Err(CUerror::OUT_OF_MEMORY);
                }
                let initializer = std::slice::from_raw_parts(initializers[i], sizes[i] as usize);
                let allocation = devmemory.alloc_range(sizes[i])?;
                let devptr = devmemory.translate_range(allocation.clone())?;
                unsafe {
                    cuMemcpyHtoD_v2(
                        CUdeviceptr_v2(devptr),
                        initializer.as_ptr().cast(),
                        initializer.len(),
                    )
                }?;
                Ok::<_, CUerror>(Global {
                    name: unsafe { CStr::from_ptr(names[i].cast()) }
                        .to_string_lossy()
                        .into_owned(),
                    allocation,
                    size: sizes[i],
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let module_data = Module {
            globals: Rc::new(globals),
            texrefs: FxHashMap::default(),
        };
        self.modules.insert(module, module_data);
        Ok(())
    }
}

struct Module {
    globals: Rc<Vec<Global>>,
    texrefs: FxHashMap<Vec<u8>, u32>,
}

struct Global {
    name: String,
    allocation: Range<u32>,
    size: u32,
}

impl Global {
    fn address(&self) -> u32 {
        Allocator::address_of(self.allocation.start)
    }
}

struct Function {
    globals: Rc<Vec<Global>>,
    name: Rc<str>,
}

struct Allocator {
    start: Option<*mut c_void>,
    allocator: range_alloc::RangeAllocator<u32>,
    allocation_ends: BTreeMap<u32, u32>,
}

impl Allocator {
    // This should be at least a multiple of texture pitch
    // otherwise fluidmark fails in myserious ways
    // I could query at runtime, but it's hard to imagine a GPU
    // with larger pitch
    const ALLOCATION_UNIT: u32 = 256;
    const ALLOCATOR_SIZE: u32 = 512 * 1024 * 1024; // 512 MiB

    /// The 32-bit address of the first byte of the window. 0 unless set with
    /// `ZLUDA_32BIT_ADDRESS_BASE` (hex with 0x, or decimal). Replaying
    /// recorded kernels sets it so that allocations can get the addresses
    /// they had in the recording.
    fn address_base() -> u32 {
        static BASE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        *BASE.get_or_init(|| {
            let Ok(text) = std::env::var("ZLUDA_32BIT_ADDRESS_BASE") else {
                return 0;
            };
            let text = text.trim();
            let parsed = match text.strip_prefix("0x").or_else(|| text.strip_prefix("0X")) {
                Some(hex) => u32::from_str_radix(hex, 16),
                None => text.parse(),
            };
            match parsed {
                Ok(base)
                    if base % Self::ALLOCATION_UNIT == 0
                        && base.checked_add(Self::ALLOCATOR_SIZE).is_some() =>
                {
                    base
                }
                _ => {
                    eprintln!("zluda64_server: ignoring invalid ZLUDA_32BIT_ADDRESS_BASE {text:?}");
                    0
                }
            }
        })
    }

    fn address_of(unit: u32) -> u32 {
        Self::address_base() + unit * Self::ALLOCATION_UNIT
    }

    /// Allocation units from the start of the window, None for an address
    /// below the window
    fn unit_of(address: u32) -> Option<u32> {
        Some(address.checked_sub(Self::address_base())? / Self::ALLOCATION_UNIT)
    }

    /// The window's 64-bit address minus the address base: a kernel adds a
    /// 32-bit address to it
    fn kernel_base_ptr(&self) -> Result<*mut c_void, CUerror> {
        Ok(self
            .get_device_ptr()?
            .wrapping_byte_sub(Self::address_base() as usize))
    }

    fn new() -> Self {
        Self {
            start: None,
            allocator: range_alloc::RangeAllocator::new(
                // starting from 1 to avoid handing out null pointers
                1..Self::ALLOCATOR_SIZE / Self::ALLOCATION_UNIT,
            ),
            allocation_ends: BTreeMap::new(),
        }
    }

    fn get_or_allocate_device_ptr(&mut self) -> Result<*mut c_void, CUerror> {
        match self.start {
            Some(ptr) => Ok(ptr),
            None => {
                let mut dev_ptr = CUdeviceptr_v2(ptr::null_mut());
                unsafe { cuMemAlloc_v2(&mut dev_ptr, Self::ALLOCATOR_SIZE as usize) }?;
                self.start = Some(dev_ptr.0);
                Ok(dev_ptr.0)
            }
        }
    }

    fn get_device_ptr(&self) -> Result<*mut c_void, CUerror> {
        self.start.ok_or(CUerror::INVALID_VALUE)
    }

    fn alloc_range(&mut self, size: u32) -> Result<Range<u32>, CUerror> {
        self.get_or_allocate_device_ptr()?;
        let units = size.next_multiple_of(Self::ALLOCATION_UNIT) / Self::ALLOCATION_UNIT;
        // With an address base set (recording or replaying kernels), large
        // allocations are aligned like NVIDIA's driver aligns them, so that a
        // recording made through ZLUDA can be replayed on NVIDIA at the same
        // addresses
        const LARGE: u32 = 2 * 1024 * 1024;
        if Self::address_base() != 0 && size >= LARGE {
            let alignment = LARGE / Self::ALLOCATION_UNIT;
            let base_units = Self::address_base() / Self::ALLOCATION_UNIT;
            // Aligns the window offset, so the address base must be aligned too
            if base_units % alignment == 0 {
                return self
                    .allocator
                    .allocate_range_aligned(units, alignment)
                    .map_err(|_| CUerror::OUT_OF_MEMORY);
            }
        }
        self.allocator
            .allocate_range(units)
            .map_err(|_| CUerror::OUT_OF_MEMORY)
    }

    fn alloc(&mut self, size: u32) -> Result<u32, CUerror> {
        let offset = self.alloc_range(size)?;
        self.allocation_ends.insert(offset.start, offset.end);
        Ok(Self::address_of(offset.start))
    }

    fn free(&mut self, start: u32) -> Result<(), CUerror> {
        let start_in_units = Self::unit_of(start).ok_or(CUerror::INVALID_VALUE)?;
        let end = self
            .allocation_ends
            .remove(&start_in_units)
            .ok_or(CUerror::INVALID_VALUE)?;
        self.allocator.free_range(start_in_units..end);
        Ok(())
    }

    fn translate(&self, offset: u32) -> Result<*mut c_void, CUerror> {
        if offset == 0 {
            return Ok(ptr::null_mut());
        }
        let base_ptr = self.kernel_base_ptr()?;
        Ok(base_ptr.wrapping_byte_add(offset as usize))
    }

    fn translate_range(&self, range: Range<u32>) -> Result<*mut c_void, CUerror> {
        let base_ptr = self.get_device_ptr()?;
        Ok(base_ptr.wrapping_byte_add(range.start as usize * Self::ALLOCATION_UNIT as usize))
    }

    fn get_range(&self, address: u32) -> Option<Range<u32>> {
        let offset = Self::unit_of(address)?;
        // Find last pair where `start <= ptr`
        let (start, alloc) = self.allocation_ends.range(..=offset).rev().next()?;
        let range = *start..*alloc;
        // Check if allocation contains the pointer
        if range.contains(&offset) {
            Some(range)
        } else {
            None
        }
    }
}

impl State {
    /// Waits for all queued GPU work, unless nothing was queued since the
    /// last wait
    fn wait_for_gpu(&mut self, reason: WaitReason) -> Result<(), CUerror> {
        let stats = &mut self.stats.waits[reason as usize];
        if !self.gpu_busy {
            stats.1 += 1;
            self.staging_used = 0;
            return Ok(());
        }
        let start = std::time::Instant::now();
        unsafe { cuCtxSynchronize() }?;
        stats.0 += 1;
        stats.2 += start.elapsed().as_micros() as u64;
        self.gpu_busy = false;
        self.staging_used = 0;
        self.unflushed = 0;
        self.trim_texobjects();
        if let Some(profiler) = &mut self.profiler {
            profiler.collect(&mut self.stats, true);
        }
        Ok(())
    }

    /// Queues a copy of `data` to `dst`, through pinned memory when it fits
    fn queue_upload(
        &mut self,
        dst: CUdeviceptr_v2,
        data: &[u8],
        stream: CUstream,
    ) -> Result<(), CUerror> {
        let len = data.len();
        let mut source = data.as_ptr();
        if len <= STAGING_SIZE / 16 {
            if self.staging.is_none() {
                let mut pinned = ptr::null_mut();
                let allocated = unsafe { cuMemHostAlloc(&mut pinned, STAGING_SIZE, 0) };
                self.staging = Some(if allocated.is_ok() {
                    pinned.cast()
                } else {
                    ptr::null_mut()
                });
            }
            let base = self.staging.unwrap_or(ptr::null_mut());
            if !base.is_null() {
                // Every earlier upload has finished once the GPU is idle
                if self.staging_used + len > STAGING_SIZE {
                    self.wait_for_gpu(WaitReason::Staging)?;
                }
                let at = unsafe { base.add(self.staging_used) };
                unsafe { ptr::copy_nonoverlapping(source, at, len) };
                source = at;
                self.staging_used += len.next_multiple_of(256);
                self.stats.staged_uploads += 1;
            }
        }
        unsafe { cuMemcpyHtoDAsync_v2(dst, source.cast(), len, stream) }?;
        // A pageable source is the request buffer, which the next call overwrites
        if SyncSettings::get().htod {
            unsafe { cuStreamSynchronize(stream) }?;
        }
        Ok(())
    }

    /// Destroys the cached texture objects no texture reference points at,
    /// once there are many. PhysX binds sizes that follow the particle count,
    /// thousands of distinct bindings in a few minutes. Only called when the
    /// GPU is idle, so no queued launch still uses them
    fn trim_texobjects(&mut self) {
        // ZLUDA_32BIT_TEXOBJECTS changes the limit, for testing
        static LIMIT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let limit = *LIMIT.get_or_init(|| {
            std::env::var("ZLUDA_32BIT_TEXOBJECTS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(1024)
        });
        if self.texobjects.len() <= limit {
            return;
        }
        let in_use = self
            .texrefs
            .values()
            .filter_map(|t| t.written)
            .collect::<rustc_hash::FxHashSet<_>>();
        self.texobjects.retain(|_, object| {
            if in_use.contains(object) {
                return true;
            }
            let _ = unsafe { cuTexObjectDestroy(*object) };
            false
        });
        self.stats.texobjects_destroyed += self.stats.texobjects_created
            - self.stats.texobjects_destroyed
            - self.texobjects.len() as u64;
    }

    /// `FastSettings::texref`: points the texture reference at a texture
    /// object for its current binding. False if that can't be done here and
    /// the driver has to bind it
    fn write_texref(&mut self, id: u32) -> Result<bool, CUerror> {
        let Some(texref) = self.texrefs.get(&id) else {
            return Ok(false);
        };
        let (Some(global), Some((address, bytes, _)), Some(format)) =
            (texref.global, texref.address, texref.format)
        else {
            return Ok(false);
        };
        let key = TexObjectKey {
            address: self.devmemory.translate(address)? as u64,
            bytes,
            format,
            flags: texref.flags.unwrap_or(0),
        };
        let object = match self.texobjects.get(&key) {
            Some(object) => *object,
            None => {
                let mut resource: CUDA_RESOURCE_DESC = unsafe { mem::zeroed() };
                resource.resType = CUresourcetype::CU_RESOURCE_TYPE_LINEAR;
                resource.res.linear.devPtr = CUdeviceptr_v2(key.address as *mut c_void);
                resource.res.linear.format = CUarray_format(format.0);
                resource.res.linear.numChannels = format.1 as u32;
                resource.res.linear.sizeInBytes = bytes as usize;
                let mut texture: CUDA_TEXTURE_DESC = unsafe { mem::zeroed() };
                texture.flags = key.flags;
                let mut object = 0;
                if unsafe { cuTexObjectCreate(&mut object, &resource, &texture, ptr::null()) }
                    .is_err()
                {
                    return Ok(false);
                }
                self.stats.texobjects_created += 1;
                self.texobjects.insert(key, object);
                object
            }
        };
        if texref.written != Some(object) {
            let target = CUdeviceptr_v2((global.0 as u64 + TEXREF_OBJECT_OFFSET) as *mut c_void);
            self.queue_upload(target, &object.to_le_bytes(), CUstream(ptr::null_mut()))?;
            self.texrefs.get_mut(&id).unwrap().written = Some(object);
        }
        Ok(true)
    }

    /// Download through `Readback` if `FastSettings::download` is on and the
    /// copy fits, otherwise None
    fn try_readback(
        &mut self,
        stream: CUstream,
        src: CUdeviceptr_v2,
        out: &mut [u8],
    ) -> Option<Result<(), CUerror>> {
        if !FastSettings::get().download || out.len() > READBACK_SIZE {
            return None;
        }
        let readback = self.readback.get_or_insert_with(|| Readback::new().ok());
        let readback = readback.as_mut()?;
        let start = std::time::Instant::now();
        let result = readback.read(stream, src, out);
        self.stats.readbacks.0 += 1;
        self.stats.readbacks.1 += start.elapsed().as_micros() as u64;
        if result.is_ok() && stream.0.is_null() {
            // The null stream waits for all earlier work
            self.gpu_busy = false;
            self.staging_used = 0;
            self.unflushed = 0;
            self.trim_texobjects();
        }
        Some(result)
    }

    fn new() -> Result<Self, CUerror> {
        unsafe { cuInit(0) }?;
        let mut ctx = unsafe { mem::zeroed() };
        let device = 0;
        unsafe { cuDevicePrimaryCtxRetain(&mut ctx, device) }?;
        unsafe { cuCtxSetCurrent(ctx) }?;
        Ok(Self {
            ctx,
            device,
            handles: HandlePool::new(),
            devmemory: Allocator::new(),
            modules: ModuleLaunchData::new()?,
            texrefs: FxHashMap::default(),
            gpu_busy: true,
            staging: None,
            staging_used: 0,
            unflushed: 0,
            texobjects: FxHashMap::default(),
            readback: None,
            profiler: Profiler::enabled().then(|| Profiler {
                free_events: Vec::new(),
                pending: Default::default(),
            }),
            stats: Stats::new(),
        })
    }
}

/// `ZLUDA_32BIT_SYNC`, for finding ordering bugs: a comma separated list of
/// * `all`: wait for the GPU to go idle before every call
/// * `htod`: wait for every asynchronous upload before answering
/// * `launch`, `event`, `alloc`, `texref`: wait for the GPU to go idle before
///   kernel launches; event and stream calls; allocations; texture reference
///   changes
/// * `upload`, `download`, `devcopy`, `memset`: the same before uploads,
///   downloads, device to device copies or memsets; `copy` selects all four
/// * `nocopy`, `notexref`: turn those waits off
///
/// With `ZLUDA_32BIT_FAST=nodownload`, waiting before downloads is the
/// default. It stops cloth and debris exploding in Batman: Arkham Origins
/// (waiting before uploads alone does not), for reasons not yet understood.
/// Downloads through `Readback` run in order with the work before them and
/// need no wait
struct SyncSettings {
    all: bool,
    htod: bool,
    launch: bool,
    upload: bool,
    download: bool,
    devcopy: bool,
    memset: bool,
    texref: bool,
    event: bool,
    alloc: bool,
    /// `download` was named, so it stays on with `ZLUDA_32BIT_FAST=download`
    download_explicit: bool,
}

impl SyncSettings {
    fn get() -> &'static SyncSettings {
        static SETTINGS: std::sync::OnceLock<SyncSettings> = std::sync::OnceLock::new();
        SETTINGS.get_or_init(|| {
            let mut settings = SyncSettings {
                all: false,
                htod: false,
                launch: false,
                upload: false,
                download: true,
                devcopy: false,
                memset: false,
                texref: false,
                event: false,
                alloc: false,
                download_explicit: false,
            };
            let text = std::env::var("ZLUDA_32BIT_SYNC").unwrap_or_default();
            for word in text
                .split(',')
                .map(str::trim)
                .filter(|w| !w.is_empty() && *w != "0")
            {
                match word {
                    "all" => settings.all = true,
                    "htod" => settings.htod = true,
                    "launch" => settings.launch = true,
                    "copy" | "nocopy" => {
                        let on = word == "copy";
                        settings.download_explicit = on;
                        settings.upload = on;
                        settings.download = on;
                        settings.devcopy = on;
                        settings.memset = on;
                    }
                    "upload" => settings.upload = true,
                    "download" => {
                        settings.download = true;
                        settings.download_explicit = true;
                    }
                    "devcopy" => settings.devcopy = true,
                    "memset" => settings.memset = true,
                    "texref" => settings.texref = true,
                    "notexref" => settings.texref = false,
                    "event" => settings.event = true,
                    "alloc" => settings.alloc = true,
                    _ => eprintln!("zluda64_server: ignoring {word:?} in ZLUDA_32BIT_SYNC"),
                }
            }
            settings.htod |= settings.all;
            if FastSettings::get().download && !settings.download_explicit {
                settings.download = false;
            }
            settings
        })
    }

    fn before(&self, opcode: Option<Opcode>) -> bool {
        if self.all {
            return true;
        }
        match opcode {
            Some(Opcode::cuLaunchKernel) => self.launch,
            Some(Opcode::cuMemcpyHtoD_v2 | Opcode::cuMemcpyHtoDAsync_v2) => self.upload,
            Some(Opcode::cuMemcpyDtoHAsync_v2 | Opcode::cuMemcpyDtoH_v2) => self.download,
            Some(Opcode::cuMemcpyDtoD_v2 | Opcode::cuMemcpyDtoDAsync_v2) => self.devcopy,
            Some(Opcode::cuMemsetD8_v2 | Opcode::cuMemsetD32_v2) => self.memset,
            Some(
                Opcode::cuEventRecord
                | Opcode::cuEventQuery
                | Opcode::cuEventSynchronize
                | Opcode::cuStreamQuery
                | Opcode::cuStreamSynchronize,
            ) => self.event,
            Some(Opcode::cuMemAlloc_v2) => self.alloc,
            _ => false,
        }
    }
}

fn main() -> std::io::Result<()> {
    let args = std::env::args();
    let mut args = args.skip(1);
    let remote_event = args.next().unwrap();
    let remote_shared_memory = args.next().unwrap();
    let local_event = args.next().unwrap();
    let local_shared_memory = args.next().unwrap();
    let mut remote =
        unsafe { Endpoint::open(remote_event, remote_shared_memory) }.map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::Other, "Failed to open remote endpoint")
        })?;
    let mut local = unsafe { Endpoint::open(local_event, local_shared_memory) }.map_err(|_| {
        std::io::Error::new(std::io::ErrorKind::Other, "Failed to open local endpoint")
    })?;
    let mut state = State::new().map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::Other,
            "Failed to initialize CUDA context",
        )
    })?;
    let mut arena = stumpalo::Arena::new();
    write_git_version(&mut remote)?;
    unsafe { WaitForSingleObject(*local.event, INFINITE) };
    let sync = SyncSettings::get();
    loop {
        let opcode = local.shared_memory.read_header();
        let known_opcode = Opcode::from_repr(opcode);
        state.stats.call(known_opcode);
        if sync.before(known_opcode) {
            state.wait_for_gpu(WaitReason::Setting).ok();
        }
        // Anything but a texture reference or a query may queue GPU work
        if !matches!(
            known_opcode,
            Some(
                Opcode::cuTexRefSetAddress_v2
                    | Opcode::cuTexRefSetFlags
                    | Opcode::cuTexRefSetFormat
                    | Opcode::cuEventQuery
                    | Opcode::cuStreamQuery
                    | Opcode::cuEventSynchronize
                    | Opcode::cuEventElapsedTime
                    | Opcode::cuCtxSynchronize
                    | Opcode::cuMemGetAddressRange_v2
                    | Opcode::cuFuncGetAttribute
            )
        ) {
            state.gpu_busy = true;
        }
        if opcode == u32::MAX {
            let new_shmem_name =
                unsafe { String::from_utf8_unchecked(local.shared_memory.read_buffer().to_vec()) };
            let new_shmem = unsafe { SharedMemory::open(new_shmem_name, None) }?;
            local.shared_memory = new_shmem;
            continue;
        }
        match Opcode::from_repr(opcode) {
            Some(Opcode::cuInit) => {
                handle_cuda_function::<cuInitIn, cuInitOut>(&mut local, &mut remote, cu_init);
            }
            Some(Opcode::cuDeviceGetCount) => {
                handle_cuda_function::<cuDeviceGetCountIn, cuDeviceGetCountOut>(
                    &mut local,
                    &mut remote,
                    cu_device_get_count,
                );
            }
            Some(Opcode::cuDeviceGetAttribute) => {
                handle_cuda_function::<cuDeviceGetAttributeIn, cuDeviceGetAttributeOut>(
                    &mut local,
                    &mut remote,
                    |input| cu_device_get_attribute(&mut state, input),
                );
            }
            Some(Opcode::cuDeviceGet) => {
                handle_cuda_function::<cuDeviceGetIn, cuDeviceGetOut>(
                    &mut local,
                    &mut remote,
                    |input| cu_device_get(&mut state, input),
                );
            }
            Some(Opcode::cuDriverGetVersion) => {
                handle_cuda_function::<cuDriverGetVersionIn, cuDriverGetVersionOut>(
                    &mut local,
                    &mut remote,
                    cu_driver_get_version,
                );
            }
            Some(Opcode::cuDeviceGetName) => {
                handle_cuda_function_framed_out::<cuDeviceGetNameIn, cuDeviceGetNameOut>(
                    &mut local,
                    &mut remote,
                    &mut arena,
                    |input| cu_device_get_name(&mut state, input),
                );
            }
            Some(Opcode::cuDeviceTotalMem_v2) => {
                handle_cuda_function::<cuDeviceTotalMem_v2In, cuDeviceTotalMem_v2Out>(
                    &mut local,
                    &mut remote,
                    |input| cu_device_total_mem_v2(&mut state, input),
                );
            }
            Some(Opcode::cuCtxGetApiVersion) => {
                handle_cuda_function::<cuCtxGetApiVersionIn, cuCtxGetApiVersionOut>(
                    &mut local,
                    &mut remote,
                    |input| cu_ctx_get_api_version(&mut state, input),
                );
            }
            Some(Opcode::cuModuleLoadData) => {
                handle_cuda_function_framed_in::<cuModuleLoadDataIn, cuModuleLoadDataOut>(
                    &mut local,
                    &mut remote,
                    |input| cu_module_load_data(&mut state, input),
                );
            }
            Some(Opcode::cuModuleGetFunction) => {
                handle_cuda_function_framed_in::<cuModuleGetFunctionIn, cuModuleGetFunctionOut>(
                    &mut local,
                    &mut remote,
                    |input| cu_module_get_function(&mut state, input),
                );
            }
            Some(Opcode::cuModuleGetGlobal_v2) => {
                handle_cuda_function_framed_in::<cuModuleGetGlobal_v2In, cuModuleGetGlobal_v2Out>(
                    &mut local,
                    &mut remote,
                    |input| cu_module_get_global_v2(&mut state, input),
                );
            }
            Some(Opcode::cuMemAlloc_v2) => {
                handle_cuda_function::<cuMemAlloc_v2In, cuMemAlloc_v2Out>(
                    &mut local,
                    &mut remote,
                    |input| cu_mem_alloc_v2(&mut state, input),
                );
            }
            Some(Opcode::cuMemcpyHtoDAsync_v2) => {
                handle_cuda_function_framed_in::<cuMemcpyHtoDAsync_v2In, cuMemcpyHtoDAsync_v2Out>(
                    &mut local,
                    &mut remote,
                    |input| cu_memcpy_hto_d_async_v2(&mut state, input),
                );
            }
            Some(Opcode::cuModuleGetTexRef) => {
                handle_cuda_function_framed_in::<cuModuleGetTexRefIn, cuModuleGetTexRefOut>(
                    &mut local,
                    &mut remote,
                    |input| cu_module_get_tex_ref(&mut state, input.hmod, &input.name),
                );
            }
            Some(Opcode::zludaGetFunctionArgs) => {
                handle_cuda_function_framed_out::<zludaGetFunctionArgsIn, zludaGetFunctionArgsOut>(
                    &mut local,
                    &mut remote,
                    &mut arena,
                    |input| zluda_get_function_args(&mut state, input),
                );
            }
            Some(Opcode::cuLaunchKernel) => {
                handle_cuda_function_framed_in::<cuLaunchKernelIn, cuLaunchKernelOut>(
                    &mut local,
                    &mut remote,
                    |input| cu_launch_kernel(&mut state, input),
                );
            }
            Some(Opcode::cuCtxSynchronize) => {
                handle_cuda_function::<cuCtxSynchronizeIn, cuCtxSynchronizeOut>(
                    &mut local,
                    &mut remote,
                    |input| cu_ctx_synchronize(&mut state, input),
                );
            }
            Some(Opcode::cuMemcpyDtoHAsync_v2) => {
                handle_cuda_function_framed_out::<cuMemcpyDtoHAsync_v2In, cuMemcpyDtoHAsync_v2Out>(
                    &mut local,
                    &mut remote,
                    &mut arena,
                    |input| cu_memcpy_dtoh_async_v2(&mut state, input),
                );
            }
            Some(Opcode::cuMemGetAddressRange_v2) => {
                handle_cuda_function::<cuMemGetAddressRange_v2In, cuMemGetAddressRange_v2Out>(
                    &mut local,
                    &mut remote,
                    |input| cu_mem_get_address_range_v2(&mut state, input),
                );
            }
            Some(Opcode::cuTexRefSetAddress_v2) => {
                handle_cuda_function::<cuTexRefSetAddress_v2In, cuTexRefSetAddress_v2Out>(
                    &mut local,
                    &mut remote,
                    |input| cu_tex_ref_set_address_v2(&mut state, input),
                );
            }
            Some(Opcode::cuTexRefSetFlags) => {
                handle_cuda_function::<cuTexRefSetFlagsIn, cuTexRefSetFlagsOut>(
                    &mut local,
                    &mut remote,
                    |input| cu_tex_ref_set_flags(&mut state, input),
                );
            }
            Some(Opcode::cuTexRefSetFormat) => {
                handle_cuda_function::<cuTexRefSetFormatIn, cuTexRefSetFormatOut>(
                    &mut local,
                    &mut remote,
                    |input| cu_tex_ref_set_format(&mut state, input),
                );
            }
            Some(Opcode::cuMemFree_v2) => {
                handle_cuda_function::<cuMemFree_v2In, cuMemFree_v2Out>(
                    &mut local,
                    &mut remote,
                    |input| cu_mem_free_v2(&mut state, input),
                );
            }
            Some(Opcode::cuDeviceComputeCapability) => {
                handle_cuda_function::<cuDeviceComputeCapabilityIn, cuDeviceComputeCapabilityOut>(
                    &mut local,
                    &mut remote,
                    cu_device_compute_capability,
                );
            }
            Some(Opcode::cuDeviceGetProperties) => {
                handle_cuda_function::<cuDeviceGetPropertiesIn, cuDeviceGetPropertiesOut>(
                    &mut local,
                    &mut remote,
                    cu_device_get_properties,
                );
            }
            Some(Opcode::cuStreamCreate) => {
                handle_cuda_function::<cuStreamCreateIn, cuStreamCreateOut>(
                    &mut local,
                    &mut remote,
                    |input| cu_stream_create(&mut state, input),
                );
            }
            Some(Opcode::cuStreamDestroy_v2) => {
                handle_cuda_function::<cuStreamDestroy_v2In, cuStreamDestroy_v2Out>(
                    &mut local,
                    &mut remote,
                    |input| cu_stream_destroy_v2(&mut state, input),
                );
            }
            Some(Opcode::cuEventCreate) => {
                handle_cuda_function::<cuEventCreateIn, cuEventCreateOut>(
                    &mut local,
                    &mut remote,
                    |input| cu_event_create(&mut state, input),
                );
            }
            Some(Opcode::cuEventDestroy_v2) => {
                handle_cuda_function::<cuEventDestroy_v2In, cuEventDestroy_v2Out>(
                    &mut local,
                    &mut remote,
                    |input| cu_event_destroy_v2(&mut state, input),
                );
            }
            Some(Opcode::cuMemsetD32_v2) => {
                handle_cuda_function::<cuMemsetD32_v2In, cuMemsetD32_v2Out>(
                    &mut local,
                    &mut remote,
                    |input| cu_memset_d32_v2(&mut state, input),
                );
            }
            Some(Opcode::cuStreamSynchronize) => {
                handle_cuda_function::<cuStreamSynchronizeIn, cuStreamSynchronizeOut>(
                    &mut local,
                    &mut remote,
                    |input| cu_stream_synchronize(&mut state, input),
                );
            }
            Some(Opcode::cuMemcpyDtoH_v2) => {
                handle_cuda_function_framed_out::<cuMemcpyDtoH_v2In, cuMemcpyDtoH_v2Out>(
                    &mut local,
                    &mut remote,
                    &mut arena,
                    |input| cu_memcpy_dtoh_v2(&mut state, input),
                );
            }
            Some(Opcode::cuMemsetD8_v2) => {
                handle_cuda_function::<cuMemsetD8_v2In, cuMemsetD8_v2Out>(
                    &mut local,
                    &mut remote,
                    |input| cu_memset_d8_v2(&mut state, input),
                );
            }
            Some(Opcode::cuMemcpyDtoDAsync_v2) => {
                handle_cuda_function::<cuMemcpyDtoDAsync_v2In, cuMemcpyDtoDAsync_v2Out>(
                    &mut local,
                    &mut remote,
                    |input| cu_memcpy_dto_d_async_v2(&mut state, input),
                );
            }
            Some(Opcode::cuMemcpyDtoD_v2) => {
                handle_cuda_function::<cuMemcpyDtoD_v2In, cuMemcpyDtoD_v2Out>(
                    &mut local,
                    &mut remote,
                    |input| cu_memcpy_dto_d_v2(&mut state, input),
                );
            }
            Some(Opcode::cuEventQuery) => {
                handle_cuda_function::<cuEventQueryIn, cuEventQueryOut>(
                    &mut local,
                    &mut remote,
                    |input| cu_event_query(&mut state, input),
                );
            }
            Some(Opcode::cuEventRecord) => {
                handle_cuda_function::<cuEventRecordIn, cuEventRecordOut>(
                    &mut local,
                    &mut remote,
                    |input| cu_event_record(&mut state, input),
                );
            }
            Some(Opcode::cuFuncGetAttribute) => {
                handle_cuda_function::<cuFuncGetAttributeIn, cuFuncGetAttributeOut>(
                    &mut local,
                    &mut remote,
                    |input| cu_func_get_attribute(&mut state, input),
                );
            }
            Some(Opcode::cuModuleGetSurfRef) => {
                handle_cuda_function_framed_in::<cuModuleGetSurfRefIn, cuModuleGetSurfRefOut>(
                    &mut local,
                    &mut remote,
                    |input| cu_module_get_surf_ref(&mut state, input),
                );
            }
            Some(Opcode::cuEventSynchronize) => {
                handle_cuda_function::<cuEventSynchronizeIn, cuEventSynchronizeOut>(
                    &mut local,
                    &mut remote,
                    |input| cu_event_synchronize(&mut state, input),
                );
            }
            Some(Opcode::cuStreamQuery) => {
                handle_cuda_function::<cuStreamQueryIn, cuStreamQueryOut>(
                    &mut local,
                    &mut remote,
                    |input| cu_stream_query(&mut state, input),
                );
            }
            Some(Opcode::cuEventElapsedTime) => {
                handle_cuda_function::<cuEventElapsedTimeIn, cuEventElapsedTimeOut>(
                    &mut local,
                    &mut remote,
                    |input| cu_event_elapsed_time(&mut state, input),
                );
            }
            Some(Opcode::cuMemcpyHtoD_v2) => {
                handle_cuda_function_framed_in::<cuMemcpyHtoD_v2In, cuMemcpyHtoD_v2Out>(
                    &mut local,
                    &mut remote,
                    |input| cu_memcpy_h_to_d_v2(&mut state, input),
                );
            }
            Some(Opcode::cuModuleUnload) => {
                handle_cuda_function::<cuModuleUnloadIn, cuModuleUnloadOut>(
                    &mut local,
                    &mut remote,
                    |input| cu_module_unload(&mut state, input),
                );
            }
            _ => {
                let return_code = CUerror::NOT_SUPPORTED.0.get();
                remote.shared_memory.write_header(return_code);
                unsafe { SignalObjectAndWait(*remote.event, *local.event, INFINITE, false) };
            }
        }
    }
}

fn write_git_version(remote: &mut Endpoint) -> std::io::Result<()> {
    let git_sha = env!("VERGEN_GIT_SHA");
    remote.shared_memory.write_header(Opcode::Startup as u32);
    remote.shared_memory.write_buffer(git_sha.as_bytes());
    unsafe { SetEvent(*remote.event) }?;
    Ok(())
}

fn cu_module_unload(
    state: &mut State,
    input: &ArchivedcuModuleUnloadIn,
) -> Result<cuModuleUnloadOut, CUerror> {
    let hmod = CUmodule(state.handles.remove(input.hmod.to_native())?);
    // The globals' ranges go back to the allocator, see cu_mem_free_v2
    state.wait_for_gpu(WaitReason::Free)?;
    if let Some(module) = state.modules.modules.remove(&hmod) {
        // The functions are freed together with the module. A function loaded
        // later can get the same address and must not inherit these globals
        state
            .modules
            .functions
            .retain(|_, function| !Rc::ptr_eq(&function.globals, &module.globals));
        for global in module.globals.iter() {
            state
                .devmemory
                .allocator
                .free_range(global.allocation.clone());
        }
        for texref in module.texrefs.values() {
            state.texrefs.remove(texref);
            state.handles.remove::<CUtexref>(*texref)?;
        }
    }
    unsafe { cuModuleUnload(hmod) }?;
    Ok(cuModuleUnloadOut {})
}

fn cu_memcpy_h_to_d_v2(
    state: &mut State,
    input: &ArchivedcuMemcpyHtoD_v2In,
) -> Result<cuMemcpyHtoD_v2Out, CUerror> {
    let dst_device = state.devmemory.translate(input.dst_device.to_native())?;
    unsafe {
        cuMemcpyHtoD_v2(
            CUdeviceptr_v2(dst_device),
            input.src_host.as_ptr().cast(),
            input.src_host.len(),
        )
    }?;
    Ok(cuMemcpyHtoD_v2Out {})
}

fn cu_event_elapsed_time(
    state: &mut State,
    input: &ArchivedcuEventElapsedTimeIn,
) -> Result<cuEventElapsedTimeOut, CUerror> {
    let cu_start_event = state.handles.get(input.hStart.to_native())?;
    let cu_end_event = state.handles.get(input.hEnd.to_native())?;
    let mut ms = 0.0;
    unsafe { cuEventElapsedTime(&mut ms, cu_start_event, cu_end_event) }?;
    Ok(cuEventElapsedTimeOut { pMilliseconds: ms })
}

fn cu_stream_query(
    state: &mut State,
    input: &ArchivedcuStreamQueryIn,
) -> Result<cuStreamQueryOut, CUerror> {
    let cu_stream = state.handles.get(input.hStream.to_native())?;
    unsafe { cuStreamQuery(CUstream(cu_stream)) }?;
    Ok(cuStreamQueryOut {})
}

fn cu_event_synchronize(
    state: &mut State,
    input: &ArchivedcuEventSynchronizeIn,
) -> Result<cuEventSynchronizeOut, CUerror> {
    let cu_event = state.handles.get(input.hEvent.to_native())?;
    unsafe { cuEventSynchronize(cu_event) }?;
    Ok(cuEventSynchronizeOut {})
}

fn cu_module_get_surf_ref(
    state: &mut State,
    input: &ArchivedcuModuleGetSurfRefIn,
) -> Result<cuModuleGetSurfRefOut, CUerror> {
    let result = cu_module_get_tex_ref(state, input.hmod, &input.name)?;
    Ok(cuModuleGetSurfRefOut {
        surfref: result.texref,
    })
}

fn cu_func_get_attribute(
    state: &mut State,
    input: &ArchivedcuFuncGetAttributeIn,
) -> Result<cuFuncGetAttributeOut, CUerror> {
    let mut result = 0;
    let func = state.handles.get(input.hfunc.to_native())?;
    unsafe {
        cuFuncGetAttribute(
            &mut result,
            CUfunction_attribute_enum(input.attrib.to_native()),
            CUfunction(func),
        )
    }?;
    Ok(cuFuncGetAttributeOut {
        pi: CudaEncode::encode(result),
    })
}

fn cu_event_query(
    state: &mut State,
    input: &ArchivedcuEventQueryIn,
) -> Result<cuEventQueryOut, CUerror> {
    let event = input.hEvent.to_native();
    let cu_event = state.handles.get(event)?;
    unsafe { cuEventQuery(cu_event) }?;
    Ok(cuEventQueryOut {})
}

fn cu_event_record(
    state: &mut State,
    input: &ArchivedcuEventRecordIn,
) -> Result<cuEventRecordOut, CUerror> {
    let event = input.hEvent.to_native();
    let cu_event = state.handles.get(event)?;
    let stream = input.hStream.to_native();
    let cu_stream = CUstream(state.handles.get(stream)?);
    unsafe { cuEventRecord(cu_event, cu_stream) }?;
    Ok(cuEventRecordOut {})
}

fn cu_memcpy_dto_d_v2(
    state: &mut State,
    input: &ArchivedcuMemcpyDtoD_v2In,
) -> Result<cuMemcpyDtoD_v2Out, CUerror> {
    let dst_device = CUdeviceptr_v2(state.devmemory.translate(input.dstDevice.to_native())?);
    let src_device = CUdeviceptr_v2(state.devmemory.translate(input.srcDevice.to_native())?);
    let byte_count = input.ByteCount.to_native();
    unsafe { cuMemcpyDtoD_v2(dst_device, src_device, byte_count as usize) }?;
    Ok(cuMemcpyDtoD_v2Out {})
}

fn cu_memcpy_dto_d_async_v2(
    state: &mut State,
    input: &ArchivedcuMemcpyDtoDAsync_v2In,
) -> Result<cuMemcpyDtoDAsync_v2Out, CUerror> {
    let dst_device = CUdeviceptr_v2(state.devmemory.translate(input.dstDevice.to_native())?);
    let src_device = CUdeviceptr_v2(state.devmemory.translate(input.srcDevice.to_native())?);
    let byte_count = input.ByteCount.to_native();
    let cu_stream = CUstream(state.handles.get(input.hStream.to_native())?);
    unsafe { cuMemcpyDtoDAsync_v2(dst_device, src_device, byte_count as usize, cu_stream) }?;
    Ok(cuMemcpyDtoDAsync_v2Out {})
}

fn cu_memset_d32_v2(
    state: &mut State,
    input: &ArchivedcuMemsetD32_v2In,
) -> Result<cuMemsetD32_v2Out, CUerror> {
    let dptr = CUdeviceptr_v2(state.devmemory.translate(input.dstDevice.to_native())?);
    let n = input.N.to_native();
    unsafe { cuMemsetD32_v2(dptr, input.ui.to_native(), n as usize) }?;
    Ok(cuMemsetD32_v2Out {})
}

fn cu_stream_synchronize(
    state: &mut State,
    input: &ArchivedcuStreamSynchronizeIn,
) -> Result<cuStreamSynchronizeOut, CUerror> {
    let cu_stream = state.handles.get(input.hStream.to_native())?;
    unsafe { cuStreamSynchronize(CUstream(cu_stream)) }?;
    Ok(cuStreamSynchronizeOut {})
}

fn cu_memcpy_dtoh_v2(
    state: &mut State,
    input: &ArchivedcuMemcpyDtoH_v2In,
) -> Result<cuMemcpyDtoH_v2Out, CUerror> {
    let devptr = state.devmemory.translate(input.src_device.to_native())?;
    let mut dst_host = vec![0u8; input.byte_count.to_native() as usize];
    if let Some(result) = state.try_readback(
        CUstream(ptr::null_mut()),
        CUdeviceptr_v2(devptr),
        &mut dst_host,
    ) {
        result?;
        return Ok(cuMemcpyDtoH_v2Out { dst_host });
    }
    unsafe {
        cuMemcpyDtoH_v2(
            dst_host.as_mut_ptr().cast(),
            CUdeviceptr_v2(devptr),
            dst_host.len(),
        )
    }?;
    Ok(cuMemcpyDtoH_v2Out { dst_host })
}

fn cu_memset_d8_v2(
    state: &mut State,
    input: &ArchivedcuMemsetD8_v2In,
) -> Result<cuMemsetD8_v2Out, CUerror> {
    let dptr = CUdeviceptr_v2(state.devmemory.translate(input.dstDevice.to_native())?);
    let uc = input.uc;
    let n = input.N.to_native();
    unsafe { cuMemsetD8_v2(dptr, uc, n as usize) }?;
    Ok(cuMemsetD8_v2Out {})
}

fn cu_event_create(
    state: &mut State,
    input: &ArchivedcuEventCreateIn,
) -> Result<cuEventCreateOut, CUerror> {
    let mut event = ptr::null_mut();
    unsafe { cuEventCreate(&mut event, input.Flags.to_native()) }?;
    let handle = state.handles.insert(event);
    Ok(cuEventCreateOut {
        phEvent: u32_le::from_native(handle),
    })
}

fn cu_event_destroy_v2(
    state: &mut State,
    input: &ArchivedcuEventDestroy_v2In,
) -> Result<cuEventDestroy_v2Out, CUerror> {
    let event = input.hEvent.to_native();
    let cu_event = state.handles.remove(event)?;
    unsafe { cuEventDestroy_v2(cu_event) }?;
    Ok(cuEventDestroy_v2Out {})
}

fn cu_stream_destroy_v2(
    state: &mut State,
    input: &ArchivedcuStreamDestroy_v2In,
) -> Result<cuStreamDestroy_v2Out, CUerror> {
    let stream = input.hStream.to_native();
    let cu_stream = CUstream(state.handles.remove(stream)?);
    unsafe { cuStreamDestroy_v2(cu_stream) }?;
    Ok(cuStreamDestroy_v2Out {})
}

fn cu_stream_create(
    state: &mut State,
    input: &ArchivedcuStreamCreateIn,
) -> Result<cuStreamCreateOut, CUerror> {
    let mut stream = CUstream(ptr::null_mut());
    unsafe { cuStreamCreate(&mut stream, input.Flags.to_native()) }?;
    let handle = state.handles.insert(stream.0);
    Ok(cuStreamCreateOut {
        phStream: u32_le::from_native(handle),
    })
}

fn cu_device_get_properties(
    input: &ArchivedcuDeviceGetPropertiesIn,
) -> Result<cuDeviceGetPropertiesOut, CUerror> {
    let mut props = unsafe { mem::zeroed() };
    unsafe { cuDeviceGetProperties(&mut props, input.dev.to_native()) }?;
    Ok(cuDeviceGetPropertiesOut { prop: props.into() })
}

fn cu_device_compute_capability(
    input: &ArchivedcuDeviceComputeCapabilityIn,
) -> Result<cuDeviceComputeCapabilityOut, CUerror> {
    let mut major = 0;
    let mut minor = 0;
    unsafe { cuDeviceComputeCapability(&mut major, &mut minor, input.dev.to_native()) }?;
    Ok(cuDeviceComputeCapabilityOut { major, minor })
}

fn cu_mem_free_v2(
    state: &mut State,
    input: &ArchivedcuMemFree_v2In,
) -> Result<cuMemFree_v2Out, CUerror> {
    let dptr = input.dptr.to_native();
    // cuMemFree waits for the device to go idle. Freeing only returns the
    // range to our allocator, so without the wait the next allocation could
    // reuse memory that queued kernels still read and write
    state.wait_for_gpu(WaitReason::Free)?;
    state.devmemory.free(dptr)?;
    Ok(cuMemFree_v2Out {})
}

/// After the driver changed a texture reference (and wrote its own texture
/// object into it), puts back the binding `State::write_texref` made
fn rewrite_texref(state: &mut State, id: u32) -> Result<(), CUerror> {
    if !FastSettings::get().texref {
        return Ok(());
    }
    let Some(texref) = state.texrefs.get_mut(&id) else {
        return Ok(());
    };
    texref.written = None;
    if texref.address.is_some() && !state.write_texref(id)? {
        // The driver's own binding is stale now: bind through the driver
        let (address, bytes, _) = state.texrefs[&id].address.unwrap();
        let mut byte_offset = 0;
        let dptr = CUdeviceptr_v2(state.devmemory.translate(address)?);
        unsafe {
            cuTexRefSetAddress_v2(
                &mut byte_offset,
                state.handles.get(id)?,
                dptr,
                bytes as usize,
            )
        }?;
    }
    Ok(())
}

fn cu_tex_ref_set_format(
    state: &mut State,
    input: &ArchivedcuTexRefSetFormatIn,
) -> Result<cuTexRefSetFormatOut, CUerror> {
    let id = input.hTexRef.to_native();
    let format = (input.fmt.to_native(), input.NumPackedComponents.to_native());
    if state.texrefs.get(&id).and_then(|t| t.format) == Some(format) {
        state.stats.texref_skipped += 1;
        return Ok(cuTexRefSetFormatOut {});
    }
    // See cu_tex_ref_set_address_v2
    if SyncSettings::get().texref {
        state.wait_for_gpu(WaitReason::Texref)?;
    }
    state.stats.texref_applied += 1;
    let tex_ref = state.handles.get(id)?;
    let result = unsafe { cuTexRefSetFormat(tex_ref, CUarray_format(format.0), format.1) };
    state.texrefs.entry(id).or_default().format = result.is_ok().then_some(format);
    result?;
    rewrite_texref(state, id)?;
    Ok(cuTexRefSetFormatOut {})
}

fn cu_tex_ref_set_flags(
    state: &mut State,
    input: &ArchivedcuTexRefSetFlagsIn,
) -> Result<cuTexRefSetFlagsOut, CUerror> {
    let id = input.hTexRef.to_native();
    let flags = input.Flags.to_native();
    if state.texrefs.get(&id).and_then(|t| t.flags) == Some(flags) {
        state.stats.texref_skipped += 1;
        return Ok(cuTexRefSetFlagsOut {});
    }
    // See cu_tex_ref_set_address_v2
    if SyncSettings::get().texref {
        state.wait_for_gpu(WaitReason::Texref)?;
    }
    state.stats.texref_applied += 1;
    let tex_ref = state.handles.get(id)?;
    let result = unsafe { cuTexRefSetFlags(tex_ref, flags) };
    state.texrefs.entry(id).or_default().flags = result.is_ok().then_some(flags);
    result?;
    rewrite_texref(state, id)?;
    Ok(cuTexRefSetFlagsOut {})
}

fn cu_tex_ref_set_address_v2(
    state: &mut State,
    input: &ArchivedcuTexRefSetAddress_v2In,
) -> Result<cuTexRefSetAddress_v2Out, CUerror> {
    let id = input.hTexRef.to_native();
    let address = input.dptr.to_native();
    let bytes = input.bytes.to_native();
    // PhysX unbinds every texture after use and binds the same memory again
    // before the next launch. Kernels never read an unbound texture, so
    // unbinding is left out, and binding what is already bound costs nothing
    if address == 0 {
        state.handles.get::<CUtexref>(id)?;
        state.stats.texref_skipped += 1;
        return Ok(cuTexRefSetAddress_v2Out {
            ByteOffset: 0.into(),
        });
    }
    if let Some((bound, bound_bytes, offset)) = state.texrefs.get(&id).and_then(|t| t.address) {
        if (bound, bound_bytes) == (address, bytes) {
            state.stats.texref_skipped += 1;
            return Ok(cuTexRefSetAddress_v2Out {
                ByteOffset: offset.into(),
            });
        }
    }
    // Let queued launches finish with the old binding. Tested on its own,
    // ZLUDA keeps CUDA's rule that a launch uses the bindings it was queued
    // with, but Arkham Origins still needs these waits, see SyncSettings
    if SyncSettings::get().texref {
        state.wait_for_gpu(WaitReason::Texref)?;
    }
    state.stats.texref_applied += 1;
    if FastSettings::get().texref {
        let texref = state.texrefs.entry(id).or_default();
        let previous = texref.address.replace((address, bytes, 0));
        if state.write_texref(id)? {
            state.stats.texref_fast += 1;
            return Ok(cuTexRefSetAddress_v2Out {
                ByteOffset: 0.into(),
            });
        }
        state.texrefs.get_mut(&id).unwrap().address = previous;
    }
    let mut byte_offset = 0;
    let dptr = CUdeviceptr_v2(state.devmemory.translate(address)?);
    let result = unsafe {
        cuTexRefSetAddress_v2(
            &mut byte_offset,
            state.handles.get(id)?,
            dptr,
            bytes as usize,
        )
    };
    state.texrefs.entry(id).or_default().written = None;
    // After a failure the driver's binding is unknown
    state.texrefs.entry(id).or_default().address =
        result
            .is_ok()
            .then_some((address, bytes, byte_offset as u32));
    result?;
    Ok(cuTexRefSetAddress_v2Out {
        ByteOffset: (byte_offset as u32).into(),
    })
}

fn cu_mem_get_address_range_v2(
    state: &mut State,
    input: &ArchivedcuMemGetAddressRange_v2In,
) -> Result<cuMemGetAddressRange_v2Out, CUerror> {
    let range = state
        .devmemory
        .get_range(input.dptr.to_native())
        .ok_or(CUerror::INVALID_VALUE)?;
    Ok(cuMemGetAddressRange_v2Out {
        pbase: Allocator::address_of(range.start).into(),
        psize: ((range.end - range.start) * Allocator::ALLOCATION_UNIT).into(),
    })
}

fn cu_memcpy_dtoh_async_v2(
    state: &mut State,
    input: &ArchivedcuMemcpyDtoHAsync_v2In,
) -> Result<cuMemcpyDtoHAsync_v2Out, CUerror> {
    let devptr = state.devmemory.translate(input.src_device.to_native())?;
    let stream = input.stream.to_native();
    let stream = CUstream(state.handles.get(stream)?);
    let mut dst_host = vec![0u8; input.byte_count.to_native() as usize];
    if let Some(result) = state.try_readback(stream, CUdeviceptr_v2(devptr), &mut dst_host) {
        result?;
        return Ok(cuMemcpyDtoHAsync_v2Out { dst_host });
    }
    unsafe {
        cuMemcpyDtoHAsync_v2(
            dst_host.as_mut_ptr().cast(),
            CUdeviceptr_v2(devptr),
            input.byte_count.to_native() as usize,
            stream,
        )
    }?;
    unsafe { cuStreamSynchronize(stream) }?;
    Ok(cuMemcpyDtoHAsync_v2Out { dst_host })
}

fn cu_ctx_synchronize(
    state: &mut State,
    _input: &ArchivedcuCtxSynchronizeIn,
) -> Result<cuCtxSynchronizeOut, CUerror> {
    unsafe { cuCtxSynchronize() }?;
    state.gpu_busy = false;
    state.staging_used = 0;
    Ok(cuCtxSynchronizeOut {})
}

fn cu_launch_kernel(
    state: &mut State,
    input: &ArchivedcuLaunchKernelIn,
) -> Result<cuLaunchKernelOut, CUerror> {
    let mut device = 0;
    unsafe { cuCtxGetDevice(&mut device) }?;
    let mut params = input
        .kernel_params
        .iter()
        .map(|p| p.as_ptr().cast_mut().cast::<c_void>())
        .collect::<Vec<_>>();
    let mut base64_ptr = state.devmemory.kernel_base_ptr()?;
    params.push(ptr::from_mut(&mut base64_ptr).cast());
    let function = CUfunction(state.handles.get(input.f.to_native())?);
    let function_info = state
        .modules
        .functions
        .get(&function)
        .ok_or(CUerror::INVALID_VALUE)?;
    let globals = function_info
        .globals
        .iter()
        .map(|global| global.address())
        .collect::<Vec<_>>();
    for g in globals.iter() {
        params.push(ptr::from_ref(g).cast_mut().cast());
    }
    let stream = CUstream(state.handles.get(input.stream.to_native())?);
    let name = Rc::clone(&function_info.name);
    let events = match &mut state.profiler {
        Some(profiler) => {
            let start = profiler.event()?;
            let end = profiler.event()?;
            unsafe { cuEventRecord(start, stream) }?;
            Some((profiler, start, end))
        }
        None => None,
    };
    let result = unsafe {
        cuLaunchKernel(
            function,
            input.grid_dim_x.to_native(),
            input.grid_dim_y.to_native(),
            input.grid_dim_z.to_native(),
            input.block_dim_x.to_native(),
            input.block_dim_y.to_native(),
            input.block_dim_z.to_native(),
            input.shared_mem_bytes.to_native(),
            stream,
            params.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    if let Some((profiler, start, end)) = events {
        if result.is_ok() && unsafe { cuEventRecord(end, stream) }.is_ok() {
            profiler.pending.push_back((name, start, end));
            if profiler.pending.len() > 4096 {
                profiler.collect(&mut state.stats, false);
            }
        } else {
            profiler.free_events.push(start);
            profiler.free_events.push(end);
        }
    }
    result?;
    let flush_every = FastSettings::get().flush_every;
    if flush_every > 0 {
        state.unflushed += 1;
        if state.unflushed >= flush_every {
            // Hands the queued work to the GPU, the answer (not ready) is ignored
            let _ = unsafe { cuStreamQuery(stream) };
            state.unflushed = 0;
            state.stats.flushes += 1;
        }
    }
    Ok(cuLaunchKernelOut {})
}

fn zluda_get_function_args(
    state: &mut State,
    input: &ArchivedzludaGetFunctionArgsIn,
) -> Result<zludaGetFunctionArgsOut, CUerror> {
    let hfunc = state.handles.get(input.f.to_native())?;
    let mut count = 0;
    unsafe {
        state.modules.dark_api.get_function_info(
            std::ptr::null_mut(),
            &mut count,
            CUfunction(hfunc),
        )
    }?;
    let mut arg_sizes = vec![FunctionArgInfo { size: 0, align: 0 }; count as usize];
    unsafe {
        state.modules.dark_api.get_function_info(
            arg_sizes.as_mut_ptr(),
            &mut count,
            CUfunction(hfunc),
        )
    }?;
    Ok(zludaGetFunctionArgsOut { args: arg_sizes })
}

fn cu_module_get_tex_ref(
    state: &mut State,
    hmod: u32_le,
    name: &rkyv::vec::ArchivedVec<u8>,
) -> Result<cuModuleGetTexRefOut, CUerror> {
    let hmod = state.handles.get::<CUmod_st>(hmod.to_native())?;
    let module = state
        .modules
        .modules
        .get_mut(&CUmodule(hmod))
        .ok_or(CUerror::INVALID_VALUE)?;
    let texref = match module.texrefs.entry(name.to_vec()) {
        std::collections::hash_map::Entry::Occupied(entry) => *entry.get(),
        std::collections::hash_map::Entry::Vacant(entry) => {
            let mut texref = unsafe { mem::zeroed() };
            unsafe { cuModuleGetTexRef(&mut texref, CUmodule(hmod), name.as_ptr().cast()) }?;
            let handle = state.handles.insert(texref);
            if FastSettings::get().texref {
                let mut global = unsafe { mem::zeroed() };
                let mut size = 0;
                let found = unsafe {
                    cuModuleGetGlobal_v2(
                        &mut global,
                        &mut size,
                        CUmodule(hmod),
                        name.as_ptr().cast(),
                    )
                };
                if found.is_ok() && size as u64 >= TEXREF_OBJECT_OFFSET + 8 {
                    state.texrefs.entry(handle).or_default().global = Some(global);
                }
            }
            *entry.insert(handle)
        }
    };
    Ok(cuModuleGetTexRefOut {
        texref: u32_le::from_native(texref),
    })
}

fn cu_memcpy_hto_d_async_v2(
    state: &mut State,
    input: &ArchivedcuMemcpyHtoDAsync_v2In,
) -> Result<cuMemcpyHtoDAsync_v2Out, CUerror> {
    let devptr = state.devmemory.translate(input.dst_device.to_native())?;
    let stream = CUstream(state.handles.get(input.stream.to_native())?);
    state.queue_upload(CUdeviceptr_v2(devptr), &input.src_host, stream)?;
    Ok(cuMemcpyHtoDAsync_v2Out {})
}

fn cu_mem_alloc_v2(
    state: &mut State,
    input: &ArchivedcuMemAlloc_v2In,
) -> Result<cuMemAlloc_v2Out, CUerror> {
    let fake_ptr = state.devmemory.alloc(input.bytesize.to_native())?;
    Ok(cuMemAlloc_v2Out {
        dptr: u32_le::from_native(fake_ptr),
    })
}

fn cu_module_get_global_v2(
    state: &mut State,
    input: &ArchivedcuModuleGetGlobal_v2In,
) -> Result<cuModuleGetGlobal_v2Out, CUerror> {
    let hmod = state.handles.get::<CUmod_st>(input.hmod.to_native())?;
    let module = state
        .modules
        .modules
        .get(&CUmodule(hmod))
        .ok_or(CUerror::INVALID_VALUE)?;
    let global = module
        .globals
        .iter()
        .find(|global| global.name.as_bytes() == input.name.as_slice())
        .ok_or(CUerror::NOT_FOUND)?;
    Ok(cuModuleGetGlobal_v2Out {
        dptr: u32_le::from_native(global.address()),
        bytes: u64_le::from_native(global.size as u64),
    })
}

fn cu_module_get_function(
    state: &mut State,
    input: &ArchivedcuModuleGetFunctionIn,
) -> Result<cuModuleGetFunctionOut, CUerror> {
    let mut hfunc = unsafe { mem::zeroed() };
    let hmod = state.handles.get(input.hmod.to_native())?;
    unsafe { cuModuleGetFunction(&mut hfunc, CUmodule(hmod), input.name.as_ptr().cast()) }?;
    state
        .modules
        .functions
        .entry(hfunc)
        .or_insert_with(|| Function {
            globals: Rc::clone(&state.modules.modules[&CUmodule(hmod)].globals),
            name: String::from_utf8_lossy(input.name.split(|&b| b == 0).next().unwrap_or(&[]))
                .into(),
        });
    Ok(cuModuleGetFunctionOut {
        hfunc: u32_le::from_native(state.handles.insert(hfunc.0)),
    })
}

fn cu_module_load_data(
    state: &mut State,
    input: &ArchivedcuModuleLoadDataIn,
) -> Result<cuModuleLoadDataOut, CUerror> {
    let mut module = unsafe { mem::zeroed() };
    unsafe { cuModuleLoadData(&mut module, input.image.as_ptr().cast()) }?;
    unsafe { state.modules.new_module(&mut state.devmemory, module) }?;
    Ok(cuModuleLoadDataOut {
        module: u32_le::from_native(state.handles.insert(module.0)),
    })
}

fn cu_init(input: &ArchivedcuInitIn) -> Result<cuInitOut, CUerror> {
    unsafe { cuInit(input.Flags.to_native()) }?;
    Ok(cuInitOut {})
}

fn cu_device_get_count(
    _input: &ArchivedcuDeviceGetCountIn,
) -> Result<cuDeviceGetCountOut, CUerror> {
    Ok(cuDeviceGetCountOut { count: 1 })
}

fn cu_device_get_attribute(
    state: &mut State,
    input: &ArchivedcuDeviceGetAttributeIn,
) -> Result<cuDeviceGetAttributeOut, CUerror> {
    if input.dev.to_native() != state.device {
        return Err(CUerror::INVALID_DEVICE);
    }
    let mut pi = 0;
    unsafe {
        cuDeviceGetAttribute(
            &mut pi,
            CUdevice_attribute_enum(input.attrib.to_native()),
            state.device,
        )
    }?;
    Ok(cuDeviceGetAttributeOut { pi })
}

fn cu_device_get(
    state: &mut State,
    _input: &ArchivedcuDeviceGetIn,
) -> Result<cuDeviceGetOut, CUerror> {
    Ok(cuDeviceGetOut {
        device: state.device.into(),
    })
}

fn cu_device_get_name(
    state: &mut State,
    input: &ArchivedcuDeviceGetNameIn,
) -> Result<cuDeviceGetNameOut, CUerror> {
    if input.dev.to_native() != state.device {
        return Err(CUerror::INVALID_DEVICE);
    }
    let mut name = vec![0u8; input.len.to_native() as usize];
    unsafe {
        cuDeviceGetName(
            name.as_mut_ptr().cast(),
            input.len.to_native(),
            state.device,
        )
    }?;
    if let Some(pos) = name.iter().copied().position(|c| c == 0) {
        name.truncate(pos);
    }
    Ok(cuDeviceGetNameOut { name })
}

fn cu_device_total_mem_v2(
    state: &mut State,
    input: &ArchivedcuDeviceTotalMem_v2In,
) -> Result<cuDeviceTotalMem_v2Out, CUerror> {
    if input.dev.to_native() != state.device {
        return Err(CUerror::INVALID_DEVICE);
    }
    let mut bytes = 0usize;
    unsafe { cuDeviceTotalMem_v2(&mut bytes, state.device) }?;
    Ok(cuDeviceTotalMem_v2Out {
        bytes: u64_le::from_native(bytes as u64),
    })
}

fn cu_driver_get_version(
    _input: &ArchivedcuDriverGetVersionIn,
) -> Result<cuDriverGetVersionOut, CUerror> {
    let mut driver_version = 0;
    unsafe { cuDriverGetVersion(&mut driver_version) }?;
    Ok(cuDriverGetVersionOut {
        driverVersion: driver_version,
    })
}

fn cu_ctx_get_api_version(
    state: &mut State,
    _input: &ArchivedcuCtxGetApiVersionIn,
) -> Result<cuCtxGetApiVersionOut, CUerror> {
    let mut version = 0;
    unsafe { cuCtxGetApiVersion(state.ctx, &mut version) }?;
    Ok(cuCtxGetApiVersionOut { version })
}

fn handle_cuda_function<In: rkyv::Archive + Portable, Out: Portable>(
    local: &mut Endpoint,
    remote: &mut Endpoint,
    handler: impl FnOnce(&In::Archived) -> Result<Out, CUerror>,
) {
    let input = local.shared_memory.read_body();
    match handler(&input) {
        Ok(output) => {
            remote.shared_memory.write_header(0);
            remote.shared_memory.write_body(&output);
        }
        Err(e) => remote.shared_memory.write_header(e.0.get()),
    }
    unsafe { SignalObjectAndWait(*remote.event, *local.event, INFINITE, false) };
}

fn handle_cuda_function_framed_out_impl<In: Archive + Portable, Out>(
    local: &mut Endpoint,
    remote: &mut Endpoint,
    arena: &mut stumpalo::Arena,
    handler: impl FnOnce(&In::Archived) -> Result<Out, CUerror>,
) -> Result<(), CUerror>
where
    Out: for<'a, 'b> Serialize<Serializer<'a, 'b>>,
{
    let input = local.shared_memory.read_body();
    let output = handler(&input)?;
    remote.shared_memory.write_header(0);
    let old_shmem = remote.shared_memory.serialize_body(arena, &output)?;
    if let Some(mut old_shmem) = old_shmem {
        remote.shared_memory.write_header(0);
        old_shmem.write_header(u32::MAX);
        old_shmem.write_buffer(remote.shared_memory.name.as_bytes());
    }
    Ok(())
}

fn handle_cuda_function_framed_out<In: Archive + Portable, Out>(
    local: &mut Endpoint,
    remote: &mut Endpoint,
    arena: &mut stumpalo::Arena,
    handler: impl FnOnce(&In::Archived) -> Result<Out, CUerror>,
) where
    Out: for<'a, 'b> Serialize<Serializer<'a, 'b>>,
{
    if let Err(err) = handle_cuda_function_framed_out_impl::<In, Out>(local, remote, arena, handler)
    {
        remote.shared_memory.write_header(err.0.get());
    }
    unsafe { SignalObjectAndWait(*remote.event, *local.event, INFINITE, false) };
}

fn handle_cuda_function_framed_in_impl<In: Archive, Out: Portable>(
    local: &mut Endpoint,
    remote: &mut Endpoint,
    handler: impl FnOnce(&In::Archived) -> Result<Out, CUerror>,
) -> Result<(), CUerror>
where
    Out: for<'a, 'b> Serialize<Serializer<'a, 'b>>,
{
    let input = local.shared_memory.deserialize_body2::<In>();
    match handler(input) {
        Ok(output) => {
            remote.shared_memory.write_header(0);
            remote.shared_memory.write_body(&output);
        }
        Err(e) => remote.shared_memory.write_header(e.0.get()),
    }
    Ok(())
}

fn handle_cuda_function_framed_in<In: Archive, Out: Portable>(
    local: &mut Endpoint,
    remote: &mut Endpoint,
    handler: impl FnOnce(&In::Archived) -> Result<Out, CUerror>,
) where
    Out: for<'a, 'b> Serialize<Serializer<'a, 'b>>,
{
    if let Err(err) = handle_cuda_function_framed_in_impl::<In, Out>(local, remote, handler) {
        remote.shared_memory.write_header(err.0.get());
    }
    unsafe { SignalObjectAndWait(*remote.event, *local.event, INFINITE, false) };
}

macro_rules! nop {
    ($($abi:literal fn $fn_name:ident( $($arg_id:ident : $arg_type:ty),* ) -> $ret_type:ty;)*) => {};
}

macro_rules! implemented {
    ($($abi:literal fn $fn_name:ident( $($arg_id:ident : $arg_type:ty),* ) -> $ret_type:ty;)*) => {
        $(
            #[link(name = "nvcuda", kind = "raw-dylib")]
            unsafe extern $abi {
                fn $fn_name ( $( $arg_id : $arg_type),* ) -> $ret_type;
            }
        )*

    };
}

cuda_function_declarations! {
    nop,
    implemented <= [
        // cuCtxCreate_v2,
        // cuCtxDetach,
        cuCtxGetApiVersion,
        // cuCtxGetCurrent,
        cuCtxGetDevice,
        cuCtxSynchronize,
        cuDeviceComputeCapability,
        // cuDeviceGet,
        cuDeviceGetAttribute,
        // cuDeviceGetCount,
        cuDeviceGetName,
        cuDeviceGetProperties,
        cuDeviceTotalMem_v2,
        cuDriverGetVersion,
        cuEventCreate,
        cuEventDestroy_v2,
        cuEventElapsedTime,
        cuEventQuery,
        cuEventRecord,
        cuEventSynchronize,
        cuFuncGetAttribute,
        cuGetExportTable,
        cuInit,
        cuLaunchKernel,
        cuMemAlloc_v2,
        // cuMemFreeHost,
        // cuMemFree_v2,
        // cuMemGetAddressRange_v2,
        cuMemHostAlloc,
        cuMemHostGetDevicePointer_v2,
        cuMemcpyDtoD_v2,
        cuMemcpyDtoDAsync_v2,
        cuMemcpyDtoHAsync_v2,
        cuMemcpyHtoD_v2,
        cuMemcpyHtoDAsync_v2,
        cuMemsetD8_v2,
        cuModuleGetFunction,
        cuModuleGetGlobal_v2,
        cuTexObjectCreate,
        cuTexObjectDestroy,
        cuModuleGetTexRef,
        cuModuleLoadData,
        cuModuleUnload,
        cuStreamCreate,
        cuStreamDestroy_v2,
        cuStreamQuery,
        // cuTexRefSetAddressMode,
        cuTexRefSetAddress_v2,
        // cuTexRefSetFilterMode,
        cuTexRefSetFlags,
        cuTexRefSetFormat,
        // cuTexRefSetMaxAnisotropy,
        // cuTexRefSetMipmapFilterMode,
        // cuTexRefSetMipmapLevelBias,
        // cuTexRefSetMipmapLevelClamp,
        cuStreamSynchronize,
        cuMemsetD32_v2,
        cuMemcpyDtoH_v2,
        cuDevicePrimaryCtxRetain,
        cuCtxSetCurrent,
    ]
}
