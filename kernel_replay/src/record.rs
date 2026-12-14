//! Recording side: tracks the CUDA state an application builds up and writes a
//! capture of selected kernel launches.
//!
//! The owner (zluda_trace) forwards the relevant CUDA calls to the `on_*`
//! methods and brackets every kernel launch with [`Recorder::pre_launch`] and
//! [`Recorder::post_launch`]. Handles are passed as plain integers.

use crate::format::*;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

/// Access to the device that is being recorded
pub trait Device {
    fn read(&mut self, addr: u64, out: &mut [u8]) -> Result<(), String>;
    /// Wait until all previously launched work has finished
    fn synchronize(&mut self) -> Result<(), String>;
}

#[derive(Debug, Clone, PartialEq)]
pub enum RegionSelection {
    /// Snapshot every live allocation. Faithful, but slow with large heaps.
    All,
    /// Snapshot only allocations that the kernel arguments or textures point
    /// into. Misses memory reached through pointers stored in device memory.
    Args,
}

/// Default for `ZLUDA_CAPTURE_MAX_MB`
pub const DEFAULT_MAX_MB: u64 = 4096;

#[derive(Debug, Clone)]
pub struct Settings {
    pub dir: PathBuf,
    /// How many launches of each kernel to capture
    pub per_kernel: u64,
    /// How many launches of each kernel to let pass before capturing
    pub skip: u64,
    /// After `skip`, capture only every n-th launch of each kernel
    pub every: u64,
    /// If not empty, capture only kernels whose name contains one of these
    pub kernels: Vec<String>,
    pub regions: RegionSelection,
    /// Stop capturing new launches once the capture holds this many bytes.
    /// A launch that is already being captured still finishes, so the
    /// capture can end up larger by up to two snapshots of the GPU memory.
    pub max_bytes: u64,
}

impl Settings {
    /// Reads the settings from the environment. Returns `None` when capturing
    /// was not requested.
    ///
    /// * `ZLUDA_CAPTURE_DIR=<dir>` enables capturing into `<dir>`
    /// * `ZLUDA_CAPTURE=1` enables capturing into `<default_parent>/capture`
    /// * `ZLUDA_CAPTURE_PER_KERNEL`, `ZLUDA_CAPTURE_SKIP`, `ZLUDA_CAPTURE_EVERY`,
    ///   `ZLUDA_CAPTURE_KERNELS` (comma separated substrings),
    ///   `ZLUDA_CAPTURE_REGIONS` (`all` or `args`),
    ///   `ZLUDA_CAPTURE_MAX_MB` (size limit in MiB, `0` for none)
    pub fn from_env(default_parent: Option<&Path>) -> Option<Self> {
        Self::from_lookup(default_parent, |name| std::env::var(name).ok())
    }

    pub fn from_lookup(
        default_parent: Option<&Path>,
        lookup: impl Fn(&str) -> Option<String>,
    ) -> Option<Self> {
        let dir = match lookup("ZLUDA_CAPTURE_DIR") {
            Some(dir) if !dir.is_empty() => PathBuf::from(dir),
            _ => {
                let enabled = lookup("ZLUDA_CAPTURE").is_some_and(|v| v != "0" && !v.is_empty());
                if !enabled {
                    return None;
                }
                default_parent?.join("capture")
            }
        };
        let number = |name: &str, default: u64| {
            lookup(name)
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(default)
        };
        let kernels = lookup("ZLUDA_CAPTURE_KERNELS")
            .map(|v| {
                v.split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect()
            })
            .unwrap_or_default();
        let regions = match lookup("ZLUDA_CAPTURE_REGIONS").as_deref() {
            Some("args") => RegionSelection::Args,
            _ => RegionSelection::All,
        };
        Some(Settings {
            dir,
            per_kernel: number("ZLUDA_CAPTURE_PER_KERNEL", 2),
            skip: number("ZLUDA_CAPTURE_SKIP", 0),
            every: number("ZLUDA_CAPTURE_EVERY", 1).max(1),
            kernels,
            regions,
            max_bytes: match number("ZLUDA_CAPTURE_MAX_MB", DEFAULT_MAX_MB) {
                0 => u64::MAX,
                mb => mb.saturating_mul(1024 * 1024),
            },
        })
    }
}

#[derive(Clone)]
enum LiveKind {
    Alloc,
    Global { module: u64, name: String },
}

#[derive(Clone)]
struct LiveRegion {
    size: u64,
    kind: LiveKind,
}

#[derive(Default, Clone)]
struct LiveTexture {
    module: u64,
    name: String,
    binding: Option<(u64, u64)>,
    format: Option<u32>,
    components: Option<i32>,
    flags: Option<u32>,
    filter_mode: Option<u32>,
    address_modes: Vec<(i32, u32)>,
}

#[derive(Default)]
struct KernelCounter {
    seen: u64,
    captured: u64,
}

pub struct LaunchParams<'a> {
    pub function: u64,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared_mem_bytes: u32,
    /// Packed parameter buffer. `None` if the launch used a parameter passing
    /// style that the recorder can't capture.
    pub args: Option<&'a [u8]>,
}

/// A launch that had its "pre" state captured and waits for the launch to end
pub struct Pending {
    launch: Launch,
}

pub struct Recorder {
    store: Store,
    settings: Settings,
    pointer_size: u8,
    regions: BTreeMap<u64, LiveRegion>,
    module_hashes: HashMap<u64, String>,
    functions: HashMap<u64, (u64, String)>,
    textures: HashMap<u64, LiveTexture>,
    counters: HashMap<String, KernelCounter>,
    seq: u64,
    unsupported_args_logged: bool,
    size_limit_logged: bool,
}

impl Recorder {
    pub fn new(settings: Settings, pointer_size: u8, executable: String) -> std::io::Result<Self> {
        let mut dir = settings.dir.clone();
        // Never mix two runs in one capture
        let mut suffix = 1;
        while dir.join("capture.json").exists() {
            dir = PathBuf::from(format!("{}_{}", settings.dir.display(), suffix));
            suffix += 1;
        }
        let store = Store::create(
            &dir,
            &CaptureInfo {
                version: FORMAT_VERSION,
                pointer_size,
                executable,
            },
        )?;
        Ok(Recorder {
            store,
            settings,
            pointer_size,
            regions: BTreeMap::new(),
            module_hashes: HashMap::new(),
            functions: HashMap::new(),
            textures: HashMap::new(),
            counters: HashMap::new(),
            seq: 0,
            unsupported_args_logged: false,
            size_limit_logged: false,
        })
    }

    pub fn dir(&self) -> &Path {
        self.store.root()
    }

    pub fn on_alloc(&mut self, addr: u64, size: u64) {
        if addr != 0 && size != 0 {
            self.regions.insert(
                addr,
                LiveRegion {
                    size,
                    kind: LiveKind::Alloc,
                },
            );
        }
    }

    pub fn on_free(&mut self, addr: u64) {
        if matches!(
            self.regions.get(&addr),
            Some(LiveRegion {
                kind: LiveKind::Alloc,
                ..
            })
        ) {
            self.regions.remove(&addr);
        }
    }

    /// PTX text of a loaded module. Only the first text of a module is kept.
    pub fn on_module_ptx(&mut self, module: u64, ptx: &[u8]) {
        if self.module_hashes.contains_key(&module) {
            return;
        }
        // Loaders pass null-terminated text, the terminator is not content
        let ptx = match ptx.iter().position(|b| *b == 0) {
            Some(end) => &ptx[..end],
            None => ptx,
        };
        match self.store.put_module(ptx) {
            Ok(hash) => {
                self.module_hashes.insert(module, hash);
            }
            Err(e) => self.store.log_error(&format!("saving module: {e}")),
        }
    }

    pub fn on_module_unload(&mut self, module: u64) {
        self.module_hashes.remove(&module);
        self.functions.retain(|_, (m, _)| *m != module);
        self.textures.retain(|_, t| t.module != module);
        self.regions.retain(|_, r| match &r.kind {
            LiveKind::Global { module: m, .. } => *m != module,
            LiveKind::Alloc => true,
        });
    }

    pub fn on_function(&mut self, function: u64, module: u64, name: &str) {
        self.functions.insert(function, (module, name.to_string()));
    }

    pub fn on_global(&mut self, module: u64, name: &str, addr: u64, size: u64) {
        if addr != 0 && size != 0 {
            self.regions.insert(
                addr,
                LiveRegion {
                    size,
                    kind: LiveKind::Global {
                        module,
                        name: name.to_string(),
                    },
                },
            );
        }
    }

    pub fn on_texture(&mut self, texture: u64, module: u64, name: &str) {
        self.textures.entry(texture).or_insert_with(|| LiveTexture {
            module,
            name: name.to_string(),
            ..Default::default()
        });
    }

    pub fn on_texture_address(&mut self, texture: u64, addr: u64, bytes: u64) {
        if let Some(t) = self.textures.get_mut(&texture) {
            t.binding = Some((addr, bytes));
        }
    }

    pub fn on_texture_format(&mut self, texture: u64, format: u32, components: i32) {
        if let Some(t) = self.textures.get_mut(&texture) {
            t.format = Some(format);
            t.components = Some(components);
        }
    }

    pub fn on_texture_flags(&mut self, texture: u64, flags: u32) {
        if let Some(t) = self.textures.get_mut(&texture) {
            t.flags = Some(flags);
        }
    }

    pub fn on_texture_filter_mode(&mut self, texture: u64, mode: u32) {
        if let Some(t) = self.textures.get_mut(&texture) {
            t.filter_mode = Some(mode);
        }
    }

    pub fn on_texture_address_mode(&mut self, texture: u64, dim: i32, mode: u32) {
        if let Some(t) = self.textures.get_mut(&texture) {
            t.address_modes.retain(|(d, _)| *d != dim);
            t.address_modes.push((dim, mode));
        }
    }

    fn find_region(&self, addr: u64) -> Option<(u64, &LiveRegion)> {
        let (base, region) = self.regions.range(..=addr).next_back()?;
        (addr - base < region.size).then_some((*base, region))
    }

    fn should_capture(&mut self, kernel: &str) -> bool {
        if !self.settings.kernels.is_empty()
            && !self.settings.kernels.iter().any(|k| kernel.contains(k))
        {
            return false;
        }
        let counter = self.counters.entry(kernel.to_string()).or_default();
        let index = counter.seen;
        counter.seen += 1;
        if index < self.settings.skip || counter.captured >= self.settings.per_kernel {
            return false;
        }
        if (index - self.settings.skip) % self.settings.every != 0 {
            return false;
        }
        counter.captured += 1;
        true
    }

    fn snapshot(
        store: &mut Store,
        dev: &mut dyn Device,
        addr: u64,
        size: u64,
    ) -> Result<Vec<String>, String> {
        let mut hashes = Vec::with_capacity(chunk_count(size));
        let mut buffer = vec![0u8; CHUNK_SIZE];
        for index in 0..chunk_count(size) {
            let chunk = &mut buffer[..chunk_len(size, index)];
            dev.read(addr + (index * CHUNK_SIZE) as u64, chunk)?;
            hashes.push(store.put_chunk(chunk).map_err(|e| e.to_string())?);
        }
        Ok(hashes)
    }

    /// Call right before the kernel is launched. Returns `None` if this launch
    /// is not going to be captured.
    pub fn pre_launch(&mut self, dev: &mut dyn Device, params: LaunchParams) -> Option<Pending> {
        let (module, kernel) = self.functions.get(&params.function)?.clone();
        let Some(args) = params.args else {
            if !self.unsupported_args_logged {
                self.unsupported_args_logged = true;
                self.store.log_error(&format!(
                    "kernel {kernel} was launched with kernelParams instead of a parameter buffer, such launches are not captured"
                ));
            }
            return None;
        };
        if self.store.bytes_written() >= self.settings.max_bytes {
            if !self.size_limit_logged {
                self.size_limit_logged = true;
                self.store.log_error(&format!(
                    "capture reached its size limit of {} bytes, no further launches are captured (ZLUDA_CAPTURE_MAX_MB)",
                    self.settings.max_bytes
                ));
            }
            return None;
        }
        if !self.should_capture(&kernel) {
            return None;
        }
        let Some(module_hash) = self.module_hashes.get(&module).cloned() else {
            self.store
                .log_error(&format!("kernel {kernel}: no PTX text for its module"));
            return None;
        };
        let mut notes = Vec::new();
        if let Err(e) = dev.synchronize() {
            notes.push(format!("synchronize before launch failed: {e}"));
        }

        // Pointer-sized words in the arguments that land in a live region
        let ptr_size = self.pointer_size as usize;
        let mut arg_targets = Vec::new();
        for offset in (0..args.len().saturating_sub(ptr_size - 1)).step_by(ptr_size) {
            let mut word = [0u8; 8];
            word[..ptr_size].copy_from_slice(&args[offset..offset + ptr_size]);
            let value = u64::from_le_bytes(word);
            if let Some((base, region)) = self.find_region(value) {
                // Globals of other modules are not captured
                let foreign =
                    matches!(&region.kind, LiveKind::Global { module: m, .. } if *m != module);
                if !foreign {
                    arg_targets.push((offset as u32, base, value - base));
                }
            }
        }
        let live_textures = self
            .textures
            .values()
            .filter(|t| t.module == module && t.binding.is_some())
            .cloned()
            .collect::<Vec<_>>();

        let selected = self
            .regions
            .iter()
            .filter(|(base, region)| match &region.kind {
                LiveKind::Global { module: m, .. } => *m == module,
                LiveKind::Alloc => match self.settings.regions {
                    RegionSelection::All => true,
                    RegionSelection::Args => {
                        arg_targets.iter().any(|(_, b, _)| b == *base)
                            || live_textures.iter().any(|t| {
                                let (addr, _) = t.binding.unwrap();
                                addr >= **base && addr - **base < region.size
                            })
                    }
                },
            })
            .map(|(base, region)| (*base, region.clone()))
            .collect::<Vec<_>>();

        let mut regions = Vec::with_capacity(selected.len());
        for (id, (addr, region)) in selected.into_iter().enumerate() {
            let (pre, error) = match Self::snapshot(&mut self.store, dev, addr, region.size) {
                Ok(pre) => (pre, None),
                Err(e) => (Vec::new(), Some(e)),
            };
            regions.push(Region {
                id: id as u32,
                kind: match region.kind {
                    LiveKind::Alloc => RegionKind::Alloc,
                    LiveKind::Global { name, .. } => RegionKind::Global { name },
                },
                addr,
                size: region.size,
                pre,
                post: Vec::new(),
                error,
            });
        }
        let region_id = |base: u64| regions.iter().find(|r| r.addr == base).map(|r| r.id);
        let arg_pointers = arg_targets
            .iter()
            .filter_map(|(offset, base, region_offset)| {
                Some(ArgPointer {
                    offset: *offset,
                    region: region_id(*base)?,
                    region_offset: *region_offset,
                })
            })
            .collect();
        let mut textures = live_textures
            .into_iter()
            .map(|t| {
                let (addr, bytes) = t.binding.unwrap();
                let target = regions.iter().find(|r| r.contains(addr));
                Texture {
                    name: t.name,
                    addr,
                    bytes,
                    region: target.map(|r| r.id),
                    region_offset: target.map(|r| addr - r.addr).unwrap_or(0),
                    format: t.format,
                    components: t.components,
                    flags: t.flags,
                    filter_mode: t.filter_mode,
                    address_modes: t.address_modes,
                }
            })
            .collect::<Vec<_>>();
        textures.sort_by(|a, b| a.name.cmp(&b.name));

        self.seq += 1;
        Some(Pending {
            launch: Launch {
                seq: self.seq,
                kernel,
                module: module_hash,
                grid: params.grid,
                block: params.block,
                shared_mem_bytes: params.shared_mem_bytes,
                args: to_hex(args),
                arg_pointers,
                regions,
                textures,
                result: 0,
                notes,
            },
        })
    }

    /// Call after the kernel launch returned, `result` is the raw `CUresult`
    pub fn post_launch(&mut self, dev: &mut dyn Device, pending: Pending, result: u32) {
        let mut launch = pending.launch;
        launch.result = result;
        if let Err(e) = dev.synchronize() {
            launch
                .notes
                .push(format!("synchronize after launch failed: {e}"));
        }
        for region in launch.regions.iter_mut() {
            if region.error.is_some() {
                continue;
            }
            match Self::snapshot(&mut self.store, dev, region.addr, region.size) {
                Ok(post) => region.post = post,
                Err(e) => region.error = Some(e),
            }
        }
        if let Err(e) = self.store.put_launch(&launch) {
            self.store
                .log_error(&format!("saving launch {}: {e}", launch.seq));
        }
    }
}
