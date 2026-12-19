//! Replaying side: rebuilds the recorded memory on another driver, launches
//! the kernel and compares what it wrote.

use crate::diff::{diff_region, RegionDiff, Tolerance};
use crate::format::*;
use serde::Serialize;

/// The GPU driver a capture is replayed on. Handles are plain integers.
pub trait Driver {
    fn alloc(&mut self, size: u64) -> Result<u64, String>;
    fn free(&mut self, addr: u64) -> Result<(), String>;
    fn write(&mut self, addr: u64, data: &[u8]) -> Result<(), String>;
    fn read(&mut self, addr: u64, out: &mut [u8]) -> Result<(), String>;
    fn load_module(&mut self, ptx: &[u8]) -> Result<u64, String>;
    fn unload_module(&mut self, module: u64) -> Result<(), String>;
    fn get_function(&mut self, module: u64, name: &str) -> Result<u64, String>;
    /// Returns address and size of a module global
    fn get_global(&mut self, module: u64, name: &str) -> Result<(u64, u64), String>;
    fn get_texture(&mut self, module: u64, name: &str) -> Result<u64, String>;
    fn texture_set_format(
        &mut self,
        texture: u64,
        format: u32,
        components: i32,
    ) -> Result<(), String>;
    fn texture_set_address(&mut self, texture: u64, addr: u64, bytes: u64) -> Result<(), String>;
    fn texture_set_flags(&mut self, texture: u64, flags: u32) -> Result<(), String>;
    fn texture_set_filter_mode(&mut self, texture: u64, mode: u32) -> Result<(), String>;
    fn texture_set_address_mode(&mut self, texture: u64, dim: i32, mode: u32)
        -> Result<(), String>;
    fn launch(
        &mut self,
        function: u64,
        grid: [u32; 3],
        block: [u32; 3],
        shared_mem_bytes: u32,
        args: &[u8],
    ) -> Result<(), String>;
    /// Launch with one pointer per parameter (`kernelParams`) instead of a
    /// packed buffer, the parameters are at `layout` in `args`
    fn launch_with_kernel_params(
        &mut self,
        function: u64,
        grid: [u32; 3],
        block: [u32; 3],
        shared_mem_bytes: u32,
        args: &[u8],
        layout: &[crate::ptx_params::ParamSlot],
    ) -> Result<(), String> {
        let _ = layout;
        self.launch(function, grid, block, shared_mem_bytes, args)
    }
    /// Starts timing GPU work, see `Options::time`. Drivers that can't time
    /// keep both default timer functions
    fn timer_start(&mut self) -> Result<(), String> {
        Ok(())
    }
    /// GPU time since `timer_start` in microseconds
    fn timer_stop(&mut self) -> Result<Option<f64>, String> {
        Ok(None)
    }
    fn synchronize(&mut self) -> Result<(), String>;
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Options {
    pub tolerance: Tolerance,
    /// Also rewrite words inside input memory that look like device pointers.
    /// Needed for kernels that follow pointers stored in device memory, but a
    /// float or integer that happens to equal a recorded address is rewritten
    /// too.
    pub relocate_embedded: bool,
    /// With `relocate_embedded`, only rewrite words whose value is a multiple
    /// of this. Real pointers are aligned to their data, small floats that
    /// look like addresses mostly aren't. 0 and 1 rewrite every candidate.
    pub relocate_align: u64,
    /// With `relocate_embedded`, rewrite only inside module globals (such as
    /// tables of pointers in constant memory), never inside allocations.
    /// Allocations often hold packed indices that look like addresses.
    pub relocate_globals_only: bool,
    /// Launch with `kernelParams` (one pointer per parameter, the layout read
    /// from the PTX) instead of the packed buffer most recordings use
    pub kernel_params: bool,
    /// Keep the replayed contents of every region that differs, see
    /// `LaunchReport::actual`
    pub keep_actual: bool,
    /// Try to give every allocation the address it had in the recording, so
    /// that pointers stored in memory need no rewriting. Falls back to
    /// relocation when the driver hands out other addresses.
    pub same_addresses: bool,
    /// Time the launch on the GPU (`LaunchReport::gpu_us`), and after
    /// checking its result restore the recorded input memory and launch it
    /// `time_repeats` more times (`gpu_us_median`). Single timings can be
    /// off by tens of microseconds on AMD, the median of several is not
    pub time: bool,
    pub time_repeats: u32,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    /// Every byte is identical (up to moved pointers)
    Exact,
    /// Only floating point differences inside the tolerance
    WithinTolerance,
    Mismatch,
    /// The launch could not be replayed
    Error,
}

#[derive(Debug, Clone, Serialize)]
pub struct LaunchReport {
    pub seq: u64,
    pub kernel: String,
    pub status: Status,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// Regions that are not identical
    pub regions: Vec<RegionDiff>,
    /// The recorded launch changed no memory, so this launch proves nothing
    pub no_recorded_output: bool,
    /// Pointer-like words found in input memory, see `Options::relocate_embedded`
    pub embedded_pointer_candidates: u64,
    pub embedded_pointers_relocated: bool,
    /// Every allocation got its recorded address, see `Options::same_addresses`
    pub same_addresses: bool,
    /// GPU time of the launch in microseconds, see `Options::time`
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_us: Option<f64>,
    /// Median of that launch and its repeats
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_us_median: Option<f64>,
    pub notes: Vec<String>,
    /// With `Options::keep_actual`: region id and its contents after the
    /// replayed launch, for every region that differs
    #[serde(skip)]
    pub actual: Vec<(u32, Vec<u8>)>,
}

/// Maps recorded device addresses to addresses in the replay
struct AddressMap<'a> {
    regions: Vec<&'a Region>,
    new_base: Vec<u64>,
}

impl<'a> AddressMap<'a> {
    fn translate(&self, addr: u64) -> Option<u64> {
        self.regions
            .iter()
            .zip(&self.new_base)
            .find(|(region, _)| region.contains(addr))
            .map(|(region, base)| base + (addr - region.addr))
    }

    fn base_of(&self, id: u32) -> Option<u64> {
        self.regions
            .iter()
            .zip(&self.new_base)
            .find(|(region, _)| region.id == id)
            .map(|(_, base)| *base)
    }
}

fn read_word(data: &[u8], offset: usize, size: usize) -> u64 {
    let mut word = [0u8; 8];
    word[..size].copy_from_slice(&data[offset..offset + size]);
    u64::from_le_bytes(word)
}

fn write_word(data: &mut [u8], offset: usize, size: usize, value: u64) {
    data[offset..offset + size].copy_from_slice(&value.to_le_bytes()[..size]);
}

/// Allocate `size` bytes, at `target` if the driver allows: allocations below
/// it are filled with placeholder allocations (kept in `fillers` until the
/// launch ends). Works with allocators that hand out the lowest or the best
/// fitting free range, such as ZLUDA's 32-bit one. Returns wherever the block
/// ended up.
fn alloc_at(
    driver: &mut dyn Driver,
    target: u64,
    size: u64,
    fillers: &mut Vec<u64>,
) -> Result<u64, String> {
    for _ in 0..64 {
        let block = driver.alloc(size)?;
        if block == target || block > target {
            return Ok(block);
        }
        driver.free(block)?;
        let filler = driver.alloc(target - block)?;
        fillers.push(filler);
        if filler != block {
            // An allocator that doesn't reuse the freed range: give up
            return driver.alloc(size);
        }
    }
    driver.alloc(size)
}

struct Resources {
    module: Option<u64>,
    allocations: Vec<u64>,
}

/// Replay one launch and compare the result with the recording.
pub fn replay_launch(
    store: &Store,
    info: &CaptureInfo,
    launch: &Launch,
    driver: &mut dyn Driver,
    options: Options,
) -> LaunchReport {
    let mut report = LaunchReport {
        seq: launch.seq,
        kernel: launch.kernel.clone(),
        status: Status::Error,
        error: None,
        regions: Vec::new(),
        no_recorded_output: false,
        embedded_pointer_candidates: 0,
        embedded_pointers_relocated: options.relocate_embedded,
        same_addresses: false,
        gpu_us: None,
        gpu_us_median: None,
        notes: launch.notes.clone(),
        actual: Vec::new(),
    };
    let mut resources = Resources {
        module: None,
        allocations: Vec::new(),
    };
    let result = replay_inner(
        store,
        info,
        launch,
        driver,
        options,
        &mut report,
        &mut resources,
    );
    for addr in resources.allocations {
        if let Err(e) = driver.free(addr) {
            report.notes.push(format!("freeing memory failed: {e}"));
        }
    }
    if let Some(module) = resources.module {
        if let Err(e) = driver.unload_module(module) {
            report.notes.push(format!("unloading module failed: {e}"));
        }
    }
    match result {
        Ok(status) => report.status = status,
        Err(e) => {
            report.status = Status::Error;
            report.error = Some(e);
        }
    }
    report
}

fn replay_inner(
    store: &Store,
    info: &CaptureInfo,
    launch: &Launch,
    driver: &mut dyn Driver,
    options: Options,
    report: &mut LaunchReport,
    resources: &mut Resources,
) -> Result<Status, String> {
    let ptr_size = info.pointer_size as usize;
    if ptr_size != 4 && ptr_size != 8 {
        return Err(format!("unsupported pointer size {ptr_size}"));
    }
    if launch.result != 0 {
        return Err(format!(
            "the recorded launch failed with CUresult {}",
            launch.result
        ));
    }
    if let Some(region) = launch.regions.iter().find(|r| r.error.is_some()) {
        return Err(format!(
            "region {} was not recorded: {}",
            region.id,
            region.error.as_deref().unwrap_or_default()
        ));
    }

    let ptx = store
        .get_module(&launch.module)
        .map_err(|e| format!("reading module {}: {e}", launch.module))?;
    let module = driver.load_module(&ptx)?;
    resources.module = Some(module);

    let mut map = AddressMap {
        regions: launch.regions.iter().collect(),
        new_base: Vec::with_capacity(launch.regions.len()),
    };
    // Allocations that were adjacent in the recording are allocated as one
    // block with the same layout. Programs such as PhysX manage their memory
    // in blocks of their own and a buffer can span two adjacent allocations.
    let mut alloc_order = launch
        .regions
        .iter()
        .enumerate()
        .filter(|(_, r)| matches!(r.kind, RegionKind::Alloc))
        .map(|(i, r)| (r.addr, r.size, i))
        .collect::<Vec<_>>();
    alloc_order.sort();
    let mut alloc_base = vec![None; launch.regions.len()];
    let mut run_start = 0;
    while run_start < alloc_order.len() {
        let mut run_end = run_start + 1;
        while run_end < alloc_order.len()
            && alloc_order[run_end - 1].0 + alloc_order[run_end - 1].1 == alloc_order[run_end].0
        {
            run_end += 1;
        }
        let first = alloc_order[run_start].0;
        let (last_addr, last_size, _) = alloc_order[run_end - 1];
        let size = last_addr + last_size - first;
        let block = if options.same_addresses {
            alloc_at(driver, first, size, &mut resources.allocations)?
        } else {
            driver.alloc(size)?
        };
        resources.allocations.push(block);
        for &(addr, _, index) in &alloc_order[run_start..run_end] {
            alloc_base[index] = Some(block + (addr - first));
        }
        run_start = run_end;
    }
    for (index, region) in launch.regions.iter().enumerate() {
        let base = match &region.kind {
            RegionKind::Alloc => alloc_base[index].unwrap(),
            RegionKind::Global { name } => {
                let (addr, size) = driver.get_global(module, name)?;
                if size != region.size {
                    return Err(format!(
                        "global {name} has size {size}, the recording has {}",
                        region.size
                    ));
                }
                addr
            }
        };
        map.new_base.push(base);
    }
    report.same_addresses = launch
        .regions
        .iter()
        .zip(&map.new_base)
        .all(|(r, base)| !matches!(r.kind, RegionKind::Alloc) || r.addr == *base);
    if options.same_addresses && !report.same_addresses {
        if let Some((region, base)) = launch
            .regions
            .iter()
            .zip(&map.new_base)
            .find(|(r, base)| matches!(r.kind, RegionKind::Alloc) && r.addr != **base)
        {
            report.notes.push(format!(
                "allocations did not get their recorded addresses ({:#x} got {base:#x}), relocated",
                region.addr
            ));
        }
    }

    // Upload the recorded input memory, kept for timed repeats
    let mut uploaded = Vec::new();
    for (region, base) in launch.regions.iter().zip(map.new_base.clone()) {
        let mut data = store
            .get_region(region.size, &region.pre)
            .map_err(|e| format!("reading region {}: {e}", region.id))?;
        for offset in (0..data.len().saturating_sub(ptr_size - 1)).step_by(ptr_size) {
            let value = read_word(&data, offset, ptr_size);
            if let Some(translated) = map.translate(value) {
                report.embedded_pointer_candidates += 1;
                let in_scope = !options.relocate_globals_only
                    || matches!(region.kind, RegionKind::Global { .. });
                if options.relocate_embedded
                    && in_scope
                    && value % options.relocate_align.max(1) == 0
                {
                    write_word(&mut data, offset, ptr_size, translated);
                }
            }
        }
        driver.write(base, &data)?;
        if options.time && options.time_repeats > 0 {
            uploaded.push((base, data));
        }
    }

    // Kernel arguments with their pointers moved to the new allocations
    let mut args = from_hex(&launch.args)?;
    for pointer in &launch.arg_pointers {
        let offset = pointer.offset as usize;
        if offset + ptr_size > args.len() {
            return Err(format!("argument pointer at {offset} is out of bounds"));
        }
        let base = map
            .base_of(pointer.region)
            .ok_or_else(|| format!("argument points at unknown region {}", pointer.region))?;
        write_word(&mut args, offset, ptr_size, base + pointer.region_offset);
    }

    for texture in &launch.textures {
        // Unbound (address 0, size 0), recorded as bound by older recorders
        if texture.addr == 0 && texture.bytes == 0 {
            continue;
        }
        let base = texture
            .region
            .and_then(|id| map.base_of(id))
            .ok_or_else(|| format!("texture {} is not bound to a recorded region", texture.name))?;
        let handle = driver.get_texture(module, &texture.name)?;
        if let (Some(format), Some(components)) = (texture.format, texture.components) {
            driver.texture_set_format(handle, format, components)?;
        }
        driver.texture_set_address(handle, base + texture.region_offset, texture.bytes)?;
        if let Some(flags) = texture.flags {
            driver.texture_set_flags(handle, flags)?;
        }
        if let Some(mode) = texture.filter_mode {
            driver.texture_set_filter_mode(handle, mode)?;
        }
        for (dim, mode) in &texture.address_modes {
            driver.texture_set_address_mode(handle, *dim, *mode)?;
        }
    }

    let function = driver.get_function(module, &launch.kernel)?;
    let layout = if options.kernel_params {
        let layouts = crate::ptx_params::entry_layouts(&String::from_utf8_lossy(&ptx));
        Some(
            layouts
                .get(&launch.kernel)
                .cloned()
                .ok_or_else(|| format!("no parameter list for {} in its PTX", launch.kernel))?,
        )
    } else {
        None
    };
    let run = |driver: &mut dyn Driver| -> Result<Option<f64>, String> {
        if options.time {
            driver.synchronize()?;
            driver.timer_start()?;
        }
        match &layout {
            Some(layout) => driver.launch_with_kernel_params(
                function,
                launch.grid,
                launch.block,
                launch.shared_mem_bytes,
                &args,
                layout,
            )?,
            None => driver.launch(
                function,
                launch.grid,
                launch.block,
                launch.shared_mem_bytes,
                &args,
            )?,
        }
        let time = if options.time {
            driver.timer_stop()?
        } else {
            None
        };
        driver.synchronize()?;
        Ok(time)
    };
    report.gpu_us = run(driver)?;

    report.no_recorded_output = !launch.regions.iter().any(|r| r.is_output());
    let is_relocated = |expected: u64, actual: u64| map.translate(expected) == Some(actual);
    let mut status = Status::Exact;
    for (region, base) in launch.regions.iter().zip(&map.new_base) {
        let expected = store
            .get_region(region.size, &region.post)
            .map_err(|e| format!("reading region {}: {e}", region.id))?;
        let mut actual = vec![0u8; expected.len()];
        for (index, chunk) in actual.chunks_mut(CHUNK_SIZE).enumerate() {
            driver.read(base + (index * CHUNK_SIZE) as u64, chunk)?;
        }
        if expected == actual {
            continue;
        }
        let mut diff = diff_region(
            &expected,
            &actual,
            info.pointer_size,
            options.tolerance,
            &is_relocated,
        );
        diff.region = region.id;
        diff.is_output = region.is_output();
        if diff.words_mismatched > 0 {
            status = Status::Mismatch;
        } else if diff.words_within_tolerance > 0 && status == Status::Exact {
            status = Status::WithinTolerance;
        }
        if diff.words_mismatched > 0 || diff.words_within_tolerance > 0 {
            report.regions.push(diff);
            if options.keep_actual {
                report.actual.push((region.id, actual));
            }
        }
    }
    // Timed repeats from the same input memory
    let mut times = report.gpu_us.into_iter().collect::<Vec<_>>();
    for _ in 0..if options.time {
        options.time_repeats
    } else {
        0
    } {
        for (base, data) in &uploaded {
            driver.write(*base, data)?;
        }
        times.extend(run(driver)?);
    }
    times.sort_by(f64::total_cmp);
    report.gpu_us_median = times.get(times.len() / 2).copied();
    Ok(status)
}
