//! Records launches on a fake GPU and replays them on a second fake GPU that
//! places its allocations at different addresses.

use kernel_replay::diff::Tolerance;
use kernel_replay::format::{RegionKind, Store};
use kernel_replay::record::{Device, LaunchParams, Recorder, RegionSelection, Settings};
use kernel_replay::replay::{replay_launch, Driver, Options, Status};
use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;

const PTX: &[u8] = b"// fake module";

/// Kernels of the fake GPU:
/// * `scale(in, out, n)`: `out[i] = in[i] * factor + g_bias` on `f32`
/// * `indirect(desc)`: `desc` points at `{ data, n }`, increments `data[i]`
struct FakeGpu {
    ptr_size: usize,
    next_addr: u64,
    next_handle: u64,
    memory: BTreeMap<u64, Vec<u8>>,
    functions: HashMap<u64, String>,
    globals: HashMap<u64, u64>,
    texture_bindings: Vec<(String, u64, u64)>,
    texture_names: HashMap<u64, String>,
    factor: f32,
    /// Hand out the lowest free range that fits, like ZLUDA's 32-bit
    /// allocator, instead of always moving on
    first_fit: bool,
}

impl FakeGpu {
    fn new(ptr_size: usize, first_addr: u64) -> Self {
        FakeGpu {
            ptr_size,
            next_addr: first_addr,
            next_handle: 100,
            memory: BTreeMap::new(),
            functions: HashMap::new(),
            globals: HashMap::new(),
            texture_bindings: Vec::new(),
            texture_names: HashMap::new(),
            factor: 2.0,
            first_fit: false,
        }
    }

    fn handle(&mut self) -> u64 {
        self.next_handle += 1;
        self.next_handle
    }

    fn slice(&mut self, addr: u64, len: usize) -> Result<&mut [u8], String> {
        let (base, data) = self
            .memory
            .range_mut(..=addr)
            .next_back()
            .ok_or_else(|| format!("invalid address {addr:#x}"))?;
        let offset = (addr - base) as usize;
        if offset + len > data.len() {
            return Err(format!("invalid address {addr:#x}"));
        }
        Ok(&mut data[offset..offset + len])
    }

    fn ptr(&self, bytes: &[u8]) -> u64 {
        let mut word = [0u8; 8];
        word[..self.ptr_size].copy_from_slice(&bytes[..self.ptr_size]);
        u64::from_le_bytes(word)
    }

    fn u32_at(&mut self, addr: u64) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.slice(addr, 4)?.try_into().unwrap()))
    }

    fn run(&mut self, kernel: &str, module: u64, args: &[u8]) -> Result<(), String> {
        let ps = self.ptr_size;
        match kernel {
            "scale" => {
                let input = self.ptr(&args[0..]);
                let output = self.ptr(&args[ps..]);
                let n = u32::from_le_bytes(args[2 * ps..2 * ps + 4].try_into().unwrap());
                let bias = f32::from_bits(self.u32_at(self.globals[&module])?);
                for i in 0..n as u64 {
                    let value = f32::from_bits(self.u32_at(input + i * 4)?);
                    let result = value * self.factor + bias;
                    self.slice(output + i * 4, 4)?
                        .copy_from_slice(&result.to_le_bytes());
                }
                Ok(())
            }
            "indirect" => {
                let desc = self.ptr(&args[0..]);
                let header = self.slice(desc, ps + 4)?.to_vec();
                let data = self.ptr(&header);
                let n = u32::from_le_bytes(header[ps..ps + 4].try_into().unwrap());
                for i in 0..n as u64 {
                    let value = self.u32_at(data + i * 4)? + 1;
                    self.slice(data + i * 4, 4)?
                        .copy_from_slice(&value.to_le_bytes());
                }
                Ok(())
            }
            _ => Err(format!("unknown kernel {kernel}")),
        }
    }
}

impl Device for FakeGpu {
    fn read(&mut self, addr: u64, out: &mut [u8]) -> Result<(), String> {
        out.copy_from_slice(self.slice(addr, out.len())?);
        Ok(())
    }

    fn synchronize(&mut self) -> Result<(), String> {
        Ok(())
    }
}

impl Driver for FakeGpu {
    fn alloc(&mut self, size: u64) -> Result<u64, String> {
        if self.first_fit {
            let mut addr = self.next_addr;
            for (base, data) in &self.memory {
                if *base >= addr + size {
                    break;
                }
                addr = addr.max(base + (data.len() as u64).next_multiple_of(0x1000));
            }
            self.memory.insert(addr, vec![0xcd; size as usize]);
            return Ok(addr);
        }
        let addr = self.next_addr;
        self.next_addr += size.next_multiple_of(0x1000) + 0x1000;
        self.memory.insert(addr, vec![0xcd; size as usize]);
        Ok(addr)
    }

    fn free(&mut self, addr: u64) -> Result<(), String> {
        self.memory
            .remove(&addr)
            .map(|_| ())
            .ok_or("bad free".into())
    }

    fn write(&mut self, addr: u64, data: &[u8]) -> Result<(), String> {
        self.slice(addr, data.len())?.copy_from_slice(data);
        Ok(())
    }

    fn read(&mut self, addr: u64, out: &mut [u8]) -> Result<(), String> {
        Device::read(self, addr, out)
    }

    fn load_module(&mut self, ptx: &[u8]) -> Result<u64, String> {
        assert_eq!(ptx, PTX);
        let module = self.handle();
        let bias = Driver::alloc(self, 4)?;
        Driver::write(self, bias, &0f32.to_le_bytes())?;
        self.globals.insert(module, bias);
        Ok(module)
    }

    fn unload_module(&mut self, module: u64) -> Result<(), String> {
        let bias = self.globals.remove(&module).ok_or("bad module")?;
        Driver::free(self, bias)
    }

    fn get_function(&mut self, module: u64, name: &str) -> Result<u64, String> {
        let function = self.handle();
        self.functions.insert(function, format!("{module}:{name}"));
        Ok(function)
    }

    fn get_global(&mut self, module: u64, name: &str) -> Result<(u64, u64), String> {
        assert_eq!(name, "g_bias");
        Ok((self.globals[&module], 4))
    }

    fn get_texture(&mut self, _module: u64, name: &str) -> Result<u64, String> {
        let texture = self.handle();
        self.texture_names.insert(texture, name.to_string());
        Ok(texture)
    }

    fn texture_set_format(&mut self, _: u64, _: u32, _: i32) -> Result<(), String> {
        Ok(())
    }

    fn texture_set_address(&mut self, texture: u64, addr: u64, bytes: u64) -> Result<(), String> {
        let name = self.texture_names[&texture].clone();
        self.texture_bindings.push((name, addr, bytes));
        Ok(())
    }

    fn texture_set_flags(&mut self, _: u64, _: u32) -> Result<(), String> {
        Ok(())
    }

    fn texture_set_filter_mode(&mut self, _: u64, _: u32) -> Result<(), String> {
        Ok(())
    }

    fn texture_set_address_mode(&mut self, _: u64, _: i32, _: u32) -> Result<(), String> {
        Ok(())
    }

    fn launch(
        &mut self,
        function: u64,
        _grid: [u32; 3],
        _block: [u32; 3],
        _shared_mem_bytes: u32,
        args: &[u8],
    ) -> Result<(), String> {
        let name = self.functions[&function].clone();
        let (module, kernel) = name.split_once(':').unwrap();
        self.run(kernel, module.parse().unwrap(), args)
    }

    fn synchronize(&mut self) -> Result<(), String> {
        Ok(())
    }
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("kernel_replay_{}_{}", name, std::process::id()));
    std::fs::remove_dir_all(&dir).ok();
    dir
}

fn settings(dir: &PathBuf) -> Settings {
    Settings {
        dir: dir.clone(),
        per_kernel: 2,
        skip: 0,
        every: 1,
        kernels: Vec::new(),
        regions: RegionSelection::All,
        max_bytes: u64::MAX,
        trigger: None,
    }
}

fn pointer(value: u64, ptr_size: usize) -> Vec<u8> {
    value.to_le_bytes()[..ptr_size].to_vec()
}

/// Runs `scale` on a fake GPU under the recorder, returns the capture dir
fn record_scale(name: &str, ptr_size: usize) -> PathBuf {
    let dir = temp_dir(name);
    let mut gpu = FakeGpu::new(ptr_size, 0x1000_0000);
    let mut recorder = Recorder::new(settings(&dir), ptr_size as u8, "test".into()).unwrap();

    let n = 100_000u32; // more than one chunk
    let input = gpu.alloc(n as u64 * 4).unwrap();
    recorder.on_alloc(input, n as u64 * 4);
    let output = gpu.alloc(n as u64 * 4).unwrap();
    recorder.on_alloc(output, n as u64 * 4);
    let unrelated = gpu.alloc(64).unwrap();
    recorder.on_alloc(unrelated, 64);
    let freed = gpu.alloc(64).unwrap();
    recorder.on_alloc(freed, 64);
    gpu.free(freed).unwrap();
    recorder.on_free(freed);

    let values: Vec<u8> = (0..n)
        .flat_map(|i| (i as f32 * 0.5).to_le_bytes())
        .collect();
    gpu.write(input, &values).unwrap();

    let module = gpu.load_module(PTX).unwrap();
    recorder.on_module_ptx(module, b"// fake module\0");
    let (bias, bias_size) = gpu.get_global(module, "g_bias").unwrap();
    recorder.on_global(module, "g_bias", bias, bias_size);
    gpu.write(bias, &1.5f32.to_le_bytes()).unwrap();
    let function = gpu.get_function(module, "scale").unwrap();
    recorder.on_function(function, module, "scale");
    let texture = gpu.get_texture(module, "tex").unwrap();
    recorder.on_texture(texture, module, "tex");
    recorder.on_texture_format(texture, 0x20, 1);
    recorder.on_texture_address(texture, input + 16, 400);

    let mut args = pointer(input, ptr_size);
    args.extend(pointer(output, ptr_size));
    args.extend(n.to_le_bytes());
    let pending = recorder
        .pre_launch(
            &mut gpu,
            LaunchParams {
                function,
                grid: [4, 1, 1],
                block: [64, 1, 1],
                shared_mem_bytes: 0,
                args: Some(&args),
            },
        )
        .expect("launch should be captured");
    gpu.launch(function, [4, 1, 1], [64, 1, 1], 0, &args)
        .unwrap();
    recorder.post_launch(&mut gpu, pending, 0);
    dir
}

#[test]
fn recorded_launch_has_expected_shape() {
    let dir = record_scale("shape", 4);
    let (store, info) = Store::open(&dir).unwrap();
    assert_eq!(info.pointer_size, 4);
    let launches = store.launches().unwrap();
    assert_eq!(launches.len(), 1);
    let launch = &launches[0];
    assert_eq!(launch.kernel, "scale");
    // input, output, unrelated and the global, not the freed allocation
    assert_eq!(launch.regions.len(), 4);
    assert_eq!(
        launch
            .regions
            .iter()
            .filter(|r| matches!(&r.kind, RegionKind::Global { name } if name == "g_bias"))
            .count(),
        1
    );
    assert_eq!(launch.regions.iter().filter(|r| r.is_output()).count(), 1);
    assert_eq!(launch.arg_pointers.len(), 2);
    assert_eq!(launch.arg_pointers[1].offset, 4);
    assert_eq!(launch.textures.len(), 1);
    assert_eq!(launch.textures[0].region_offset, 16);
    assert_eq!(store.get_module(&launch.module).unwrap(), PTX);
}

fn replay_scale(ptr_size: usize, name: &str, factor: f32, tolerance: Tolerance) -> Status {
    let dir = record_scale(name, ptr_size);
    let (store, info) = Store::open(&dir).unwrap();
    let launches = store.launches().unwrap();
    // Different addresses than the recording
    let mut gpu = FakeGpu::new(ptr_size, 0x7000_0000);
    gpu.factor = factor;
    let report = replay_launch(
        &store,
        &info,
        &launches[0],
        &mut gpu,
        Options {
            tolerance,
            ..Options::default()
        },
    );
    assert_eq!(report.error, None);
    assert!(!report.no_recorded_output);
    // The texture was bound to the relocated input buffer
    let input_base = 0x7000_0000 + 0x2000; // module global is allocated first
    assert_eq!(
        gpu.texture_bindings,
        [("tex".to_string(), input_base + 16, 400)]
    );
    // Everything was cleaned up
    assert!(gpu.memory.is_empty());
    if report.status == Status::Mismatch {
        let diff = &report.regions[0];
        assert!(diff.is_output);
        assert!(diff.words_mismatched > 0);
        assert!(!diff.samples.is_empty());
    }
    report.status
}

#[test]
fn replay_on_identical_gpu_is_exact() {
    assert_eq!(
        replay_scale(4, "exact32", 2.0, Tolerance::default()),
        Status::Exact
    );
    assert_eq!(
        replay_scale(8, "exact64", 2.0, Tolerance::default()),
        Status::Exact
    );
}

#[test]
fn replay_on_slightly_different_gpu_is_within_tolerance() {
    let factor = 2.000_01;
    assert_eq!(
        replay_scale(4, "tolerance", factor, Tolerance::default()),
        Status::WithinTolerance
    );
    assert_eq!(
        replay_scale(4, "tolerance_exact", factor, Tolerance::EXACT),
        Status::Mismatch
    );
}

#[test]
fn replay_on_wrong_gpu_is_a_mismatch() {
    assert_eq!(
        replay_scale(4, "wrong32", 2.5, Tolerance::default()),
        Status::Mismatch
    );
    assert_eq!(
        replay_scale(8, "wrong64", 2.5, Tolerance::default()),
        Status::Mismatch
    );
}

fn replay_indirect(
    ptr_size: usize,
    relocate_embedded: bool,
    relocate_align: u64,
) -> (Status, u64) {
    let report = replay_indirect_with(ptr_size, relocate_embedded, relocate_align, false);
    (report.status, report.embedded_pointer_candidates)
}

fn replay_indirect_with(
    ptr_size: usize,
    relocate_embedded: bool,
    relocate_align: u64,
    same_addresses: bool,
) -> kernel_replay::replay::LaunchReport {
    let dir = temp_dir(&format!(
        "indirect{ptr_size}{relocate_embedded}{relocate_align}{same_addresses}"
    ));
    let mut gpu = FakeGpu::new(ptr_size, 0x1000_0000);
    let mut recorder = Recorder::new(settings(&dir), ptr_size as u8, "test".into()).unwrap();
    let data = gpu.alloc(40).unwrap();
    recorder.on_alloc(data, 40);
    gpu.write(data, &[0u8; 40]).unwrap();
    let desc = gpu.alloc(16).unwrap();
    recorder.on_alloc(desc, 16);
    let mut header = pointer(data, ptr_size);
    header.extend(10u32.to_le_bytes());
    header.resize(16, 0);
    gpu.write(desc, &header).unwrap();
    let module = gpu.load_module(PTX).unwrap();
    recorder.on_module_ptx(module, PTX);
    let function = gpu.get_function(module, "indirect").unwrap();
    recorder.on_function(function, module, "indirect");
    let args = pointer(desc, ptr_size);
    let params = || LaunchParams {
        function,
        grid: [1, 1, 1],
        block: [1, 1, 1],
        shared_mem_bytes: 0,
        args: Some(&args),
    };
    let pending = recorder.pre_launch(&mut gpu, params()).unwrap();
    gpu.launch(function, [1, 1, 1], [1, 1, 1], 0, &args)
        .unwrap();
    recorder.post_launch(&mut gpu, pending, 0);

    let (store, info) = Store::open(&dir).unwrap();
    let launches = store.launches().unwrap();
    let mut replay_gpu = if same_addresses {
        // Free memory starts below the recorded addresses
        let mut gpu = FakeGpu::new(ptr_size, 0x0800_0000);
        gpu.first_fit = true;
        gpu
    } else {
        FakeGpu::new(ptr_size, 0x7000_0000)
    };
    replay_launch(
        &store,
        &info,
        &launches[0],
        &mut replay_gpu,
        Options {
            tolerance: Tolerance::default(),
            relocate_embedded,
            relocate_align,
            same_addresses,
            ..Options::default()
        },
    )
}

#[test]
fn same_addresses_need_no_relocation() {
    for ptr_size in [4, 8] {
        let report = replay_indirect_with(ptr_size, false, 0, true);
        assert!(report.same_addresses);
        assert_eq!(report.status, Status::Exact);
    }
}

#[test]
fn pointers_stored_in_device_memory_need_relocation() {
    for ptr_size in [4, 8] {
        // Without relocation the kernel follows a stale pointer
        let (status, candidates) = replay_indirect(ptr_size, false, 0);
        assert_eq!(status, Status::Error);
        assert_eq!(candidates, 1);
        // With relocation the pointer is fixed up, and the pointer that stays
        // in the descriptor is not reported as a difference
        let (status, _) = replay_indirect(ptr_size, true, 0);
        assert_eq!(status, Status::Exact);
        // An aligned pointer is still fixed up when only multiples are rewritten
        let (status, _) = replay_indirect(ptr_size, true, 4);
        assert_eq!(status, Status::Exact);
        // No address here is a multiple of this, so nothing is rewritten
        let (status, _) = replay_indirect(ptr_size, true, 1 << 40);
        assert_eq!(status, Status::Error);
    }
}

#[test]
fn capture_waits_for_the_trigger_file() {
    let dir = temp_dir("trigger");
    let trigger = temp_dir("trigger_file");
    let _ = std::fs::remove_file(&trigger);
    let mut gpu = FakeGpu::new(4, 0x1000_0000);
    let mut settings = settings(&dir);
    settings.per_kernel = 1;
    settings.trigger = Some(trigger.clone());
    let mut recorder = Recorder::new(settings, 4, "test".into()).unwrap();
    let data = gpu.alloc(40).unwrap();
    recorder.on_alloc(data, 40);
    let module = gpu.load_module(PTX).unwrap();
    recorder.on_module_ptx(module, PTX);
    let function = gpu.get_function(module, "scale").unwrap();
    recorder.on_function(function, module, "scale");
    let mut args = pointer(data, 4);
    args.extend(pointer(data, 4));
    args.extend(10u32.to_le_bytes());
    let launch = |recorder: &mut Recorder, gpu: &mut FakeGpu| {
        let params = LaunchParams {
            function,
            grid: [1, 1, 1],
            block: [1, 1, 1],
            shared_mem_bytes: 0,
            args: Some(&args),
        };
        match recorder.pre_launch(gpu, params) {
            Some(pending) => {
                recorder.post_launch(gpu, pending, 0);
                true
            }
            None => false,
        }
    };
    // Without the file nothing is recorded, and nothing is counted
    assert!(!launch(&mut recorder, &mut gpu));
    std::fs::write(&trigger, b"").unwrap();
    // The file's state is cached for up to 100 ms
    std::thread::sleep(std::time::Duration::from_millis(150));
    assert!(launch(&mut recorder, &mut gpu));
    // per_kernel still applies
    assert!(!launch(&mut recorder, &mut gpu));
    std::fs::remove_file(&trigger).unwrap();
}

#[test]
fn capture_limits_are_respected() {
    let dir = temp_dir("limits");
    let mut gpu = FakeGpu::new(4, 0x1000_0000);
    let mut settings = settings(&dir);
    settings.skip = 1;
    settings.every = 2;
    settings.per_kernel = 2;
    settings.regions = RegionSelection::Args;
    let mut recorder = Recorder::new(settings, 4, "test".into()).unwrap();
    let data = gpu.alloc(40).unwrap();
    recorder.on_alloc(data, 40);
    let unrelated = gpu.alloc(40).unwrap();
    recorder.on_alloc(unrelated, 40);
    let module = gpu.load_module(PTX).unwrap();
    recorder.on_module_ptx(module, PTX);
    let function = gpu.get_function(module, "scale").unwrap();
    recorder.on_function(function, module, "scale");
    let mut args = pointer(data, 4);
    args.extend(pointer(data, 4));
    args.extend(10u32.to_le_bytes());
    let mut captured = Vec::new();
    for index in 0..10 {
        let pending = recorder.pre_launch(
            &mut gpu,
            LaunchParams {
                function,
                grid: [1, 1, 1],
                block: [1, 1, 1],
                shared_mem_bytes: 0,
                args: Some(&args),
            },
        );
        if let Some(pending) = pending {
            captured.push(index);
            recorder.post_launch(&mut gpu, pending, 0);
        }
    }
    // Skip one, then every second launch, two in total
    assert_eq!(captured, [1, 3]);
    let (store, _) = Store::open(&dir).unwrap();
    let launches = store.launches().unwrap();
    assert_eq!(launches.len(), 2);
    // Only the allocation the arguments point at
    assert_eq!(launches[0].regions.len(), 1);
    assert_eq!(launches[0].regions[0].addr, data);
}

#[test]
fn capture_stops_at_size_limit() {
    let dir = temp_dir("size_limit");
    let mut gpu = FakeGpu::new(4, 0x1000_0000);
    let mut settings = settings(&dir);
    settings.per_kernel = 10;
    // Room for the module but not for more than one launch
    settings.max_bytes = PTX.len() as u64 + 1;
    let mut recorder = Recorder::new(settings, 4, "test".into()).unwrap();
    let data = gpu.alloc(4000).unwrap();
    recorder.on_alloc(data, 4000);
    let values: Vec<u8> = (0..1000u32)
        .flat_map(|i| (i as f32).to_le_bytes())
        .collect();
    gpu.write(data, &values).unwrap();
    let module = gpu.load_module(PTX).unwrap();
    recorder.on_module_ptx(module, PTX);
    let function = gpu.get_function(module, "scale").unwrap();
    recorder.on_function(function, module, "scale");
    let mut args = pointer(data, 4);
    args.extend(pointer(data, 4));
    args.extend(1000u32.to_le_bytes());
    let mut captured = 0;
    for _ in 0..5 {
        let pending = recorder.pre_launch(
            &mut gpu,
            LaunchParams {
                function,
                grid: [1, 1, 1],
                block: [1, 1, 1],
                shared_mem_bytes: 0,
                args: Some(&args),
            },
        );
        if let Some(pending) = pending {
            captured += 1;
            recorder.post_launch(&mut gpu, pending, 0);
        }
    }
    // The first launch is still under the limit and finishes, later ones are not captured
    assert_eq!(captured, 1);
    let (store, _) = Store::open(&dir).unwrap();
    assert_eq!(store.launches().unwrap().len(), 1);
}

/// Sets up `scale` on the fake GPU with `data` as both input and output,
/// returns the recorder, the GPU and the launch arguments
fn scale_on(name: &str, data_size: u64) -> (Recorder, FakeGpu, u64, u64, Vec<u8>, u64) {
    let dir = temp_dir(name);
    let mut gpu = FakeGpu::new(4, 0x1000_0000);
    let mut recorder = Recorder::new(settings(&dir), 4, "test".into()).unwrap();
    let data = gpu.alloc(data_size).unwrap();
    recorder.on_alloc(data, data_size);
    gpu.write(data, &vec![1u8; data_size as usize]).unwrap();
    let module = gpu.load_module(PTX).unwrap();
    recorder.on_module_ptx(module, PTX);
    let function = gpu.get_function(module, "scale").unwrap();
    recorder.on_function(function, module, "scale");
    let mut args = pointer(data, 4);
    args.extend(pointer(data, 4));
    args.extend(((data_size / 4) as u32).to_le_bytes());
    (recorder, gpu, function, data, args, module)
}

fn try_capture(recorder: &mut Recorder, gpu: &mut FakeGpu, function: u64, args: &[u8]) -> bool {
    let pending = recorder.pre_launch(
        gpu,
        LaunchParams {
            function,
            grid: [1, 1, 1],
            block: [1, 1, 1],
            shared_mem_bytes: 0,
            args: Some(args),
        },
    );
    match pending {
        Some(pending) => {
            recorder.post_launch(gpu, pending, 0);
            true
        }
        None => false,
    }
}

#[test]
fn mapped_host_memory_is_captured() {
    let (mut recorder, mut gpu, function, data, args, _) = scale_on("host_mapped", 64);
    // The fake GPU has no host memory, an ordinary allocation stands in for
    // the device side of the mapping
    let mapped = gpu.alloc(4096).unwrap();
    gpu.write(mapped, &[7u8; 4096]).unwrap();
    recorder.on_host_alloc(0x7000_0000, 4096);
    // Asking for the device address of a pointer inside the allocation maps all of it
    recorder.on_host_device_pointer(0x7000_0010, mapped + 0x10);
    assert!(try_capture(&mut recorder, &mut gpu, function, &args));
    let dir = recorder.dir().to_path_buf();
    let (store, _) = Store::open(&dir).unwrap();
    let launch = &store.launches().unwrap()[0];
    let bases: Vec<_> = launch.regions.iter().map(|r| (r.addr, r.size)).collect();
    assert!(bases.contains(&(mapped, 4096)), "{bases:x?}");
    assert!(bases.contains(&(data, 64)));
    recorder.on_host_free(0x7000_0000);
    assert!(try_capture(&mut recorder, &mut gpu, function, &args));
    let launches = store.launches().unwrap();
    assert!(launches[1].regions.iter().all(|r| r.addr != mapped));
}

#[test]
fn unreadable_allocation_is_left_out() {
    let (mut recorder, mut gpu, function, data, args, _) = scale_on("unreadable", 64);
    // Freed behind the recorder's back, e.g. by destroying its context
    recorder.on_alloc(0x6000_0000, 1 << 20);
    assert!(try_capture(&mut recorder, &mut gpu, function, &args));
    let dir = recorder.dir().to_path_buf();
    let (store, _) = Store::open(&dir).unwrap();
    let launch = &store.launches().unwrap()[0];
    assert_eq!(launch.regions.len(), 1);
    assert_eq!(launch.regions[0].addr, data);
    assert!(launch.regions.iter().all(|r| r.error.is_none()));
    let errors = std::fs::read_to_string(dir.join("errors.log")).unwrap();
    assert!(errors.contains("0x60000000"), "{errors}");
}

#[test]
fn texture_bound_to_null_is_unbound() {
    let (mut recorder, mut gpu, function, data, args, module) = scale_on("tex_null", 64);
    recorder.on_texture(500, module, "tex");
    recorder.on_texture_address(500, data, 64);
    recorder.on_texture_address(500, 0, 0);
    assert!(try_capture(&mut recorder, &mut gpu, function, &args));
    let dir = recorder.dir().to_path_buf();
    let (store, _) = Store::open(&dir).unwrap();
    assert!(store.launches().unwrap()[0].textures.is_empty());
}

#[test]
fn context_destroy_forgets_everything() {
    let (mut recorder, mut gpu, function, _, args, _) = scale_on("ctx_destroy", 64);
    recorder.on_context_destroy(0x100);
    // The function belonged to the destroyed context
    assert!(!try_capture(&mut recorder, &mut gpu, function, &args));
}

// Arkham Origins creates a second context, loads and unloads a test module
// in it and destroys it, while PhysX keeps running in the first one
#[test]
fn context_destroy_keeps_other_contexts() {
    let dir = temp_dir("ctx_two");
    let mut gpu = FakeGpu::new(4, 0x1000_0000);
    let mut recorder = Recorder::new(settings(&dir), 4, "test".into()).unwrap();
    let current = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0x100));
    let query = current.clone();
    recorder.set_context_query(Box::new(move || {
        query.load(std::sync::atomic::Ordering::SeqCst)
    }));
    let data = gpu.alloc(64).unwrap();
    recorder.on_alloc(data, 64);
    gpu.write(data, &[1u8; 64]).unwrap();
    let module = gpu.load_module(PTX).unwrap();
    recorder.on_module_ptx(module, PTX);
    let function = gpu.get_function(module, "scale").unwrap();
    recorder.on_function(function, module, "scale");
    let mut args = pointer(data, 4);
    args.extend(pointer(data, 4));
    args.extend(16u32.to_le_bytes());

    current.store(0x200, std::sync::atomic::Ordering::SeqCst);
    let other_data = gpu.alloc(64).unwrap();
    recorder.on_alloc(other_data, 64);
    let other_module = gpu.load_module(PTX).unwrap();
    recorder.on_module_ptx(other_module, PTX);
    let other_function = gpu.get_function(other_module, "scale").unwrap();
    recorder.on_function(other_function, other_module, "scale");
    recorder.on_context_destroy(0x200);
    current.store(0x100, std::sync::atomic::Ordering::SeqCst);

    assert!(try_capture(&mut recorder, &mut gpu, function, &args));
    assert!(!try_capture(&mut recorder, &mut gpu, other_function, &args));
    let (store, _) = Store::open(&dir).unwrap();
    let launch = &store.launches().unwrap()[0];
    let bases: Vec<_> = launch.regions.iter().map(|r| r.addr).collect();
    assert!(bases.contains(&data), "{bases:x?}");
    assert!(!bases.contains(&other_data), "{bases:x?}");

    recorder.on_context_destroy(0x100);
    assert!(!try_capture(&mut recorder, &mut gpu, function, &args));
}

#[test]
fn parameter_layout_comes_from_module_ptx() {
    let dir = temp_dir("param_layout");
    let mut recorder = Recorder::new(settings(&dir), 4, "test".into()).unwrap();
    let ptx = b".version 4.1\n.target sm_50\n.address_size 32\n\
.visible .entry copy(\n.param .u32 copy_param_0,\n.param .u16 copy_param_1,\n.param .u32 copy_param_2\n)\n{\nret;\n}\n\0";
    recorder.on_module_ptx(7, ptx);
    recorder.on_function(70, 7, "copy");
    recorder.on_function(71, 7, "not_in_ptx");
    let layout: Vec<_> = recorder
        .param_layout(70)
        .unwrap()
        .iter()
        .map(|slot| (slot.offset, slot.size))
        .collect();
    assert_eq!(layout, [(0, 4), (4, 2), (8, 4)]);
    assert!(recorder.param_layout(71).is_none());
    recorder.on_module_unload(7);
    assert!(recorder.param_layout(70).is_none());
}

#[test]
fn settings_are_read_from_the_environment() {
    let env = |pairs: &'static [(&'static str, &'static str)]| {
        move |name: &str| {
            pairs
                .iter()
                .find(|(k, _)| *k == name)
                .map(|(_, v)| v.to_string())
        }
    };
    let parent = PathBuf::from("/logs");
    assert!(Settings::from_lookup(Some(&parent), env(&[])).is_none());
    assert!(Settings::from_lookup(None, env(&[("ZLUDA_CAPTURE", "1")])).is_none());
    let settings = Settings::from_lookup(Some(&parent), env(&[("ZLUDA_CAPTURE", "1")])).unwrap();
    assert_eq!(settings.dir, parent.join("capture"));
    assert_eq!(
        (settings.per_kernel, settings.skip, settings.every),
        (2, 0, 1)
    );
    assert_eq!(settings.max_bytes, 4096 * 1024 * 1024);
    let settings = Settings::from_lookup(
        None,
        env(&[
            ("ZLUDA_CAPTURE_DIR", "/captures/a"),
            ("ZLUDA_CAPTURE_PER_KERNEL", "5"),
            ("ZLUDA_CAPTURE_KERNELS", "integrate, collide"),
            ("ZLUDA_CAPTURE_REGIONS", "args"),
            ("ZLUDA_CAPTURE_MAX_MB", "0"),
        ]),
    )
    .unwrap();
    assert_eq!(settings.max_bytes, u64::MAX);
    assert_eq!(settings.dir, PathBuf::from("/captures/a"));
    assert_eq!(settings.per_kernel, 5);
    assert_eq!(settings.kernels, ["integrate", "collide"]);
    assert_eq!(settings.regions, RegionSelection::Args);
}
