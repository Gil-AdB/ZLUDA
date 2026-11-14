//! A fake CUDA driver for testing kernel capture and replay without a GPU.
//!
//! Device memory is host memory and a device pointer is a host pointer. Kernels
//! are not compiled from PTX: the only kernel is `selftest(input, output, n)`
//! from zluda_replay, computed on the CPU as `output[i] = input[i] * F + 1`.
//!
//! Environment variables change the behavior, so tests can provoke failures:
//! * `MOCK_CUDA_FACTOR`: the factor `F`, default 2
//! * `MOCK_CUDA_NO_SYNC_READ=1`: `cuMemcpyDtoH_v2` fails with NOT_SUPPORTED,
//!   like ZLUDA's 32-bit nvcuda.dll

#![allow(non_snake_case)]

use std::alloc::Layout;
use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr};
use std::sync::Mutex;

type CuResult = u32;
const SUCCESS: CuResult = 0;
const INVALID_VALUE: CuResult = 1;
const NOT_FOUND: CuResult = 500;
const NOT_SUPPORTED: CuResult = 801;

#[derive(Default)]
struct State {
    allocations: HashMap<usize, Layout>,
    functions: HashMap<usize, String>,
    next_handle: usize,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn with_state<T>(f: impl FnOnce(&mut State) -> T) -> T {
    let mut guard = STATE.lock().unwrap();
    f(guard.get_or_insert_with(|| State {
        next_handle: 0x1000,
        ..Default::default()
    }))
}

fn new_handle() -> usize {
    with_state(|state| {
        state.next_handle += 0x10;
        state.next_handle
    })
}

fn env_flag(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| v == "1")
}

#[no_mangle]
pub unsafe extern "system" fn cuInit(_flags: u32) -> CuResult {
    SUCCESS
}

#[no_mangle]
pub unsafe extern "system" fn cuDeviceGet(device: *mut i32, _ordinal: i32) -> CuResult {
    *device = 0;
    SUCCESS
}

#[no_mangle]
pub unsafe extern "system" fn cuDeviceGetName(
    name: *mut c_char,
    len: i32,
    _device: i32,
) -> CuResult {
    let text = b"Mock CUDA device\0";
    if (len as usize) < text.len() {
        return INVALID_VALUE;
    }
    std::ptr::copy_nonoverlapping(text.as_ptr(), name.cast::<u8>(), text.len());
    SUCCESS
}

#[no_mangle]
pub unsafe extern "system" fn cuCtxCreate_v2(
    context: *mut *mut c_void,
    _flags: u32,
    _device: i32,
) -> CuResult {
    *context = new_handle() as *mut c_void;
    SUCCESS
}

#[no_mangle]
pub unsafe extern "system" fn cuCtxDestroy_v2(_context: *mut c_void) -> CuResult {
    SUCCESS
}

#[no_mangle]
pub unsafe extern "system" fn cuCtxSynchronize() -> CuResult {
    SUCCESS
}

#[no_mangle]
pub unsafe extern "system" fn cuMemAlloc_v2(dptr: *mut usize, bytes: usize) -> CuResult {
    if bytes == 0 {
        return INVALID_VALUE;
    }
    let layout = Layout::from_size_align(bytes, 64).unwrap();
    let memory = std::alloc::alloc(layout);
    // Real device memory is not zeroed either
    std::ptr::write_bytes(memory, 0xcd, bytes);
    with_state(|state| state.allocations.insert(memory as usize, layout));
    *dptr = memory as usize;
    SUCCESS
}

#[no_mangle]
pub unsafe extern "system" fn cuMemFree_v2(dptr: usize) -> CuResult {
    match with_state(|state| state.allocations.remove(&dptr)) {
        Some(layout) => {
            std::alloc::dealloc(dptr as *mut u8, layout);
            SUCCESS
        }
        None => INVALID_VALUE,
    }
}

#[no_mangle]
pub unsafe extern "system" fn cuMemcpyHtoD_v2(
    dst: usize,
    src: *const c_void,
    bytes: usize,
) -> CuResult {
    std::ptr::copy_nonoverlapping(src.cast::<u8>(), dst as *mut u8, bytes);
    SUCCESS
}

#[no_mangle]
pub unsafe extern "system" fn cuMemcpyDtoH_v2(
    dst: *mut c_void,
    src: usize,
    bytes: usize,
) -> CuResult {
    if env_flag("MOCK_CUDA_NO_SYNC_READ") {
        return NOT_SUPPORTED;
    }
    std::ptr::copy_nonoverlapping(src as *const u8, dst.cast::<u8>(), bytes);
    SUCCESS
}

#[no_mangle]
pub unsafe extern "system" fn cuMemcpyDtoHAsync_v2(
    dst: *mut c_void,
    src: usize,
    bytes: usize,
    _stream: *mut c_void,
) -> CuResult {
    std::ptr::copy_nonoverlapping(src as *const u8, dst.cast::<u8>(), bytes);
    SUCCESS
}

#[no_mangle]
pub unsafe extern "system" fn cuModuleLoadData(
    module: *mut *mut c_void,
    image: *const c_void,
) -> CuResult {
    if image.is_null() {
        return INVALID_VALUE;
    }
    *module = new_handle() as *mut c_void;
    SUCCESS
}

#[no_mangle]
pub unsafe extern "system" fn cuModuleUnload(_module: *mut c_void) -> CuResult {
    SUCCESS
}

#[no_mangle]
pub unsafe extern "system" fn cuModuleGetFunction(
    function: *mut *mut c_void,
    _module: *mut c_void,
    name: *const c_char,
) -> CuResult {
    let name = CStr::from_ptr(name).to_string_lossy().into_owned();
    if name != "selftest" {
        return NOT_FOUND;
    }
    let handle = new_handle();
    with_state(|state| state.functions.insert(handle, name));
    *function = handle as *mut c_void;
    SUCCESS
}

#[no_mangle]
pub unsafe extern "system" fn cuModuleGetGlobal_v2(
    _dptr: *mut usize,
    _bytes: *mut usize,
    _module: *mut c_void,
    _name: *const c_char,
) -> CuResult {
    NOT_FOUND
}

#[no_mangle]
pub unsafe extern "system" fn cuModuleGetTexRef(
    _texture: *mut *mut c_void,
    _module: *mut c_void,
    _name: *const c_char,
) -> CuResult {
    NOT_FOUND
}

#[no_mangle]
pub unsafe extern "system" fn cuLaunchKernel(
    function: *mut c_void,
    _grid_x: u32,
    _grid_y: u32,
    _grid_z: u32,
    _block_x: u32,
    _block_y: u32,
    _block_z: u32,
    _shared_mem_bytes: u32,
    _stream: *mut c_void,
    kernel_params: *mut *mut c_void,
    extra: *mut *mut c_void,
) -> CuResult {
    if with_state(|state| state.functions.get(&(function as usize)).cloned()).is_none() {
        return INVALID_VALUE;
    }
    // Only the packed parameter buffer style is supported, like in zluda32
    if !kernel_params.is_null() || extra.is_null() {
        return NOT_SUPPORTED;
    }
    let extra = std::slice::from_raw_parts(extra, 5);
    if extra[0] as usize != 1 || extra[2] as usize != 2 || extra[4] as usize != 0 {
        return INVALID_VALUE;
    }
    let size = *extra[3].cast::<usize>();
    let ptr_size = std::mem::size_of::<usize>();
    if size != 2 * ptr_size + 4 {
        return INVALID_VALUE;
    }
    let args = extra[1].cast::<u8>();
    let input = args.cast::<usize>().read_unaligned() as *const f32;
    let output = args.add(ptr_size).cast::<usize>().read_unaligned() as *mut f32;
    let count = args.add(2 * ptr_size).cast::<u32>().read_unaligned();
    let factor = std::env::var("MOCK_CUDA_FACTOR")
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(2.0);
    for i in 0..count as usize {
        output
            .add(i)
            .write_unaligned(input.add(i).read_unaligned() * factor + 1.0);
    }
    SUCCESS
}
