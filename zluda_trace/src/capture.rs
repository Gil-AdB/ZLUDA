//! Glue between the CUDA call hooks and `kernel_replay::record::Recorder`.
//!
//! With `ZLUDA_CAPTURE=1` (or `ZLUDA_CAPTURE_DIR=<dir>`) selected kernel
//! launches are written to disk together with the device memory they can see.
//! `zluda_replay` runs such a capture on another GPU and compares the results.

use crate::{log, trace, CudaDynamicFns, FnCallLog, Settings};
use cuda_types::cuda::*;
use kernel_replay::record::{Device, LaunchParams, Pending, Recorder};
use std::ffi::{c_char, c_void, CStr};
use std::{env, mem, ptr};

pub(crate) fn init(
    state: &mut trace::StateTracker,
    settings: &Settings,
    logger: &mut FnCallLog,
    libcuda: &mut CudaDynamicFns,
) {
    let Some(capture_settings) =
        kernel_replay::record::Settings::from_env(settings.dump_dir.as_deref())
    else {
        return;
    };
    let executable = env::current_exe()
        .ok()
        .and_then(|path| path.file_name().map(|n| n.to_string_lossy().into_owned()))
        .unwrap_or_default();
    match Recorder::new(capture_settings, mem::size_of::<usize>() as u8, executable) {
        Ok(mut recorder) => {
            // Games create and destroy extra contexts next to the one PhysX
            // runs in, so the recorder has to know which context owns what
            if let Some(get_current) = libcuda.get_cuCtxGetCurrent() {
                recorder.set_context_query(Box::new(move || {
                    let mut context = CUcontext(ptr::null_mut());
                    match get_current(&mut context) {
                        Ok(()) => context.0 as usize as u64,
                        Err(_) => 0,
                    }
                }));
            }
            logger.log(log::ErrorEntry::CreatedDumpDirectory(
                recorder.dir().to_path_buf(),
            ));
            state.recorder = Some(recorder);
        }
        Err(e) => logger.log(log::ErrorEntry::IoError(e)),
    }
}

fn error_code(result: CUresult) -> u32 {
    match result {
        Ok(()) => 0,
        Err(e) => e.0.get(),
    }
}

/// Reads device memory through the traced CUDA library
struct TracedDevice<'a> {
    libcuda: &'a mut CudaDynamicFns,
    use_async_read: bool,
}

impl<'a> Device for TracedDevice<'a> {
    fn read(&mut self, addr: u64, out: &mut [u8]) -> Result<(), String> {
        let dptr = CUdeviceptr_v2(addr as usize as *mut c_void);
        let dst = out.as_mut_ptr().cast::<c_void>();
        if !self.use_async_read {
            match self.libcuda.cuMemcpyDtoH_v2(dst, dptr, out.len()) {
                Some(Ok(())) => return Ok(()),
                // ZLUDA's 32 bit nvcuda only has the asynchronous copy
                None | Some(Err(CUerror::NOT_SUPPORTED)) => self.use_async_read = true,
                Some(Err(e)) => return Err(format!("cuMemcpyDtoH_v2 failed with {}", e.0)),
            }
        }
        match self
            .libcuda
            .cuMemcpyDtoHAsync_v2(dst, dptr, out.len(), CUstream(ptr::null_mut()))
        {
            Some(Ok(())) => self.synchronize(),
            Some(Err(e)) => Err(format!("cuMemcpyDtoHAsync_v2 failed with {}", e.0)),
            None => Err("the CUDA library has no function to read device memory".to_string()),
        }
    }

    fn synchronize(&mut self) -> Result<(), String> {
        match self.libcuda.cuCtxSynchronize() {
            Some(Ok(())) => Ok(()),
            Some(Err(e)) => Err(format!("cuCtxSynchronize failed with {}", e.0)),
            None => Err("the CUDA library has no cuCtxSynchronize".to_string()),
        }
    }
}

/// Extracts the packed parameter buffer from the `extra` argument of
/// `cuLaunchKernel`. This is how PhysX passes kernel parameters.
unsafe fn packed_arguments<'a>(extra: *mut *mut c_void) -> Option<&'a [u8]> {
    if extra.is_null() {
        return None;
    }
    let mut buffer = None;
    let mut size = None;
    // A well-formed list has at most two entries, don't run away on a bad one
    for index in 0..4 {
        let key = *extra.add(index * 2) as usize;
        if key == CU_LAUNCH_PARAM_END_AS_INT as usize {
            break;
        }
        let value = *extra.add(index * 2 + 1);
        if key == CU_LAUNCH_PARAM_BUFFER_POINTER_AS_INT as usize {
            buffer = Some(value.cast::<u8>());
        } else if key == CU_LAUNCH_PARAM_BUFFER_SIZE_AS_INT as usize {
            size = Some(value.cast::<usize>());
        } else {
            return None;
        }
    }
    let size = size?;
    if size.is_null() {
        return None;
    }
    match (buffer?, *size) {
        (_, 0) => Some(&[]),
        (buffer, _) if buffer.is_null() => None,
        (buffer, size) => Some(std::slice::from_raw_parts(buffer, size)),
    }
}

/// Copies the arguments of a `kernelParams` launch into a packed parameter
/// buffer, the layout a launch through `extra` would use
unsafe fn pack_kernel_params(
    kernel_params: *mut *mut c_void,
    layout: &[kernel_replay::ptx_params::ParamSlot],
) -> Vec<u8> {
    let end = layout
        .iter()
        .map(|slot| slot.offset as usize + slot.size as usize)
        .max()
        .unwrap_or(0);
    let mut buffer = vec![0u8; end];
    for (index, slot) in layout.iter().enumerate() {
        let source = *kernel_params.add(index);
        if source.is_null() || slot.size == 0 {
            continue;
        }
        let offset = slot.offset as usize;
        ptr::copy_nonoverlapping(
            source.cast::<u8>(),
            buffer[offset..offset + slot.size as usize].as_mut_ptr(),
            slot.size as usize,
        );
    }
    buffer
}

pub(crate) fn launch_kernel_pre(
    state: &mut trace::StateTracker,
    libcuda: &mut CudaDynamicFns,
    function: CUfunction,
    grid: [u32; 3],
    block: [u32; 3],
    shared_mem_bytes: u32,
    kernel_params: *mut *mut c_void,
    extra: *mut *mut c_void,
) -> Option<Pending> {
    let recorder = state.recorder.as_mut()?;
    let packed_from_pointers;
    let args = if kernel_params.is_null() {
        unsafe { packed_arguments(extra) }
    } else {
        packed_from_pointers = recorder
            .param_layout(function.0 as u64)
            .map(|layout| unsafe { pack_kernel_params(kernel_params, layout) });
        packed_from_pointers.as_deref()
    };
    let mut device = TracedDevice {
        libcuda,
        use_async_read: false,
    };
    recorder.pre_launch(
        &mut device,
        LaunchParams {
            function: function.0 as u64,
            grid,
            block,
            shared_mem_bytes,
            args,
        },
    )
}

pub(crate) fn launch_kernel_post(
    state: &mut trace::StateTracker,
    libcuda: &mut CudaDynamicFns,
    pending: Option<Pending>,
    result: CUresult,
) {
    if let (Some(recorder), Some(pending)) = (state.recorder.as_mut(), pending) {
        let mut device = TracedDevice {
            libcuda,
            use_async_read: false,
        };
        recorder.post_launch(&mut device, pending, error_code(result));
    }
}

unsafe fn name_of<'a>(name: *const c_char) -> Option<std::borrow::Cow<'a, str>> {
    (!name.is_null()).then(|| CStr::from_ptr(name).to_string_lossy())
}

pub(crate) fn module_get_function(
    state: &mut trace::StateTracker,
    function: *mut CUfunction,
    module: CUmodule,
    name: *const c_char,
    result: CUresult,
) {
    let (Some(recorder), Ok(()), false) = (&mut state.recorder, result, function.is_null()) else {
        return;
    };
    if let Some(name) = unsafe { name_of(name) } {
        recorder.on_function(unsafe { (*function).0 } as u64, module.0 as u64, &name);
    }
}

pub(crate) fn module_get_global(
    state: &mut trace::StateTracker,
    libcuda: &mut CudaDynamicFns,
    dptr: *mut CUdeviceptr,
    bytes: *mut usize,
    module: CUmodule,
    name_ptr: *const c_char,
    result: CUresult,
) {
    // Both outputs are optional in CUDA, without the address there's no region
    let (Some(recorder), Ok(()), false) = (&mut state.recorder, result, dptr.is_null()) else {
        return;
    };
    let Some(name) = (unsafe { name_of(name_ptr) }) else {
        return;
    };
    let size = if bytes.is_null() {
        // PhysX asks only for the address of its constant buffers, ask the
        // driver for the size on its behalf
        let mut addr = CUdeviceptr_v2(ptr::null_mut());
        let mut size = 0usize;
        match libcuda.cuModuleGetGlobal_v2(&mut addr, &mut size, module, name_ptr) {
            Some(Ok(())) => size,
            _ => return,
        }
    } else {
        unsafe { *bytes }
    };
    let addr = unsafe { (*dptr).0 } as u64;
    recorder.on_global(module.0 as u64, &name, addr, size as u64);
}

pub(crate) fn module_get_tex_ref(
    state: &mut trace::StateTracker,
    texture: *mut CUtexref,
    module: CUmodule,
    name: *const c_char,
    result: CUresult,
) {
    let (Some(recorder), Ok(()), false) = (&mut state.recorder, result, texture.is_null()) else {
        return;
    };
    if let Some(name) = unsafe { name_of(name) } {
        recorder.on_texture(unsafe { *texture } as u64, module.0 as u64, &name);
    }
}
