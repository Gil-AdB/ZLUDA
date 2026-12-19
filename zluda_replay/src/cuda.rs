//! Minimal CUDA driver API binding used to replay captures.
//!
//! The functions are declared by hand with plain integer handles, so this tool
//! builds for 32-bit Windows without the rest of ZLUDA. Only functions that
//! ZLUDA's 32-bit `nvcuda.dll` implements are required.

use kernel_replay::replay::Driver;
use libloading::Library;
use std::ffi::{c_char, c_void, CString};
use std::ptr;

type CuResult = u32;
type Handle = *mut c_void;

const CUDA_ERROR_NOT_SUPPORTED: CuResult = 801;
const CU_LAUNCH_PARAM_END: usize = 0;
const CU_LAUNCH_PARAM_BUFFER_POINTER: usize = 1;
const CU_LAUNCH_PARAM_BUFFER_SIZE: usize = 2;

macro_rules! cuda_api {
    ($( fn $name:ident ( $($arg:ident : $ty:ty),* ); )*) => {
        #[allow(non_snake_case)]
        struct Api {
            $( $name: Option<unsafe extern "system" fn( $($ty),* ) -> CuResult>, )*
        }

        impl Api {
            unsafe fn load(library: &Library) -> Self {
                Api {
                    $( $name: library
                        .get::<unsafe extern "system" fn( $($ty),* ) -> CuResult>(
                            concat!(stringify!($name), "\0").as_bytes(),
                        )
                        .ok()
                        .map(|symbol| *symbol), )*
                }
            }
        }

        #[allow(non_snake_case)]
        impl Cuda {
            $(
                #[allow(dead_code)]
                unsafe fn $name(&self, $($arg : $ty),*) -> Result<(), String> {
                    let function = self
                        .api
                        .$name
                        .ok_or_else(|| concat!(stringify!($name), " is missing from the CUDA library").to_string())?;
                    check(stringify!($name), function($($arg),*))
                }
            )*
        }
    };
}

cuda_api! {
    fn cuInit(flags: u32);
    fn cuDeviceGet(device: *mut i32, ordinal: i32);
    fn cuDeviceGetName(name: *mut c_char, len: i32, device: i32);
    fn cuCtxCreate_v2(context: *mut Handle, flags: u32, device: i32);
    fn cuCtxDestroy_v2(context: Handle);
    fn cuCtxSynchronize();
    fn cuMemAlloc_v2(dptr: *mut usize, bytes: usize);
    fn cuMemFree_v2(dptr: usize);
    fn cuMemcpyHtoD_v2(dst: usize, src: *const c_void, bytes: usize);
    fn cuMemcpyDtoH_v2(dst: *mut c_void, src: usize, bytes: usize);
    fn cuMemcpyDtoHAsync_v2(dst: *mut c_void, src: usize, bytes: usize, stream: Handle);
    fn cuModuleLoadData(module: *mut Handle, image: *const c_void);
    fn cuModuleUnload(module: Handle);
    fn cuModuleGetFunction(function: *mut Handle, module: Handle, name: *const c_char);
    fn cuModuleGetGlobal_v2(dptr: *mut usize, bytes: *mut usize, module: Handle, name: *const c_char);
    fn cuModuleGetTexRef(texture: *mut Handle, module: Handle, name: *const c_char);
    fn cuTexRefSetFormat(texture: Handle, format: u32, components: i32);
    fn cuTexRefSetAddress_v2(offset: *mut usize, texture: Handle, dptr: usize, bytes: usize);
    fn cuTexRefSetFlags(texture: Handle, flags: u32);
    fn cuTexRefSetFilterMode(texture: Handle, mode: u32);
    fn cuTexRefSetAddressMode(texture: Handle, dim: i32, mode: u32);
    fn cuEventCreate(event: *mut Handle, flags: u32);
    fn cuEventRecord(event: Handle, stream: Handle);
    fn cuEventSynchronize(event: Handle);
    fn cuEventElapsedTime(milliseconds: *mut f32, start: Handle, end: Handle);
    fn cuLaunchKernel(
        function: Handle,
        grid_x: u32,
        grid_y: u32,
        grid_z: u32,
        block_x: u32,
        block_y: u32,
        block_z: u32,
        shared_mem_bytes: u32,
        stream: Handle,
        kernel_params: *mut *mut c_void,
        extra: *mut *mut c_void
    );
}

fn error_name(code: CuResult) -> &'static str {
    match code {
        1 => "INVALID_VALUE",
        2 => "OUT_OF_MEMORY",
        3 => "NOT_INITIALIZED",
        4 => "DEINITIALIZED",
        100 => "NO_DEVICE",
        101 => "INVALID_DEVICE",
        200 => "INVALID_IMAGE",
        201 => "INVALID_CONTEXT",
        209 => "NO_BINARY_FOR_GPU",
        218 => "INVALID_PTX",
        400 => "INVALID_HANDLE",
        500 => "NOT_FOUND",
        700 => "ILLEGAL_ADDRESS",
        701 => "LAUNCH_OUT_OF_RESOURCES",
        719 => "LAUNCH_FAILED",
        801 => "NOT_SUPPORTED",
        999 => "UNKNOWN",
        _ => "?",
    }
}

fn check(name: &str, code: CuResult) -> Result<(), String> {
    if code == 0 {
        Ok(())
    } else {
        Err(format!("{name} failed with {code} ({})", error_name(code)))
    }
}

fn to_usize(value: u64) -> Result<usize, String> {
    usize::try_from(value).map_err(|_| format!("{value:#x} does not fit this process"))
}

pub struct Cuda {
    api: Api,
    context: Handle,
    /// ZLUDA's 32-bit nvcuda only has the asynchronous device to host copy
    use_async_read: bool,
    /// Start and end event for timing launches and an empty kernel, created
    /// on first use
    timer: Option<(Handle, Handle, Handle)>,
    pub device_name: String,
    // Declared last, it must outlive the function pointers in `api`
    _library: Library,
}

impl Cuda {
    pub fn new(library_path: &str, device_ordinal: i32) -> Result<Self, String> {
        unsafe {
            let library =
                Library::new(library_path).map_err(|e| format!("loading {library_path}: {e}"))?;
            let api = Api::load(&library);
            let mut cuda = Cuda {
                api,
                context: ptr::null_mut(),
                use_async_read: false,
                timer: None,
                device_name: String::new(),
                _library: library,
            };
            cuda.cuInit(0)?;
            let mut device = 0;
            cuda.cuDeviceGet(&mut device, device_ordinal)?;
            let mut name = [0 as c_char; 256];
            if cuda
                .cuDeviceGetName(name.as_mut_ptr(), name.len() as i32, device)
                .is_ok()
            {
                cuda.device_name = std::ffi::CStr::from_ptr(name.as_ptr())
                    .to_string_lossy()
                    .into_owned();
            }
            let mut context = ptr::null_mut();
            cuda.cuCtxCreate_v2(&mut context, 0, device)?;
            cuda.context = context;
            Ok(cuda)
        }
    }
}

impl Drop for Cuda {
    fn drop(&mut self) {
        if !self.context.is_null() {
            unsafe { self.cuCtxDestroy_v2(self.context) }.ok();
        }
    }
}

fn name(text: &str) -> Result<CString, String> {
    CString::new(text).map_err(|_| "name contains a NUL byte".to_string())
}

impl Driver for Cuda {
    fn alloc(&mut self, size: u64) -> Result<u64, String> {
        let mut dptr = 0usize;
        unsafe { self.cuMemAlloc_v2(&mut dptr, to_usize(size)?) }?;
        Ok(dptr as u64)
    }

    fn free(&mut self, addr: u64) -> Result<(), String> {
        unsafe { self.cuMemFree_v2(to_usize(addr)?) }
    }

    fn write(&mut self, addr: u64, data: &[u8]) -> Result<(), String> {
        if data.is_empty() {
            return Ok(());
        }
        unsafe { self.cuMemcpyHtoD_v2(to_usize(addr)?, data.as_ptr().cast(), data.len()) }
    }

    fn read(&mut self, addr: u64, out: &mut [u8]) -> Result<(), String> {
        if out.is_empty() {
            return Ok(());
        }
        let addr = to_usize(addr)?;
        if !self.use_async_read {
            let missing = self.api.cuMemcpyDtoH_v2.is_none();
            let result = match self.api.cuMemcpyDtoH_v2 {
                Some(function) => unsafe { function(out.as_mut_ptr().cast(), addr, out.len()) },
                None => CUDA_ERROR_NOT_SUPPORTED,
            };
            if missing || result == CUDA_ERROR_NOT_SUPPORTED {
                self.use_async_read = true;
            } else {
                return check("cuMemcpyDtoH_v2", result);
            }
        }
        unsafe {
            self.cuMemcpyDtoHAsync_v2(out.as_mut_ptr().cast(), addr, out.len(), ptr::null_mut())?;
            self.cuCtxSynchronize()
        }
    }

    fn load_module(&mut self, ptx: &[u8]) -> Result<u64, String> {
        let image = CString::new(ptx).map_err(|_| "module text contains a NUL byte")?;
        let mut module = ptr::null_mut();
        unsafe { self.cuModuleLoadData(&mut module, image.as_ptr().cast()) }?;
        Ok(module as u64)
    }

    fn unload_module(&mut self, module: u64) -> Result<(), String> {
        unsafe { self.cuModuleUnload(to_usize(module)? as Handle) }
    }

    fn get_function(&mut self, module: u64, function_name: &str) -> Result<u64, String> {
        let function_name = name(function_name)?;
        let mut function = ptr::null_mut();
        unsafe {
            self.cuModuleGetFunction(
                &mut function,
                to_usize(module)? as Handle,
                function_name.as_ptr(),
            )
        }?;
        Ok(function as u64)
    }

    fn get_global(&mut self, module: u64, global_name: &str) -> Result<(u64, u64), String> {
        let global_name = name(global_name)?;
        let (mut dptr, mut bytes) = (0usize, 0usize);
        unsafe {
            self.cuModuleGetGlobal_v2(
                &mut dptr,
                &mut bytes,
                to_usize(module)? as Handle,
                global_name.as_ptr(),
            )
        }?;
        Ok((dptr as u64, bytes as u64))
    }

    fn get_texture(&mut self, module: u64, texture_name: &str) -> Result<u64, String> {
        let texture_name = name(texture_name)?;
        let mut texture = ptr::null_mut();
        unsafe {
            self.cuModuleGetTexRef(
                &mut texture,
                to_usize(module)? as Handle,
                texture_name.as_ptr(),
            )
        }?;
        Ok(texture as u64)
    }

    fn texture_set_format(
        &mut self,
        texture: u64,
        format: u32,
        components: i32,
    ) -> Result<(), String> {
        unsafe { self.cuTexRefSetFormat(to_usize(texture)? as Handle, format, components) }
    }

    fn texture_set_address(&mut self, texture: u64, addr: u64, bytes: u64) -> Result<(), String> {
        let mut offset = 0usize;
        unsafe {
            self.cuTexRefSetAddress_v2(
                &mut offset,
                to_usize(texture)? as Handle,
                to_usize(addr)?,
                to_usize(bytes)?,
            )
        }
    }

    fn texture_set_flags(&mut self, texture: u64, flags: u32) -> Result<(), String> {
        unsafe { self.cuTexRefSetFlags(to_usize(texture)? as Handle, flags) }
    }

    fn texture_set_filter_mode(&mut self, texture: u64, mode: u32) -> Result<(), String> {
        unsafe { self.cuTexRefSetFilterMode(to_usize(texture)? as Handle, mode) }
    }

    fn texture_set_address_mode(
        &mut self,
        texture: u64,
        dim: i32,
        mode: u32,
    ) -> Result<(), String> {
        unsafe { self.cuTexRefSetAddressMode(to_usize(texture)? as Handle, dim, mode) }
    }

    fn launch(
        &mut self,
        function: u64,
        grid: [u32; 3],
        block: [u32; 3],
        shared_mem_bytes: u32,
        args: &[u8],
    ) -> Result<(), String> {
        // The same parameter passing style PhysX uses: one packed buffer.
        // Copy it to keep the 8 byte alignment CUDA may assume.
        let mut buffer = vec![0u64; args.len().div_ceil(8).max(1)];
        unsafe {
            ptr::copy_nonoverlapping(args.as_ptr(), buffer.as_mut_ptr().cast::<u8>(), args.len())
        };
        let mut size = args.len();
        let mut extra = [
            CU_LAUNCH_PARAM_BUFFER_POINTER as *mut c_void,
            buffer.as_mut_ptr().cast::<c_void>(),
            CU_LAUNCH_PARAM_BUFFER_SIZE as *mut c_void,
            (&mut size as *mut usize).cast::<c_void>(),
            CU_LAUNCH_PARAM_END as *mut c_void,
        ];
        unsafe {
            self.cuLaunchKernel(
                to_usize(function)? as Handle,
                grid[0],
                grid[1],
                grid[2],
                block[0],
                block[1],
                block[2],
                shared_mem_bytes,
                ptr::null_mut(),
                ptr::null_mut(),
                extra.as_mut_ptr(),
            )
        }
    }

    fn launch_with_kernel_params(
        &mut self,
        function: u64,
        grid: [u32; 3],
        block: [u32; 3],
        shared_mem_bytes: u32,
        args: &[u8],
        layout: &[kernel_replay::ptx_params::ParamSlot],
    ) -> Result<(), String> {
        let mut buffer = vec![0u64; args.len().div_ceil(8).max(1)];
        unsafe {
            ptr::copy_nonoverlapping(args.as_ptr(), buffer.as_mut_ptr().cast::<u8>(), args.len())
        };
        let base = buffer.as_mut_ptr().cast::<u8>();
        let mut params = layout
            .iter()
            .map(|slot| {
                if (slot.offset + slot.size) as usize > args.len() {
                    return Err(format!(
                        "parameter at {} of {} bytes is past the {} recorded bytes",
                        slot.offset,
                        slot.size,
                        args.len()
                    ));
                }
                Ok(unsafe { base.add(slot.offset as usize) }.cast::<c_void>())
            })
            .collect::<Result<Vec<_>, _>>()?;
        unsafe {
            self.cuLaunchKernel(
                to_usize(function)? as Handle,
                grid[0],
                grid[1],
                grid[2],
                block[0],
                block[1],
                block[2],
                shared_mem_bytes,
                ptr::null_mut(),
                params.as_mut_ptr(),
                ptr::null_mut(),
            )
        }
    }

    fn synchronize(&mut self) -> Result<(), String> {
        unsafe { self.cuCtxSynchronize() }
    }

    fn timer_start(&mut self) -> Result<(), String> {
        let (start, _, empty) = match self.timer {
            Some(timer) => timer,
            None => {
                const EMPTY: &str = ".version 3.0\n.target sm_20\n.address_size 32\n.visible .entry zluda_replay_empty()\n{\n    ret;\n}\n\0";
                let ptx = if size_of::<usize>() == 8 {
                    EMPTY.replace("address_size 32", "address_size 64")
                } else {
                    EMPTY.to_string()
                };
                let (mut start, mut end, mut module, mut empty) = (
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                    ptr::null_mut(),
                );
                unsafe {
                    self.cuEventCreate(&mut start, 0)?;
                    self.cuEventCreate(&mut end, 0)?;
                    self.cuModuleLoadData(&mut module, ptx.as_ptr().cast())?;
                    self.cuModuleGetFunction(&mut empty, module, c"zluda_replay_empty".as_ptr())?;
                }
                *self.timer.insert((start, end, empty))
            }
        };
        // On an idle GPU some drivers (AMD through ZLUDA) stamp the start
        // event differently from the end event, which can make short
        // launches come out negative. After a kernel both are GPU times.
        // An empty packed buffer, the only kind ZLUDA's 32-bit nvcuda takes
        self.launch(empty as u64, [1; 3], [1; 3], 0, &[])?;
        unsafe { self.cuEventRecord(start, ptr::null_mut()) }
    }

    fn timer_stop(&mut self) -> Result<Option<f64>, String> {
        let Some((start, end, _)) = self.timer else {
            return Ok(None);
        };
        let mut ms = 0f32;
        unsafe {
            self.cuEventRecord(end, ptr::null_mut())?;
            self.cuEventSynchronize(end)?;
            self.cuEventElapsedTime(&mut ms, start, end)?;
        }
        Ok(Some(ms as f64 * 1000.0))
    }
}
