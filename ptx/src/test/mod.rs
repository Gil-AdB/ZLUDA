use crate::pass::{self, TranslateError};
use ptx_parser as ast;

mod spirv_run;

#[cfg(not(feature = "ci_build"))]
#[macro_export]
macro_rules! read_test_file {
    ($file:expr) => {
        {
            use std::path::PathBuf;
            // CARGO_MANIFEST_DIR is the crate directory (ptx), but file! is relative to the workspace root (and therefore also includes ptx).
            let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
            path.pop();
            path.push(file!());
            path.pop();
            path.push($file);
            std::fs::read_to_string(path).unwrap()
        }
    };
}

#[cfg(feature = "ci_build")]
#[macro_export]
macro_rules! read_test_file {
    ($file:expr) => {
        include_str!($file).to_string()
    };
}
pub(crate) use read_test_file;

fn parse_and_assert(ptx_text: &str) {
    ast::parse_module_checked(ptx_text).unwrap();
}

fn compile_and_assert(ptx_text: &str) -> Result<(), TranslateError> {
    let ast = ast::parse_module_checked(ptx_text).unwrap();
    let attributes = pass::Attributes {
        clock_rate: 2124000,
    };
    crate::to_llvm_module(ast, attributes, |_| {})?;
    Ok(())
}

#[test]
fn empty() {
    parse_and_assert(".version 6.5 .target sm_30, debug");
}

#[test]
fn operands_ptx() {
    let vector_add = include_str!("operands.ptx");
    parse_and_assert(vector_add);
}

#[test]
#[allow(non_snake_case)]
fn vectorAdd_kernel64_ptx() -> Result<(), TranslateError> {
    let vector_add = include_str!("vectorAdd_kernel64.ptx");
    compile_and_assert(vector_add)
}

#[test]
#[allow(non_snake_case)]
fn _Z9vectorAddPKfS0_Pfi_ptx() -> Result<(), TranslateError> {
    let vector_add = include_str!("_Z9vectorAddPKfS0_Pfi.ptx");
    compile_and_assert(vector_add)
}

#[test]
#[allow(non_snake_case)]
fn vectorAdd_11_ptx() -> Result<(), TranslateError> {
    let vector_add = include_str!("vectorAdd_11.ptx");
    compile_and_assert(vector_add)
}

// A 32 bit kernel's parameter buffer is split with these sizes and alignments,
// a `.b8` array with `.align` must not be placed at its natural alignment of 1.
// From PhysX's IOFX_makeSortKeys, which got garbage camera vectors otherwise.
#[test]
fn explicit_args_size_align_32bit_respects_align() -> Result<(), TranslateError> {
    let ptx = "
.version 4.1
.target sm_50
.address_size 32

.visible .entry kernel(
    .param .u32 kernel_param_0,
    .param .u16 kernel_param_1,
    .param .u8 kernel_param_2,
    .param .align 4 .b8 kernel_param_3[12],
    .param .align 8 .b8 kernel_param_4[16],
    .param .f32 kernel_param_5
)
{
    ret;
}
";
    let ast = ast::parse_module_checked(ptx).unwrap();
    let attributes = pass::Attributes {
        clock_rate: 2124000,
    };
    let module = crate::to_llvm_module(ast, attributes, |_| {})?;
    let metadata32 = module.metadata32.unwrap();
    assert_eq!(metadata32.explicit_args_size_align.len(), 1);
    let (name, args) = &metadata32.explicit_args_size_align[0];
    assert_eq!(name, "kernel");
    assert_eq!(args, &[(4, 4), (2, 2), (1, 1), (12, 4), (16, 8), (4, 4)]);
    Ok(())
}

// Global variables of a 32 bit module are placed in the memory by the host, so
// their content must be converted to bytes. PhysX's cloth solver has a `.f32`
#[test]
fn globals_32bit_layout() -> Result<(), TranslateError> {
    let ptx = "
.version 5.0
.target sm_60
.address_size 32

.global .align 4 .f32 float_scalar = 0f3F733333;
.global .u32 uninitialized;
.const .s16 signed_array[3] = {-2, 258};
.global .align 16 .b8 bytes[4] = {10, 255};
.global .f32 float_array[2] = {0f3f800000};
.global .f64 double = 0d3ff8000000000000;
.const .v4 .f32 vector;
.global .u16 multi_dim[2][3];
.global .b32 float_bits = 0f3f800000;

.visible .entry kernel()
{
    ret;
}
";
    let ast = ast::parse_module_checked(ptx).unwrap();
    let attributes = pass::Attributes {
        clock_rate: 2124000,
    };
    let module = crate::to_llvm_module(ast, attributes, |_| {})?;
    let globals = module
        .metadata32
        .unwrap()
        .globals
        .into_iter()
        .map(|g| (g.name.to_string(), g.align, g.initializer.to_vec()))
        .collect::<Vec<_>>();
    let expected = [
        ("float_scalar", 4, 0.95f32.to_le_bytes().to_vec()),
        ("uninitialized", 4, vec![0; 4]),
        ("signed_array", 2, vec![0xfe, 0xff, 2, 1, 0, 0]),
        ("bytes", 16, vec![10, 255, 0, 0]),
        ("float_array", 4, vec![0, 0, 0x80, 0x3f, 0, 0, 0, 0]),
        ("double", 8, 1.5f64.to_le_bytes().to_vec()),
        ("vector", 16, vec![0; 16]),
        ("multi_dim", 2, vec![0; 12]),
        ("float_bits", 4, 1f32.to_le_bytes().to_vec()),
    ]
    .map(|(name, align, bytes)| (name.to_string(), align, bytes));
    assert_eq!(globals, expected);
    Ok(())
}
