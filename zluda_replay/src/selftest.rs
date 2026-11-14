//! A tiny CUDA workload with a known result.
//!
//! It checks that the CUDA library works at all, and running it under
//! zluda_trace with `ZLUDA_CAPTURE=1` gives a minimal capture to test the
//! record and replay pipeline with before moving on to a real application.

use kernel_replay::replay::Driver;

/// `output[i] = input[i] * 2 + 1` for `i < count`, one thread per element
const PTX_64: &str = "\
.version 6.5
.target sm_30
.address_size 64

.visible .entry selftest(
	.param .u64 input,
	.param .u64 output,
	.param .u32 count
)
{
	.reg .pred 	done;
	.reg .u64 	in_addr;
	.reg .u64 	out_addr;
	.reg .u64 	offset;
	.reg .u32 	n;
	.reg .u32 	tid;
	.reg .u32 	ctaid;
	.reg .u32 	ntid;
	.reg .u32 	idx;
	.reg .f32 	value;

	ld.param.u64 	in_addr, [input];
	ld.param.u64 	out_addr, [output];
	ld.param.u32 	n, [count];
	mov.u32 	tid, %tid.x;
	mov.u32 	ctaid, %ctaid.x;
	mov.u32 	ntid, %ntid.x;
	mad.lo.u32 	idx, ctaid, ntid, tid;
	setp.ge.u32 	done, idx, n;
	@done bra 	end;
	mul.wide.u32 	offset, idx, 4;
	add.u64 	in_addr, in_addr, offset;
	add.u64 	out_addr, out_addr, offset;
	ld.global.f32 	value, [in_addr];
	fma.rn.f32 	value, value, 0f40000000, 0f3F800000;
	st.global.f32 	[out_addr], value;
end:
	ret;
}
";

const PTX_32: &str = "\
.version 6.5
.target sm_30
.address_size 32

.visible .entry selftest(
	.param .u32 input,
	.param .u32 output,
	.param .u32 count
)
{
	.reg .pred 	done;
	.reg .u32 	in_addr;
	.reg .u32 	out_addr;
	.reg .u32 	offset;
	.reg .u32 	n;
	.reg .u32 	tid;
	.reg .u32 	ctaid;
	.reg .u32 	ntid;
	.reg .u32 	idx;
	.reg .f32 	value;

	ld.param.u32 	in_addr, [input];
	ld.param.u32 	out_addr, [output];
	ld.param.u32 	n, [count];
	mov.u32 	tid, %tid.x;
	mov.u32 	ctaid, %ctaid.x;
	mov.u32 	ntid, %ntid.x;
	mad.lo.u32 	idx, ctaid, ntid, tid;
	setp.ge.u32 	done, idx, n;
	@done bra 	end;
	shl.b32 	offset, idx, 2;
	add.u32 	in_addr, in_addr, offset;
	add.u32 	out_addr, out_addr, offset;
	ld.global.f32 	value, [in_addr];
	fma.rn.f32 	value, value, 0f40000000, 0f3F800000;
	st.global.f32 	[out_addr], value;
end:
	ret;
}
";

pub const PTX: &str = if cfg!(target_pointer_width = "64") {
    PTX_64
} else {
    PTX_32
};

const COUNT: u32 = 1000;
const BLOCK: u32 = 64;

pub fn run(driver: &mut dyn Driver) -> Result<(), String> {
    let bytes = COUNT as u64 * 4;
    let input = driver.alloc(bytes)?;
    let output = driver.alloc(bytes)?;
    let values: Vec<u8> = (0..COUNT)
        .flat_map(|i| (i as f32 * 0.25).to_le_bytes())
        .collect();
    driver.write(input, &values)?;
    driver.write(output, &vec![0u8; bytes as usize])?;

    let module = driver.load_module(PTX.as_bytes())?;
    let function = driver.get_function(module, "selftest")?;
    let ptr_size = std::mem::size_of::<usize>();
    let mut args = Vec::new();
    args.extend_from_slice(&input.to_le_bytes()[..ptr_size]);
    args.extend_from_slice(&output.to_le_bytes()[..ptr_size]);
    args.extend_from_slice(&COUNT.to_le_bytes());
    driver.launch(
        function,
        [COUNT.div_ceil(BLOCK), 1, 1],
        [BLOCK, 1, 1],
        0,
        &args,
    )?;
    driver.synchronize()?;

    let mut result = vec![0u8; bytes as usize];
    driver.read(output, &mut result)?;
    driver.unload_module(module)?;
    driver.free(input)?;
    driver.free(output)?;

    for i in 0..COUNT as usize {
        let actual = f32::from_le_bytes(result[i * 4..i * 4 + 4].try_into().unwrap());
        let expected = i as f32 * 0.25 * 2.0 + 1.0;
        if actual != expected {
            return Err(format!(
                "wrong result at element {i}: expected {expected}, got {actual}"
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn ptx_parses() {
        for ptx in [super::PTX_64, super::PTX_32] {
            let errors = ptx_parser::parse_for_errors(ptx);
            assert!(errors.is_empty(), "{errors:?}");
        }
    }
}
