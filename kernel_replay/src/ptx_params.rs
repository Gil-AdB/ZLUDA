//! Kernel parameter layouts read from PTX text.
//!
//! A launch through `kernelParams` passes an array of pointers, one per
//! kernel parameter, without their sizes. The sizes and alignments are
//! declared in the `.entry` of the kernel's PTX, so they are read from there
//! and the arguments are packed the way a launch through `extra` would pass
//! them: every parameter at the next offset aligned to its alignment.

use std::collections::HashMap;

/// Where one parameter goes in the packed parameter buffer
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParamSlot {
    pub offset: u32,
    pub size: u32,
}

/// Packed parameter layouts of all kernels declared in `ptx`, by kernel name.
/// Kernels whose parameter list can't be understood are left out.
pub fn entry_layouts(ptx: &str) -> HashMap<String, Vec<ParamSlot>> {
    let mut layouts = HashMap::new();
    let mut rest = ptx;
    while let Some(start) = find_entry(rest) {
        rest = &rest[start + ".entry".len()..];
        let open = rest.find('(').unwrap_or(usize::MAX);
        let body = rest.find('{').unwrap_or(usize::MAX);
        // An entry without parameters has no parentheses before its body
        if body < open {
            let name = rest[..body].trim();
            if is_identifier(name) {
                layouts.insert(name.to_string(), Vec::new());
            }
            rest = &rest[body..];
            continue;
        }
        if open == usize::MAX {
            break;
        }
        let name = rest[..open].trim();
        let Some(close) = rest[open..].find(')') else {
            break;
        };
        let list = &rest[open + 1..open + close];
        rest = &rest[open + close..];
        if !is_identifier(name) {
            continue;
        }
        if let Some(layout) = parse_param_list(list) {
            layouts.insert(name.to_string(), layout);
        }
    }
    layouts
}

/// Finds the next `.entry` directive, skipping comments
fn find_entry(text: &str) -> Option<usize> {
    let mut offset = 0;
    loop {
        let rest = &text[offset..];
        let entry = rest.find(".entry")?;
        let line_start = rest[..entry].rfind('\n').map_or(0, |i| i + 1);
        if rest[line_start..entry].contains("//") {
            offset += entry + ".entry".len();
            continue;
        }
        let after = rest[entry + ".entry".len()..].chars().next();
        if after.is_some_and(|c| c.is_whitespace()) {
            return Some(offset + entry);
        }
        offset += entry + ".entry".len();
    }
}

fn is_identifier(name: &str) -> bool {
    !name.is_empty()
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '$' | '%'))
}

fn parse_param_list(list: &str) -> Option<Vec<ParamSlot>> {
    let mut offset = 0u32;
    let mut slots = Vec::new();
    let list = strip_comments(list);
    for param in list.split(',') {
        let param = param.trim();
        if param.is_empty() {
            continue;
        }
        let (size, align) = parse_param(param)?;
        offset = offset.checked_next_multiple_of(align)?;
        slots.push(ParamSlot { offset, size });
        offset = offset.checked_add(size)?;
    }
    Some(slots)
}

fn strip_comments(text: &str) -> String {
    text.lines()
        .map(|line| line.split("//").next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Size and alignment of one parameter such as `.param .u32 n`,
/// `.param .align 8 .b8 s[16]` or `.param .u64 .ptr .global .align 4 p`
fn parse_param(param: &str) -> Option<(u32, u32)> {
    let mut words = param.split_whitespace().peekable();
    if words.next()? != ".param" {
        return None;
    }
    let mut align = None;
    let mut type_size = None;
    let mut name = None;
    while let Some(word) = words.next() {
        match word {
            ".align" => {
                let value = words.next()?.parse::<u32>().ok()?;
                // `.ptr .align N` is the alignment of the pointed-to memory
                if type_size.is_none() {
                    align = Some(value);
                }
            }
            ".ptr" | ".global" | ".shared" | ".const" | ".local" => {}
            _ if word.starts_with('.') => type_size = Some(scalar_size(word)?),
            _ => {
                name = Some(word);
                break;
            }
        }
    }
    let type_size = type_size?;
    let count = match name?.split_once('[') {
        None => 1,
        Some((_, dims)) => dims
            .split('[')
            .map(|dim| dim.trim_end_matches(']').trim().parse::<u32>().ok())
            .try_fold(1u32, |total, dim| total.checked_mul(dim?))?,
    };
    let align = align.unwrap_or(type_size);
    if align == 0 || !align.is_power_of_two() {
        return None;
    }
    Some((type_size.checked_mul(count)?, align))
}

fn scalar_size(ty: &str) -> Option<u32> {
    let bits = ty.trim_start_matches('.');
    let bits = bits.trim_start_matches(['b', 'u', 's', 'f']);
    match bits {
        "8" => Some(1),
        "16" => Some(2),
        "32" => Some(4),
        "64" => Some(8),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slots(pairs: &[(u32, u32)]) -> Vec<ParamSlot> {
        pairs
            .iter()
            .map(|&(offset, size)| ParamSlot { offset, size })
            .collect()
    }

    #[test]
    fn modern_ptx() {
        let ptx = "
.version 4.1
.target sm_50
.address_size 32

	// .globl	MemCopyBatchedAsync
.visible .entry MemCopyBatchedAsync(
	.param .u32 MemCopyBatchedAsync_param_0,
	.param .u8 MemCopyBatchedAsync_param_1,
	.param .align 8 .b8 MemCopyBatchedAsync_param_2[24],
	.param .f64 MemCopyBatchedAsync_param_3
)
{
	ret;
}
.entry NoParams
{
	ret;
}
";
        let layouts = entry_layouts(ptx);
        assert_eq!(
            layouts["MemCopyBatchedAsync"],
            slots(&[(0, 4), (4, 1), (8, 24), (32, 8)])
        );
        assert_eq!(layouts["NoParams"], Vec::new());
        assert_eq!(layouts.len(), 2);
    }

    #[test]
    fn pointer_qualifiers_and_old_ptx() {
        let ptx = "
.entry k(.param .u64 .ptr .global .align 16 p, .param .s16 a, .param .b32 m[2][3])
{ ret; }
	.entry _Z3oldPfi (
		.param .u32 __cudaparm__Z3oldPfi_out,
		.param .s32 __cudaparm__Z3oldPfi_n)
	{
	}
";
        let layouts = entry_layouts(ptx);
        assert_eq!(layouts["k"], slots(&[(0, 8), (8, 2), (12, 24)]));
        assert_eq!(layouts["_Z3oldPfi"], slots(&[(0, 4), (4, 4)]));
    }

    #[test]
    fn unknown_parameters_leave_the_kernel_out() {
        let ptx = ".entry bad(.param .texref t) { }\n.entry good(.param .u32 n) { }";
        let layouts = entry_layouts(ptx);
        assert!(!layouts.contains_key("bad"));
        assert_eq!(layouts["good"], slots(&[(0, 4)]));
    }
}
