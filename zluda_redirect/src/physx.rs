// Old PhysX games ship PhysX and APEX DLLs whose GPU code is compiled only for
// GPUs from before 2013. There is no PTX in them and ZLUDA can't run them.
// For many games the user already has rebuilt DLLs that contain PTX: they are a
// part of NVIDIA PhysX System Software. Every game has an ID, which is looked up
// in a registry table by NVIDIA's PhysXUpdateLoader.dll. Not every game passes
// its ID correctly, in which case the outdated DLL gets loaded.
// This module finds the ID itself and passes it to PhysXUpdateLoader.dll.
// Game files are never modified. If anything fails we load what the game wanted

use rustc_hash::FxHashMap;
use std::cell::Cell;
use std::ffi::{c_char, CString, OsString};
use std::os::windows::ffi::{OsStrExt, OsStringExt};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::{env, fs, mem, ptr, slice};
use windows_sys::w;
use windows_sys::Win32::Foundation::{HMODULE, NO_ERROR};
use windows_sys::Win32::Storage::FileSystem::SearchPathW;
use windows_sys::Win32::System::Diagnostics::Debug::OutputDebugStringW;
use windows_sys::Win32::System::LibraryLoader::{
    GetModuleHandleW, GetProcAddress, LOAD_WITH_ALTERED_SEARCH_PATH,
};
use windows_sys::Win32::System::Memory::{
    VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, PAGE_GUARD, PAGE_NOACCESS,
};
use windows_sys::Win32::System::Registry::{
    RegCloseKey, RegEnumKeyExW, RegGetValueW, RegOpenKeyExW, HKEY, HKEY_LOCAL_MACHINE, KEY_READ,
    RRF_RT_REG_SZ,
};

#[cfg(target_pointer_width = "32")]
const UPDATE_LOADER: &str = "PhysXUpdateLoader.dll";
#[cfg(target_pointer_width = "64")]
const UPDATE_LOADER: &str = "PhysXUpdateLoader64.dll";
const DLL_TABLE: &str = r"SOFTWARE\NVIDIA Corporation\PhysXUpdateLoader\DllTable";
const SYSTEM_SOFTWARE: &str = r"SOFTWARE\AGEIA Technologies";
const GUID_LEN: usize = 36;

pub(crate) type LoadLibraryW = unsafe extern "system" fn(*const u16) -> HMODULE;
pub(crate) type LoadLibraryExW =
    unsafe extern "system" fn(*const u16, windows_sys::Win32::Foundation::HANDLE, u32) -> HMODULE;
// https://github.com/NVIDIAGameWorks/PhysX-3.4/blob/master/PhysX_3.4/Source/Common/src/windows/CmWindowsModuleUpdateLoader.cpp
type GetUpdatedModule = unsafe extern "C" fn(*const c_char, *const c_char) -> HMODULE;

#[derive(Clone, Debug, PartialEq)]
enum Replacement {
    // DLL rebuilt for this particular game
    Game { file_name: String, guid: String },
    // DLL shared by all the games that use the same version of PhysX
    Generic(PathBuf),
}

// Returns None if the original DLL should be loaded
pub(crate) unsafe fn load_replacement(
    name: &[u16],
    load_library: LoadLibraryW,
    load_library_ex: LoadLibraryExW,
) -> Option<HMODULE> {
    thread_local! {
        // PhysXUpdateLoader.dll calls LoadLibrary, which calls this function
        static IS_LOADING: Cell<bool> = const { Cell::new(false) };
    }
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            IS_LOADING.set(false);
        }
    }
    let name = PathBuf::from(OsString::from_wide(name));
    if !is_physx_dll(&name) || IS_LOADING.replace(true) {
        return None;
    }
    let _guard = Guard;
    let path = find_dll(&name)?;
    let replacement = {
        static CACHE: OnceLock<Mutex<FxHashMap<PathBuf, Option<Replacement>>>> = OnceLock::new();
        let mut cache = CACHE.get_or_init(Default::default).lock().ok()?;
        cache
            .entry(path)
            .or_insert_with_key(|path| find_replacement(path))
            .clone()?
    };
    let module = match replacement {
        Replacement::Game { file_name, guid } => {
            let update_loader = load_update_loader(load_library, load_library_ex)?;
            let get_updated_module =
                GetProcAddress(update_loader, c"GetUpdatedModule".as_ptr().cast())?;
            let get_updated_module = mem::transmute::<_, GetUpdatedModule>(get_updated_module);
            let file_name = CString::new(file_name).ok()?;
            let guid = CString::new(guid).ok()?;
            get_updated_module(file_name.as_ptr(), guid.as_ptr())
        }
        Replacement::Generic(path) => {
            let path = to_wide(path);
            load_library_ex(
                path.as_ptr(),
                ptr::null_mut(),
                LOAD_WITH_ALTERED_SEARCH_PATH,
            )
        }
    };
    if module.is_null() {
        None
    } else {
        Some(module)
    }
}

unsafe fn load_update_loader(
    load_library: LoadLibraryW,
    load_library_ex: LoadLibraryExW,
) -> Option<HMODULE> {
    let module = read_registry_string(SYSTEM_SOFTWARE, "PhysXCore Path")
        .and_then(|engine| {
            Some(
                Path::new(&engine)
                    .parent()?
                    .join("Common")
                    .join(UPDATE_LOADER),
            )
        })
        .map(|path| {
            let path = to_wide(path);
            load_library_ex(
                path.as_ptr(),
                ptr::null_mut(),
                LOAD_WITH_ALTERED_SEARCH_PATH,
            )
        })
        .filter(|module| !module.is_null())
        // This is how PhysX does it: relies on %PATH%
        .unwrap_or_else(|| load_library(to_wide(UPDATE_LOADER).as_ptr()));
    if module.is_null() {
        None
    } else {
        Some(module)
    }
}

fn find_replacement(path: &Path) -> Option<Replacement> {
    if env::var_os("ZLUDA_KEEP_BUNDLED_PHYSX").is_some_and(|value| value == "1") {
        return None;
    }
    let content = fs::read(path).ok()?;
    if !has_only_outdated_gpu_code(&content) {
        return None;
    }
    let file_name = path.file_name()?.to_str()?;
    let replacement = find_game_replacement(file_name)
        .or_else(|| find_generic_replacement(file_name, file_version(&content)?));
    let message = match replacement {
        Some(ref replacement) => format!("replacing it with {replacement:?}"),
        None => "found no replacement".to_string(),
    };
    let message = format!("[ZLUDA] {} has no PTX, {message}\n", path.to_string_lossy());
    unsafe { OutputDebugStringW(to_wide(message).as_ptr()) };
    replacement
}

fn find_game_replacement(file_name: &str) -> Option<Replacement> {
    let guids = registry_subkeys(DLL_TABLE);
    let guid = unsafe { find_in_main_module(&guids) }
        .into_iter()
        .find(|guid| provides_dll(guid, file_name))?;
    Some(Replacement::Game {
        file_name: file_name.to_string(),
        guid,
    })
}

// A game either has a single replaced DLL or a whole directory of them
fn provides_dll(guid: &str, file_name: &str) -> bool {
    let key = format!(r"{DLL_TABLE}\{guid}");
    let dll = match read_registry_string(&key, "dll_path") {
        Some(path) => PathBuf::from(path),
        None => match read_registry_string(&key, "dll_base_directory") {
            Some(directory) => Path::new(&directory).join(file_name),
            None => return false,
        },
    };
    dll.file_name()
        .is_some_and(|name| name.eq_ignore_ascii_case(file_name))
        && has_usable_gpu_code(&dll)
}

// There is no generic replacement for 2.8.4 and newer
fn find_generic_replacement(file_name: &str, version: (u16, u16, u16)) -> Option<Replacement> {
    if !file_name.eq_ignore_ascii_case("PhysXCore.dll") {
        return None;
    }
    let engine = read_registry_string(SYSTEM_SOFTWARE, "PhysXCore Path")?;
    let (major, minor, bugfix) = version;
    let dll = Path::new(&engine)
        .join(format!("v{major}.{minor}.{bugfix}"))
        .join(file_name);
    has_usable_gpu_code(&dll).then_some(Replacement::Generic(dll))
}

fn has_usable_gpu_code(path: &Path) -> bool {
    fs::read(path).is_ok_and(|content| !has_only_outdated_gpu_code(&content))
}

fn is_physx_dll(name: &Path) -> bool {
    let is_dll = name
        .extension()
        .map_or(true, |extension| extension.eq_ignore_ascii_case("dll"));
    let stem = match name.file_stem().and_then(|stem| stem.to_str()) {
        Some(stem) => stem.to_ascii_lowercase(),
        None => return false,
    };
    is_dll && (stem.starts_with("physx") || stem.starts_with("apex"))
}

fn find_dll(name: &Path) -> Option<PathBuf> {
    let name = to_wide(name);
    let mut buffer = vec![0u16; 1024];
    let len = unsafe {
        SearchPathW(
            ptr::null(),
            name.as_ptr(),
            w!(".dll"),
            buffer.len() as u32,
            buffer.as_mut_ptr(),
            ptr::null_mut(),
        )
    } as usize;
    if len == 0 || len >= buffer.len() {
        return None;
    }
    Some(PathBuf::from(OsString::from_wide(&buffer[..len])))
}

fn has_only_outdated_gpu_code(content: &[u8]) -> bool {
    const FATBIN_MAGIC: [u8; 4] = 0xBA55ED50u32.to_le_bytes();
    let mut has_gpu_code = false;
    for offset in find_all(content, &FATBIN_MAGIC) {
        match fatbin_has_ptx(&content[offset..]) {
            Some(true) => return false,
            Some(false) => has_gpu_code = true,
            None => {}
        }
    }
    // Before CUDA 4.0 there was no fatbin container, just separate strings:
    // PTX and either ELF or (before CUDA 3.0) textual machine code
    if find_all(content, b".target sm_").next().is_some() {
        return false;
    }
    has_gpu_code
        || find_all(content, b".nv.info").next().is_some()
        || find_all(content, b"architecture {sm_").next().is_some()
}

// Returns None if this is not a fatbin. We can't use FatbinFileHeader because
// files in the outdated fatbins have an older version of the header
fn fatbin_has_ptx(fatbin: &[u8]) -> Option<bool> {
    const KIND_PTX: u16 = 1;
    let read_u16 = |offset: usize| {
        let bytes = fatbin.get(offset..offset.checked_add(2)?)?;
        Some(u16::from_le_bytes(bytes.try_into().ok()?))
    };
    let read_u32 = |offset: usize| {
        let bytes = fatbin.get(offset..offset.checked_add(4)?)?;
        Some(u32::from_le_bytes(bytes.try_into().ok()?) as usize)
    };
    let header_size = read_u16(6)? as usize;
    if header_size != 16 {
        return None;
    }
    let end = header_size.checked_add(read_u32(8)?)?;
    if end > fatbin.len() || read_u32(12)? != 0 {
        return None;
    }
    let mut offset = header_size;
    while offset < end {
        let kind = read_u16(offset)?;
        let file_header_size = read_u32(offset + 4)?;
        let payload_size = read_u32(offset + 8)?;
        if kind == KIND_PTX {
            return Some(true);
        }
        if file_header_size == 0 {
            return None;
        }
        offset = offset
            .checked_add(file_header_size)?
            .checked_add(payload_size)?;
    }
    Some(false)
}

fn find_all<'a>(content: &'a [u8], pattern: &'a [u8]) -> impl Iterator<Item = usize> + 'a {
    content
        .windows(pattern.len())
        .enumerate()
        .filter(move |(_, window)| window[0] == pattern[0] && *window == pattern)
        .map(|(offset, _)| offset)
}

// We don't use GetFileVersionInfo because it's in version.dll, which is
// commonly replaced by mods and we don't want to be the one that loads it
fn file_version(content: &[u8]) -> Option<(u16, u16, u16)> {
    // VS_FIXEDFILEINFO: dwSignature, dwStrucVersion, dwFileVersionMS, dwFileVersionLS
    const SIGNATURE: [u8; 8] = [0xBD, 0x04, 0xEF, 0xFE, 0x00, 0x00, 0x01, 0x00];
    let offset = find_all(content, &SIGNATURE).next()?;
    let version = content.get(offset + 8..offset + 16)?;
    let read_u16 = |offset: usize| u16::from_le_bytes([version[offset], version[offset + 1]]);
    Some((read_u16(2), read_u16(0), read_u16(6)))
}

// We look at the memory and not at the file, because the file might be packed
unsafe fn find_in_main_module(guids: &[String]) -> Vec<String> {
    let mut result = Vec::new();
    let base = GetModuleHandleW(ptr::null());
    let mut address = base.cast::<u8>().cast_const();
    loop {
        let mut info = mem::zeroed::<MEMORY_BASIC_INFORMATION>();
        if VirtualQuery(address.cast(), &mut info, mem::size_of_val(&info)) == 0
            || info.AllocationBase != base
        {
            return result;
        }
        if info.State == MEM_COMMIT && info.Protect & (PAGE_NOACCESS | PAGE_GUARD) == 0 {
            let region = slice::from_raw_parts(info.BaseAddress.cast::<u8>(), info.RegionSize);
            find_guids(region, guids, &mut result);
        }
        address = info.BaseAddress.cast::<u8>().wrapping_add(info.RegionSize);
    }
}

fn find_guids(content: &[u8], guids: &[String], result: &mut Vec<String>) {
    for candidate in content.windows(GUID_LEN) {
        if [8, 13, 18, 23].iter().any(|i| candidate[*i] != b'-') {
            continue;
        }
        if let Some(guid) = guids
            .iter()
            .find(|guid| guid.as_bytes().eq_ignore_ascii_case(candidate))
        {
            if !result.contains(guid) {
                result.push(guid.clone());
            }
        }
    }
}

fn read_registry_string(key: &str, value: &str) -> Option<OsString> {
    let key = to_wide(key);
    let value = to_wide(value);
    let mut buffer = [0u16; 1024];
    let mut size = mem::size_of_val(&buffer) as u32;
    let error = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            key.as_ptr(),
            value.as_ptr(),
            RRF_RT_REG_SZ,
            ptr::null_mut(),
            buffer.as_mut_ptr().cast(),
            &mut size,
        )
    };
    if error != NO_ERROR {
        return None;
    }
    let len = buffer.iter().position(|c| *c == 0)?;
    Some(OsString::from_wide(&buffer[..len]))
}

fn registry_subkeys(key: &str) -> Vec<String> {
    let mut result = Vec::new();
    let mut handle: HKEY = ptr::null_mut();
    let key = to_wide(key);
    if unsafe { RegOpenKeyExW(HKEY_LOCAL_MACHINE, key.as_ptr(), 0, KEY_READ, &mut handle) }
        != NO_ERROR
    {
        return result;
    }
    for index in 0.. {
        let mut buffer = [0u16; 256];
        let mut len = buffer.len() as u32;
        let error = unsafe {
            RegEnumKeyExW(
                handle,
                index,
                buffer.as_mut_ptr(),
                &mut len,
                ptr::null(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            )
        };
        if error != NO_ERROR {
            break;
        }
        result.push(String::from_utf16_lossy(&buffer[..len as usize]));
    }
    unsafe { RegCloseKey(handle) };
    result
}

fn to_wide(text: impl AsRef<std::ffi::OsStr>) -> Vec<u16> {
    text.as_ref().encode_wide().chain(Some(0)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    // (kind, size of the file header, payload)
    fn fatbin(files: &[(u16, u32, &[u8])]) -> Vec<u8> {
        let mut body = Vec::new();
        for (kind, header_size, payload) in files {
            let start = body.len();
            body.extend(kind.to_le_bytes());
            body.extend(0x100u16.to_le_bytes());
            body.extend(header_size.to_le_bytes());
            body.extend((payload.len() as u32).to_le_bytes());
            body.resize(start + *header_size as usize, 0);
            body.extend(*payload);
        }
        let mut result = 0xBA55ED50u32.to_le_bytes().to_vec();
        result.extend(1u16.to_le_bytes());
        result.extend(16u16.to_le_bytes());
        result.extend((body.len() as u64).to_le_bytes());
        result.extend(body);
        result
    }

    fn dll(parts: &[&[u8]]) -> Vec<u8> {
        let mut result = b"MZ some code ".to_vec();
        for part in parts {
            result.extend(*part);
            result.extend([0; 7]);
        }
        result
    }

    #[test]
    fn machine_code_only_is_outdated() {
        let fatbin = fatbin(&[(2, 64, b"\x7fELF sm_20"), (2, 72, b"\x7fELF sm_30")]);
        assert!(has_only_outdated_gpu_code(&dll(&[&fatbin])));
    }

    #[test]
    fn ptx_is_not_outdated() {
        let old = fatbin(&[(2, 64, b"\x7fELF sm_20")]);
        let new = fatbin(&[(2, 64, b"\x7fELF sm_30"), (1, 64, b"compressed")]);
        assert!(!has_only_outdated_gpu_code(&dll(&[&old, &new])));
    }

    #[test]
    fn no_gpu_code_is_not_outdated() {
        assert!(!has_only_outdated_gpu_code(&dll(&[])));
        assert!(!has_only_outdated_gpu_code(b""));
    }

    #[test]
    fn code_without_fatbin() {
        assert!(has_only_outdated_gpu_code(&dll(&[b".nv.info._Z3foov"])));
        assert!(has_only_outdated_gpu_code(&dll(&[b"architecture {sm_10}"])));
        assert!(!has_only_outdated_gpu_code(&dll(&[
            b"architecture {sm_10}",
            b"\t.version 1.4\n\t.target sm_10\n"
        ])));
    }

    #[test]
    fn malformed_fatbins_are_ignored() {
        let valid = fatbin(&[(2, 64, b"\x7fELF sm_20")]);
        for len in 0..valid.len() {
            assert!(!has_only_outdated_gpu_code(&valid[..len]));
        }
        let zero_sized_file = [&fatbin(&[])[..8], &[64, 0, 0, 0, 0, 0, 0, 0], &[0; 64]].concat();
        assert_eq!(fatbin_has_ptx(&zero_sized_file), None);
    }

    #[test]
    fn reads_file_version() {
        // 2, 8, 3, 46
        let version = [2u32 << 16 | 8, 3 << 16 | 46]
            .map(u32::to_le_bytes)
            .concat();
        let info = [&0xFEEF04BDu32.to_le_bytes()[..], &[0, 0, 1, 0], &version].concat();
        assert_eq!(file_version(&dll(&[&info])), Some((2, 8, 3)));
        assert_eq!(file_version(&dll(&[])), None);
        assert_eq!(file_version(&info[..12]), None);
    }

    #[test]
    fn finds_known_guids() {
        let known = [
            "26097F37-C68B-4fc0-AA37-6FE164B5308A".to_string(),
            "B1BD90FB-BC49-428a-8FF1-549B931E903E".to_string(),
        ];
        let content = b"00000000-0000-0000-0000-000000000000\0\
            b1bd90fb-bc49-428A-8ff1-549b931e903e\0B1BD90FB-BC49-428a-8FF1-549B931E903E";
        let mut result = Vec::new();
        find_guids(content, &known, &mut result);
        assert_eq!(result, &known[1..]);
    }

    #[test]
    fn recognizes_physx_dlls() {
        for name in [
            "PhysXCore.dll",
            "physxcore",
            r"C:\Game\Binaries\Win32\PHYSXCORE.DLL",
            "APEX_ClothingGPUCHECKED_x86.dll",
            "PhysX3Gpu_x64.dll",
        ] {
            assert!(is_physx_dll(Path::new(name)), "{name}");
        }
        for name in ["nvcuda.dll", r"C:\PhysX\game.dll", "PhysXCore.exe", ""] {
            assert!(!is_physx_dll(Path::new(name)), "{name}");
        }
    }
}
