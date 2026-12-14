//! On-disk layout of a capture directory.
//!
//! ```text
//! capture.json               CaptureInfo
//! modules/<hash>.ptx         PTX text of every module that had a captured launch
//! blobs/<hh>/<hash>.lz4      content-addressed memory chunks, LZ4 compressed
//! launches/<seq>_<name>.json Launch, one per captured kernel launch
//! errors.log                 problems the recorder ran into
//! ```
//!
//! Memory is split into fixed-size chunks and stored by content hash. A region
//! that a kernel does not modify costs nothing extra for its "post" snapshot,
//! and memory that stays the same between launches is stored once.

use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

pub const FORMAT_VERSION: u32 = 1;
pub const CHUNK_SIZE: usize = 256 * 1024;

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct CaptureInfo {
    pub version: u32,
    /// Size of a device pointer in the recorded process: 4 or 8
    pub pointer_size: u8,
    pub executable: String,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct Launch {
    pub seq: u64,
    pub kernel: String,
    /// Hash of the PTX module, see `modules/`
    pub module: String,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub shared_mem_bytes: u32,
    /// Packed kernel parameter buffer, hex encoded
    pub args: String,
    /// Places in `args` that hold a device pointer. Computed heuristically when
    /// recording: every pointer-sized word that falls inside a region. Edit
    /// this list by hand if the heuristic picked up a non-pointer.
    pub arg_pointers: Vec<ArgPointer>,
    pub regions: Vec<Region>,
    pub textures: Vec<Texture>,
    /// Raw `CUresult` returned by the recorded launch, 0 is success
    pub result: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct ArgPointer {
    /// Byte offset inside `args`
    pub offset: u32,
    /// `Region::id`
    pub region: u32,
    pub region_offset: u64,
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
pub struct Region {
    pub id: u32,
    pub kind: RegionKind,
    /// Device address in the recorded process
    pub addr: u64,
    pub size: u64,
    /// Chunk hashes of the memory before the launch
    pub pre: Vec<String>,
    /// Chunk hashes of the memory after the launch
    pub post: Vec<String>,
    /// Set if the region could not be read, `pre` and `post` are then unusable
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl Region {
    pub fn contains(&self, addr: u64) -> bool {
        addr >= self.addr && addr - self.addr < self.size
    }

    /// True if the recorded launch changed this region
    pub fn is_output(&self) -> bool {
        self.pre != self.post
    }
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum RegionKind {
    /// Memory from `cuMemAlloc`
    Alloc,
    /// Module global that the application asked for with `cuModuleGetGlobal`
    Global { name: String },
}

#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Default)]
pub struct Texture {
    pub name: String,
    /// Device address the texture reference was bound to
    pub addr: u64,
    pub bytes: u64,
    /// `Region::id` and offset of `addr`, `None` if it is not inside a region
    pub region: Option<u32>,
    pub region_offset: u64,
    pub format: Option<u32>,
    pub components: Option<i32>,
    pub flags: Option<u32>,
    pub filter_mode: Option<u32>,
    /// `(dimension, mode)` pairs
    #[serde(default)]
    pub address_modes: Vec<(i32, u32)>,
}

pub fn chunk_count(size: u64) -> usize {
    size.div_ceil(CHUNK_SIZE as u64) as usize
}

/// Length of chunk `index` in a region of `size` bytes
pub fn chunk_len(size: u64, index: usize) -> usize {
    let start = index as u64 * CHUNK_SIZE as u64;
    (size - start).min(CHUNK_SIZE as u64) as usize
}

pub fn to_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        out.push_str(&format!("{:02x}", b));
    }
    out
}

pub fn from_hex(text: &str) -> Result<Vec<u8>, String> {
    if text.len() % 2 != 0 || !text.is_ascii() {
        return Err("malformed hex string".to_string());
    }
    (0..text.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&text[i..i + 2], 16).map_err(|e| e.to_string()))
        .collect()
}

fn hash(data: &[u8]) -> String {
    format!("{:032x}", twox_hash::XxHash3_128::oneshot(data))
}

const ZERO_PREFIX: &str = "zero:";

/// Reads and writes a capture directory
pub struct Store {
    root: PathBuf,
    known_blobs: HashSet<String>,
    /// Bytes this `Store` has written to disk so far
    bytes_written: u64,
}

impl Store {
    /// Create a new capture directory. Fails if `root` already holds a capture.
    pub fn create(root: &Path, info: &CaptureInfo) -> io::Result<Self> {
        fs::create_dir_all(root.join("modules"))?;
        fs::create_dir_all(root.join("blobs"))?;
        fs::create_dir_all(root.join("launches"))?;
        let info_path = root.join("capture.json");
        let mut file = fs::File::create_new(info_path)?;
        serde_json::to_writer_pretty(&mut file, info).map_err(io::Error::other)?;
        Ok(Store {
            root: root.to_path_buf(),
            known_blobs: HashSet::new(),
            bytes_written: 0,
        })
    }

    pub fn open(root: &Path) -> io::Result<(Self, CaptureInfo)> {
        let text = fs::read_to_string(root.join("capture.json"))?;
        let info: CaptureInfo = serde_json::from_str(&text).map_err(io::Error::other)?;
        if info.version != FORMAT_VERSION {
            return Err(io::Error::other(format!(
                "capture format version {} is not supported, expected {}",
                info.version, FORMAT_VERSION
            )));
        }
        Ok((
            Store {
                root: root.to_path_buf(),
                known_blobs: HashSet::new(),
                bytes_written: 0,
            },
            info,
        ))
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Bytes of blobs and modules this `Store` has written to disk so far
    pub fn bytes_written(&self) -> u64 {
        self.bytes_written
    }

    fn blob_path(&self, hash: &str) -> PathBuf {
        let mut path = self.root.join("blobs");
        path.push(&hash[..2]);
        path.push(format!("{hash}.lz4"));
        path
    }

    pub fn put_chunk(&mut self, data: &[u8]) -> io::Result<String> {
        if data.iter().all(|b| *b == 0) {
            return Ok(format!("{ZERO_PREFIX}{}", data.len()));
        }
        let hash = hash(data);
        if self.known_blobs.contains(&hash) {
            return Ok(hash);
        }
        let path = self.blob_path(&hash);
        if !path.exists() {
            fs::create_dir_all(path.parent().unwrap())?;
            // Write to a temporary name first, a crash must not leave a
            // truncated blob behind under its final name
            let temp = path.with_extension("tmp");
            let compressed = lz4_flex::compress_prepend_size(data);
            fs::write(&temp, &compressed)?;
            fs::rename(&temp, &path)?;
            self.bytes_written += compressed.len() as u64;
        }
        self.known_blobs.insert(hash.clone());
        Ok(hash)
    }

    pub fn get_chunk(&self, hash: &str) -> io::Result<Vec<u8>> {
        if let Some(len) = hash.strip_prefix(ZERO_PREFIX) {
            let len = len.parse::<usize>().map_err(io::Error::other)?;
            return Ok(vec![0; len]);
        }
        if hash.len() != 32 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(io::Error::other(format!("malformed chunk hash {hash:?}")));
        }
        let compressed = fs::read(self.blob_path(hash))?;
        lz4_flex::decompress_size_prepended(&compressed).map_err(io::Error::other)
    }

    /// Read a whole region snapshot, `hashes` is `Region::pre` or `Region::post`
    pub fn get_region(&self, size: u64, hashes: &[String]) -> io::Result<Vec<u8>> {
        if hashes.len() != chunk_count(size) {
            return Err(io::Error::other("region has wrong number of chunks"));
        }
        let mut data = Vec::with_capacity(size as usize);
        for (index, hash) in hashes.iter().enumerate() {
            let chunk = self.get_chunk(hash)?;
            if chunk.len() != chunk_len(size, index) {
                return Err(io::Error::other("chunk has wrong length"));
            }
            data.extend_from_slice(&chunk);
        }
        Ok(data)
    }

    pub fn put_module(&mut self, ptx: &[u8]) -> io::Result<String> {
        let hash = hash(ptx);
        let path = self.root.join("modules").join(format!("{hash}.ptx"));
        if !path.exists() {
            fs::write(path, ptx)?;
            self.bytes_written += ptx.len() as u64;
        }
        Ok(hash)
    }

    pub fn get_module(&self, hash: &str) -> io::Result<Vec<u8>> {
        if !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(io::Error::other(format!("malformed module hash {hash:?}")));
        }
        fs::read(self.root.join("modules").join(format!("{hash}.ptx")))
    }

    pub fn put_launch(&mut self, launch: &Launch) -> io::Result<()> {
        let name: String = launch
            .kernel
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .take(80)
            .collect();
        let path = self
            .root
            .join("launches")
            .join(format!("{:06}_{}.json", launch.seq, name));
        let mut file = fs::File::create_new(path)?;
        serde_json::to_writer_pretty(&mut file, launch).map_err(io::Error::other)
    }

    /// All launches in the capture, ordered by sequence number
    pub fn launches(&self) -> io::Result<Vec<Launch>> {
        let mut paths = fs::read_dir(self.root.join("launches"))?
            .map(|entry| entry.map(|e| e.path()))
            .collect::<io::Result<Vec<_>>>()?;
        paths.retain(|p| p.extension().is_some_and(|e| e == "json"));
        paths.sort();
        let mut launches = Vec::with_capacity(paths.len());
        for path in paths {
            let text = fs::read_to_string(&path)?;
            let launch: Launch = serde_json::from_str(&text)
                .map_err(|e| io::Error::other(format!("{}: {e}", path.display())))?;
            launches.push(launch);
        }
        launches.sort_by_key(|l| l.seq);
        Ok(launches)
    }

    pub fn log_error(&self, message: &str) {
        use io::Write;
        if let Ok(mut file) = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.root.join("errors.log"))
        {
            writeln!(file, "{message}").ok();
        }
    }
}
