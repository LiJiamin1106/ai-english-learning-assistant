//! StarDict 格式解析。
//!
//! 目标词典：朗道英汉 / 汉英（StarDict 2.4.2，文件名 `-gb` 但实测释义为 UTF-8）。
//! 格式：
//! - `.idx`：按字节序排序的 `word(UTF-8, NUL 结尾) + u32 大端 offset + u32 大端 size`
//! - `.dict.dz`：dictzip（gzip 变体），解压后是原始词典字节，`offset/size` 指向其中

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

/// 索引条目。
#[derive(Debug, Clone)]
pub struct IndexEntry {
    pub word: String,
    pub offset: u32,
    pub size: u32,
}

/// 解析 `.idx` 文件，返回按字节序排好的索引条目。
pub fn parse_idx(path: &Path) -> std::io::Result<Vec<IndexEntry>> {
    let data = std::fs::read(path)?;
    let mut entries = Vec::with_capacity(500_000);
    let mut pos = 0usize;
    while pos < data.len() {
        let Some(rel) = data[pos..].iter().position(|&b| b == 0) else {
            break;
        };
        let nul = pos + rel;
        if nul + 9 > data.len() {
            break;
        }
        let word = String::from_utf8_lossy(&data[pos..nul]).into_owned();
        let offset = u32::from_be_bytes([data[nul + 1], data[nul + 2], data[nul + 3], data[nul + 4]]);
        let size = u32::from_be_bytes([data[nul + 5], data[nul + 6], data[nul + 7], data[nul + 8]]);
        entries.push(IndexEntry { word, offset, size });
        pos = nul + 9;
    }
    Ok(entries)
}

/// 解压 `.dict.dz`（dictzip，gzip 兼容），返回原始词典字节。
pub fn decompress_dict(path: &Path) -> std::io::Result<Vec<u8>> {
    let file = File::open(path)?;
    let mut gz = flate2::read::GzDecoder::new(BufReader::new(file));
    let mut raw = Vec::new();
    gz.read_to_end(&mut raw)?;
    Ok(raw)
}
