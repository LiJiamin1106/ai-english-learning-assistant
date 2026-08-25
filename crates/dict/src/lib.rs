//! 词典模块：StarDict 解析 + 内存有序索引。
//!
//! 有序索引 + 二分查找是 B+ 树的内存等价物：O(log n) 精确查询 + 前缀范围扫描。
//! 前缀联想也走范围扫描，因此暂不引入 Trie（43 万词量级下 Trie 内存开销大、
//! 纯前缀查询无收益）；Trie 留给以后的模糊 / 拼写纠错。

pub mod stardict;

use std::path::Path;

use domain::WordEntry;
use stardict::IndexEntry;

pub struct Dictionary {
    entries: Vec<IndexEntry>,
    raw: Vec<u8>,
}

impl Dictionary {
    /// 从目录加载词典（自动寻找 `.idx` 与 `.dict.dz`）。
    pub fn load(dir: &Path) -> anyhow::Result<Self> {
        let idx_path = std::fs::read_dir(dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .find(|p| p.extension().and_then(|s| s.to_str()) == Some("idx"))
            .ok_or_else(|| anyhow::anyhow!("目录 {:?} 中找不到 .idx 文件", dir))?;

        let dict_path = idx_path.with_extension("dict.dz");
        if !dict_path.exists() {
            anyhow::bail!("找不到词典数据文件 {:?}", dict_path);
        }

        let mut entries = stardict::parse_idx(&idx_path)?;
        // 朗道词典的 .idx 是「大小写不敏感」排序而非字节序，直接字节序二分查找会漏词
        // （例如 apple 会因周围混有 APP/Appalachian 等大小写条目而错位）。
        // 这里重排成字节序；offset/size 随词条一起移动，不受影响。
        entries.sort_unstable_by(|a, b| a.word.cmp(&b.word));

        let raw = stardict::decompress_dict(&dict_path)?;
        anyhow::ensure!(!entries.is_empty(), "索引为空");

        Ok(Dictionary { entries, raw })
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// 精确查词，带大小写回退（exact → 全小写 → 首字母大写）。
    pub fn lookup(&self, word: &str) -> Option<WordEntry> {
        let w = word.trim();
        if w.is_empty() {
            return None;
        }
        if let Some(e) = self.lookup_exact(w) {
            return Some(e);
        }
        let lower = w.to_lowercase();
        if lower != w {
            if let Some(e) = self.lookup_exact(&lower) {
                return Some(e);
            }
        }
        let mut chars = w.chars();
        if let Some(c) = chars.next() {
            let cap = c.to_uppercase().collect::<String>() + chars.as_str();
            if cap != w {
                if let Some(e) = self.lookup_exact(&cap) {
                    return Some(e);
                }
            }
        }
        None
    }

    fn lookup_exact(&self, word: &str) -> Option<WordEntry> {
        let i = self
            .entries
            .binary_search_by(|e| e.word.as_str().cmp(word))
            .ok()?;
        let e = &self.entries[i];
        let start = e.offset as usize;
        let end = (e.offset + e.size) as usize;
        let definition = if end <= self.raw.len() {
            String::from_utf8_lossy(&self.raw[start..end]).into_owned()
        } else {
            String::new()
        };
        Some(WordEntry {
            word: e.word.clone(),
            definition,
        })
    }

    /// 前缀联想：返回以 `prefix` 开头的词（词典有序，前缀连续，用范围扫描）。
    pub fn suggest_prefix(&self, prefix: &str, limit: usize) -> Vec<String> {
        let prefix = prefix.trim();
        if prefix.is_empty() {
            return Vec::new();
        }
        let start = self.entries.partition_point(|e| e.word.as_str() < prefix);
        self.entries[start..]
            .iter()
            .take_while(|e| e.word.starts_with(prefix))
            .take(limit)
            .map(|e| e.word.clone())
            .collect()
    }
}
