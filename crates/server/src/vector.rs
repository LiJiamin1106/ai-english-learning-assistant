//! 向量存储（SQLite 存 BLOB + 内存暴力检索）。

use rusqlite::Connection;

/// 向量条目：原始文本 + 512 维向量。
pub struct VectorEntry {
    pub text: String,
    pub vec: Vec<f32>,
}

/// 内存向量存储：`core` 是雅思高频词（全局），`vocab` 是个人词库（按 user 隔离）。
pub struct VectorStore {
    pub core: Vec<VectorEntry>,
    pub vocab: Vec<(String, VectorEntry)>,
}

impl VectorStore {
    pub fn load(conn: &Connection) -> anyhow::Result<Self> {
        let mut core = Vec::new();
        let mut vocab = Vec::new();
        let mut stmt = conn.prepare("SELECT collection, user, text, vec FROM vectors")?;
        let rows = stmt.query_map([], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, Option<String>>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, Vec<u8>>(3)?,
            ))
        })?;
        for r in rows {
            let (collection, user, text, blob) = r?;
            let entry = VectorEntry {
                text,
                vec: blob_to_vec(&blob),
            };
            match collection.as_str() {
                "core" => core.push(entry),
                "vocab" => vocab.push((user.unwrap_or_default(), entry)),
                _ => {}
            }
        }
        Ok(Self { core, vocab })
    }

    /// 语义检索：在雅思高频词里找 top-k。
    pub fn search_core(&self, query: &[f32], k: usize) -> Vec<(f32, String)> {
        let mut scored: Vec<(f32, &str)> = self
            .core
            .iter()
            .map(|e| (cosine(query, &e.vec), e.text.as_str()))
            .collect();
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(k);
        scored.into_iter().map(|(s, t)| (s, t.to_string())).collect()
    }

    /// 个性化检索：在某用户的个人词库里找 top-k。
    pub fn search_vocab(&self, query: &[f32], user: &str, k: usize) -> Vec<(f32, String)> {
        let mut scored: Vec<(f32, &str)> = self
            .vocab
            .iter()
            .filter(|(u, _)| u == user)
            .map(|(_, e)| (cosine(query, &e.vec), e.text.as_str()))
            .collect();
        scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        scored.truncate(k);
        scored.into_iter().map(|(s, t)| (s, t.to_string())).collect()
    }
}

pub fn vec_to_blob(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn blob_to_vec(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// 两个 L2 归一化向量的余弦相似度（等于点积）。
fn cosine(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}
