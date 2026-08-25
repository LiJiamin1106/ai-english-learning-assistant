//! 领域类型：跨 crate 共享的数据结构。

use serde::{Deserialize, Serialize};

/// 查词返回的词条。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WordEntry {
    pub word: String,
    pub definition: String,
}

/// 个人词库条目：从官方词典「沉淀」下来的释义快照（不引用官方词典，独立存储）。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VocabItem {
    pub id: i64,
    pub word: String,
    pub definition: String,
    /// 来源词典：`ec`（英汉）或 `ce`（汉英）。
    pub source: String,
    /// 收藏时间（Unix 秒）。
    pub created_at: i64,
}

/// 个人词库的复习卡片（FSRS 状态占位）。
///
/// 当前是脚手架占位结构。后续接入 `fsrs` crate（open-spaced-repetition 的
/// Rust 官方实现）做真正的间隔重复排程，替代手写遗忘曲线。
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FsrsCard {
    pub word: String,
    /// 下次复习时间（Unix 秒）。
    pub due: Option<i64>,
    /// 记忆稳定性（FSRS 核心参数）。
    pub stability: f32,
    /// 难度（FSRS 核心参数）。
    pub difficulty: f32,
    /// 复习次数。
    pub reps: u32,
    /// 遗忘次数。
    pub lapses: u32,
}
