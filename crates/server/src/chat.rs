//! AI 助教（SSE 流式生成）+ 会话记忆。

use std::convert::Infallible;
use std::sync::Mutex;

use axum::{
    extract::{Query, State},
    http::StatusCode,
    response::{
        sse::{Event, Sse},
        IntoResponse,
    },
    Json,
};
use futures::StreamExt;
use rusqlite::Connection;
use serde::Deserialize;
use tokio_stream::wrappers::ReceiverStream;

use crate::db::now_unix;
use crate::AppState;

pub const DEFAULT_SYSTEM: &str = "你是一名面向国际高中雅思班学生的英语学习助教。学生的雅思水平在 4.0–6.5 分之间。请用中文讲解，内容准确、结构清晰、例句难度适中。讲解辨析和纠错时，要点出中国学生容易犯的错误。";

/// 一次生成请求，含独立的响应 channel。
pub struct GenRequest {
    pub system: String,
    pub history: Vec<(String, String)>,
    pub user: String,
    pub max_new_tokens: usize,
    pub nickname: String,
    pub resp_tx: tokio::sync::mpsc::Sender<String>,
}

#[derive(Deserialize)]
pub struct ChatRequest {
    #[serde(default)]
    system: String,
    #[serde(default)]
    nickname: String,
    user: String,
    #[serde(default = "default_max_tokens")]
    max_new_tokens: usize,
}

fn default_max_tokens() -> usize {
    256
}

/// 保存一轮对话（用户问题 + 助手回答）到历史。
pub fn save_history(
    db: &Mutex<Connection>,
    user: &str,
    question: &str,
    answer: &str,
) -> anyhow::Result<()> {
    let conn = db.lock().unwrap();
    let now = now_unix();
    conn.execute(
        "INSERT INTO chat_history (user, role, content, created_at) VALUES (?1, 'user', ?2, ?3)",
        rusqlite::params![user, question, now],
    )?;
    conn.execute(
        "INSERT INTO chat_history (user, role, content, created_at) VALUES (?1, 'assistant', ?2, ?3)",
        rusqlite::params![user, answer, now],
    )?;
    Ok(())
}

/// 拼 prompt 的历史窗口：最近 6 轮 + 累计 ≤1500 token（先到哪个算哪个）。
const HISTORY_MAX_ROUNDS: usize = 6;
const HISTORY_MAX_TOKENS: usize = 1500;

/// 粗略估算文本 token 数（server 端无 tokenizer，按字节数/3 折中：中文 3 字节≈1 token）。
fn estimate_tokens(s: &str) -> usize {
    s.len() / 3 + 1
}

/// 拼 prompt 用的上下文历史：最近 6 轮，累计 token 不超过上限，按时间正序返回。
fn load_context_history(
    db: &Mutex<Connection>,
    user: &str,
) -> anyhow::Result<Vec<(String, String)>> {
    let conn = db.lock().unwrap();
    let mut stmt = conn.prepare(
        "SELECT role, content FROM chat_history WHERE user = ?1 ORDER BY created_at DESC, id DESC LIMIT ?2",
    )?;
    let rows = stmt
        .query_map(
            rusqlite::params![user, (HISTORY_MAX_ROUNDS * 2) as i64],
            |row| Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?)),
        )?
        .collect::<Result<Vec<_>, _>>()?;
    // rows 时间倒序（最新在前），从最新往回累计 token。
    let mut selected = Vec::new();
    let mut total = 0usize;
    for (role, content) in &rows {
        let t = estimate_tokens(content);
        if total + t > HISTORY_MAX_TOKENS && !selected.is_empty() {
            break;
        }
        total += t;
        selected.push((role.clone(), content.clone()));
    }
    selected.reverse(); // 转时间正序
    Ok(selected)
}

/// 读取端点用的全量历史（最多 200 条，按时间正序返回）。
fn load_all_history(
    db: &Mutex<Connection>,
    user: &str,
) -> anyhow::Result<Vec<(String, String)>> {
    let conn = db.lock().unwrap();
    let mut stmt = conn.prepare(
        "SELECT role, content FROM chat_history WHERE user = ?1 ORDER BY created_at DESC, id DESC LIMIT 200",
    )?;
    let mut rows = stmt
        .query_map([user], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
        })?
        .collect::<Result<Vec<_>, _>>()?;
    rows.reverse();
    Ok(rows)
}

#[derive(Deserialize)]
pub struct HistoryParams {
    user: String,
}

/// GET /chat/history?user=X：读取某用户的会话历史（全量，最多 200 条）。
pub async fn chat_history(
    State(st): State<AppState>,
    Query(p): Query<HistoryParams>,
) -> impl IntoResponse {
    let db = st.db.clone();
    let result = tokio::task::spawn_blocking(move || load_all_history(&db, &p.user))
        .await
        .map_err(|e| anyhow::anyhow!("join error: {e}"))
        .and_then(|r| r);

    match result {
        Ok(rows) => Json(
            rows.iter()
                .map(|(r, c)| serde_json::json!({ "role": r, "content": c }))
                .collect::<Vec<_>>(),
        )
        .into_response(),
        Err(e) => err_response(e.to_string()),
    }
}

/// DELETE /chat/history?user=X：清空某用户的会话历史。
pub async fn delete_history(
    State(st): State<AppState>,
    Query(p): Query<HistoryParams>,
) -> impl IntoResponse {
    let db = st.db.clone();
    let result = tokio::task::spawn_blocking(move || -> anyhow::Result<()> {
        let conn = db.lock().unwrap();
        conn.execute("DELETE FROM chat_history WHERE user = ?1", [&p.user])?;
        Ok(())
    })
    .await;

    match result {
        Ok(Ok(())) => Json(serde_json::json!({ "ok": true })).into_response(),
        Ok(Err(e)) => err_response(e.to_string()),
        Err(e) => err_response(e.to_string()),
    }
}

/// POST /chat：SSE 流式返回助教回复（每个 token 一条 data 事件）。
pub async fn chat(
    State(st): State<AppState>,
    Json(req): Json<ChatRequest>,
) -> Sse<impl futures::Stream<Item = Result<Event, Infallible>> + Send> {
    let (resp_tx, resp_rx) = tokio::sync::mpsc::channel::<String>(64);
    let nickname = req.nickname.clone();

    // RAG 检索：语义检索（雅思高频词）+ 个性化（个人词库）。
    let embedder = st.embedder.clone();
    let vectors = st.vectors.clone();
    let query = req.user.clone();
    let vocab_nickname = nickname.clone();
    let (core_hits, vocab_hits) = tokio::task::spawn_blocking(move || {
        let qv = embedder.embed(&query)?;
        let vs = vectors.read().unwrap();
        let core = vs.search_core(&qv, 5);
        let vocab = vs.search_vocab(&qv, &vocab_nickname, 3);
        Ok::<_, anyhow::Error>((core, vocab))
    })
    .await
    .map_err(|e| anyhow::anyhow!("join error: {e}"))
    .and_then(|r| r)
    .unwrap_or_default();

    // 把检索资料拼进 system，作为模型讲解的参考。
    let mut system = if req.system.trim().is_empty() {
        DEFAULT_SYSTEM.to_string()
    } else {
        req.system
    };
    if !core_hits.is_empty() || !vocab_hits.is_empty() {
        system.push_str("\n\n参考以下词典资料来讲解（不要逐字照抄）：");
        for (_, text) in &core_hits {
            system.push_str(&format!("\n- {text}"));
        }
        for (_, text) in &vocab_hits {
            system.push_str(&format!("\n- [用户词库] {text}"));
        }
    }

    let db = st.db.clone();
    let history = tokio::task::spawn_blocking(move || load_context_history(&db, &nickname))
        .await
        .map_err(|e| anyhow::anyhow!("join error: {e}"))
        .and_then(|r| r)
        .unwrap_or_default();

    let gen_req = GenRequest {
        system,
        history,
        user: req.user,
        max_new_tokens: req.max_new_tokens,
        nickname: req.nickname,
        resp_tx,
    };
    if let Err(e) = st.gen_tx.send(gen_req).await {
        eprintln!("[chat] 发送生成请求失败: {e}");
    }

    let stream = ReceiverStream::new(resp_rx).map(|delta| Ok(Event::default().data(delta)));
    Sse::new(stream)
}

fn err_response(msg: String) -> axum::response::Response {
    (
        StatusCode::INTERNAL_SERVER_ERROR,
        Json(serde_json::json!({ "error": msg })),
    )
        .into_response()
}
