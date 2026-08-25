//! 个人词库：收藏（快照释义 + embedding）、列表、删除。

use axum::{
    extract::{Path, Query, State},
    http::StatusCode,
    response::IntoResponse,
    Json,
};
use serde::Deserialize;

use crate::db::now_unix;
use crate::vector::{vec_to_blob, VectorEntry};
use crate::AppState;

#[derive(Deserialize)]
pub struct AddVocabRequest {
    user: String,
    word: String,
    definition: String,
    source: String,
}

/// POST /vocab：收藏一个词到个人词库（快照释义，昵称区分，重复词幂等）。
pub async fn add_vocab(
    State(st): State<AppState>,
    Json(req): Json<AddVocabRequest>,
) -> impl IntoResponse {
    let db = st.db.clone();
    let embedder = st.embedder.clone();
    let vectors = st.vectors.clone();
    let result = tokio::task::spawn_blocking(move || -> anyhow::Result<()> {
        let user = req.user;
        let word = req.word;
        let definition = req.definition;
        let source = req.source;

        let conn = db.lock().unwrap();
        conn.execute(
            "INSERT OR IGNORE INTO vocab (user, word, definition, source, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            rusqlite::params![user, word, definition, source, now_unix()],
        )?;

        // embedding 写入向量（供个性化检索）。
        let text = format!("{word} {definition}");
        let vec = embedder.embed(&text)?;
        conn.execute(
            "INSERT OR IGNORE INTO vectors (collection, user, text, vec) VALUES ('vocab', ?1, ?2, ?3)",
            rusqlite::params![user, text, vec_to_blob(&vec)],
        )?;
        vectors
            .write()
            .unwrap()
            .vocab
            .push((user, VectorEntry { text, vec }));
        Ok(())
    })
    .await;

    match result {
        Ok(Ok(())) => Json(serde_json::json!({ "ok": true })).into_response(),
        Ok(Err(e)) => err_response(e.to_string()),
        Err(e) => err_response(e.to_string()),
    }
}

#[derive(Deserialize)]
pub struct ListVocabParams {
    user: String,
}

/// GET /vocab?user=X：列出某用户的个人词库。
pub async fn list_vocab(
    State(st): State<AppState>,
    Query(p): Query<ListVocabParams>,
) -> impl IntoResponse {
    let db = st.db.clone();
    let result = tokio::task::spawn_blocking(move || -> anyhow::Result<Vec<domain::VocabItem>> {
        let conn = db.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT id, word, definition, source, created_at FROM vocab
             WHERE user = ?1 ORDER BY created_at DESC, id DESC",
        )?;
        let items = stmt
            .query_map([p.user], |row| {
                Ok(domain::VocabItem {
                    id: row.get(0)?,
                    word: row.get(1)?,
                    definition: row.get(2)?,
                    source: row.get(3)?,
                    created_at: row.get(4)?,
                })
            })?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(items)
    })
    .await;

    match result {
        Ok(Ok(items)) => Json(items).into_response(),
        Ok(Err(e)) => err_response(e.to_string()),
        Err(e) => err_response(e.to_string()),
    }
}

/// DELETE /vocab/:id：删除个人词库中的一条。
pub async fn delete_vocab(
    State(st): State<AppState>,
    Path(id): Path<i64>,
) -> impl IntoResponse {
    let db = st.db.clone();
    let result = tokio::task::spawn_blocking(move || -> anyhow::Result<()> {
        let conn = db.lock().unwrap();
        conn.execute("DELETE FROM vocab WHERE id = ?1", [id])?;
        Ok(())
    })
    .await;

    match result {
        Ok(Ok(())) => Json(serde_json::json!({ "ok": true })).into_response(),
        Ok(Err(e)) => err_response(e.to_string()),
        Err(e) => err_response(e.to_string()),
    }
}

fn err_response(msg: String) -> axum::response::Response {
    (
        StatusCode::INTERNAL_SERVER_ERROR,
        Json(serde_json::json!({ "error": msg })),
    )
        .into_response()
}
