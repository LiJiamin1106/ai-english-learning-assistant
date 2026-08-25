//! FSRS 复习排程（间隔重复）。

use axum::{
    extract::{Query, State},
    http::StatusCode,
    response::IntoResponse,
    Json,
};
use fsrs::{FSRS, MemoryState};
use serde::Deserialize;

use crate::db::now_unix;
use crate::AppState;

#[derive(Deserialize)]
pub struct ReviewParams {
    user: String,
}

/// GET /review?user=X：返回该用户到期的词（新词或 due <= now）。
pub async fn review_queue(
    State(st): State<AppState>,
    Query(p): Query<ReviewParams>,
) -> impl IntoResponse {
    let db = st.db.clone();
    let now = now_unix();
    let result = tokio::task::spawn_blocking(move || -> anyhow::Result<Vec<serde_json::Value>> {
        let conn = db.lock().unwrap();
        let mut stmt = conn.prepare(
            "SELECT id, word, definition, source FROM vocab
             WHERE user = ?1 AND (due IS NULL OR due <= ?2) ORDER BY id LIMIT 20",
        )?;
        let rows = stmt
            .query_map(rusqlite::params![p.user, now], |row| {
                Ok(serde_json::json!({
                    "id": row.get::<_, i64>(0)?,
                    "word": row.get::<_, String>(1)?,
                    "definition": row.get::<_, String>(2)?,
                    "source": row.get::<_, String>(3)?,
                }))
            })?
            .collect::<Result<Vec<_>, _>>()?;
        Ok(rows)
    })
    .await;

    match result {
        Ok(Ok(rows)) => Json(rows).into_response(),
        Ok(Err(e)) => err_response(e.to_string()),
        Err(e) => err_response(e.to_string()),
    }
}

#[derive(Deserialize)]
pub struct ReviewRequest {
    id: i64,
    rating: String,
}

/// POST /review：提交复习评级（again/hard/good/easy），FSRS 计算下次复习时间。
pub async fn submit_review(
    State(st): State<AppState>,
    Json(req): Json<ReviewRequest>,
) -> impl IntoResponse {
    let db = st.db.clone();
    let result = tokio::task::spawn_blocking(move || -> anyhow::Result<i64> {
        let conn = db.lock().unwrap();
        let (stability, difficulty, last_review, reps, lapses): (
            Option<f32>,
            Option<f32>,
            Option<i64>,
            i64,
            i64,
        ) = conn.query_row(
            "SELECT stability, difficulty, last_review, reps, lapses FROM vocab WHERE id = ?1",
            [req.id],
            |row| {
                Ok((
                    row.get(0)?,
                    row.get(1)?,
                    row.get(2)?,
                    row.get(3)?,
                    row.get(4)?,
                ))
            },
        )?;

        let fsrs = FSRS::default();
        let previous_state = match (stability, difficulty) {
            (Some(s), Some(d)) => Some(MemoryState {
                stability: s,
                difficulty: d,
            }),
            _ => None,
        };
        let days_elapsed = match last_review {
            Some(lr) => ((now_unix() - lr).max(0) / 86400) as u32,
            None => 0,
        };
        let next_states = fsrs.next_states(previous_state, 0.9f32, days_elapsed)?;
        let chosen = match req.rating.as_str() {
            "again" => next_states.again,
            "hard" => next_states.hard,
            "easy" => next_states.easy,
            _ => next_states.good,
        };

        let interval_days = chosen.interval.round().max(1.0) as i64;
        let now = now_unix();
        let new_due = now + interval_days * 86400;
        let new_reps = reps + 1;
        let new_lapses = if req.rating == "again" { lapses + 1 } else { lapses };

        conn.execute(
            "UPDATE vocab SET stability = ?1, difficulty = ?2, due = ?3, last_review = ?4, reps = ?5, lapses = ?6 WHERE id = ?7",
            rusqlite::params![
                chosen.memory.stability,
                chosen.memory.difficulty,
                new_due,
                now,
                new_reps,
                new_lapses,
                req.id
            ],
        )?;
        Ok(new_due)
    })
    .await;

    match result {
        Ok(Ok(due)) => Json(serde_json::json!({ "ok": true, "due": due })).into_response(),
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
