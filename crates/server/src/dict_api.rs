//! 词典查词（双向：含中文走汉英，否则走英汉）。

use axum::{
    extract::{Query, State},
    http::StatusCode,
    response::IntoResponse,
    Json,
};
use serde::Deserialize;

use crate::AppState;

#[derive(Deserialize)]
pub struct LookupParams {
    word: String,
}

/// 判断输入是否含 CJK 字符：含中文 → 走汉英，否则走英汉。
fn is_cjk(s: &str) -> bool {
    s.chars().any(|c| ('\u{4e00}'..='\u{9fff}').contains(&c))
}

pub async fn lookup(
    State(st): State<AppState>,
    Query(p): Query<LookupParams>,
) -> impl IntoResponse {
    let entry = if is_cjk(&p.word) {
        st.ce.lookup(&p.word)
    } else {
        st.ec.lookup(&p.word)
    };
    match entry {
        Some(entry) => Json(entry).into_response(),
        None => (
            StatusCode::NOT_FOUND,
            Json(serde_json::json!({ "error": "not found", "word": p.word })),
        )
            .into_response(),
    }
}

#[derive(Deserialize)]
pub struct SuggestParams {
    prefix: String,
}

pub async fn suggest(
    State(st): State<AppState>,
    Query(p): Query<SuggestParams>,
) -> Json<Vec<String>> {
    let words = if is_cjk(&p.prefix) {
        st.ce.suggest_prefix(&p.prefix, 10)
    } else {
        st.ec.suggest_prefix(&p.prefix, 10)
    };
    Json(words)
}
