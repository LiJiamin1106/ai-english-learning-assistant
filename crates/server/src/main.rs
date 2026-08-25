//! axum 服务：词典查词 + AI 助教（SSE 流式生成）。

mod chat;
mod db;
mod dict_api;
mod review;
mod vector;
mod vocab;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use axum::{
    extract::State,
    http::StatusCode,
    response::IntoResponse,
    routing::{delete, get, post},
    Router,
};
use rusqlite::Connection;
use tower_http::services::ServeDir;

use dict::Dictionary;
use ml::{ChatModel, Embedder};

use chat::{chat, chat_history, delete_history, save_history, GenRequest};
use db::init_db;
use dict_api::{lookup, suggest};
use review::{review_queue, submit_review};
use vector::VectorStore;
use vocab::{add_vocab, delete_vocab, list_vocab};

#[derive(Clone)]
pub struct AppState {
    pub ec: Arc<Dictionary>,
    pub ce: Arc<Dictionary>,
    pub gen_tx: tokio::sync::mpsc::Sender<GenRequest>,
    pub ready: Arc<AtomicBool>,
    pub db: Arc<Mutex<Connection>>,
    pub embedder: Arc<Embedder>,
    pub vectors: Arc<RwLock<VectorStore>>,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let ec_dir =
        std::env::var("EC_DIR").unwrap_or_else(|_| "stardict-langdao-ec-gb-2.4.2".to_string());
    let ce_dir =
        std::env::var("CE_DIR").unwrap_or_else(|_| "stardict-langdao-ce-gb-2.4.2".to_string());
    let ec = Arc::new(Dictionary::load(std::path::Path::new(&ec_dir))?);
    let ce = Arc::new(Dictionary::load(std::path::Path::new(&ce_dir))?);
    println!(
        "词典加载完成：英汉 {} 词条，汉英 {} 词条",
        ec.len(),
        ce.len()
    );

    let model_dir = std::env::var("MODEL_DIR")
        .unwrap_or_else(|_| "models/qwen2.5-1.5b-merged".to_string());

    // 生成线程：模型加载 + 推理固定在同一线程，避免 CUDA context 跨线程失效
    // （spawn_blocking 线程池偶发复用到未初始化 CUDA 的新线程，报 invalid device context）。
    let (gen_tx, mut gen_rx) = tokio::sync::mpsc::channel::<GenRequest>(8);
    let ready = Arc::new(AtomicBool::new(false));
    let ready_flag = ready.clone();

    // 个人词库 SQLite 存储（昵称区分 + 释义快照）。
    let db_path = std::env::var("VOCAB_DB").unwrap_or_else(|_| "vocab.db".to_string());
    let db = Arc::new(Mutex::new(init_db(&db_path)?));
    let gen_db = db.clone();

    // embedding 模型（BGE，CPU 跑，不抢 GPU 显存）。
    let embedder_dir =
        std::env::var("EMBEDDER_DIR").unwrap_or_else(|_| "models/bge-small-zh-v1.5".to_string());
    let embedder = Arc::new(Embedder::load(std::path::Path::new(&embedder_dir))?);
    println!("embedding 模型加载完成");

    // 检查雅思高频词索引（vectors 表，由 scripts/build_index.py 预建）。
    {
        let conn = db.lock().unwrap();
        let core_count: i64 = conn.query_row(
            "SELECT COUNT(*) FROM vectors WHERE collection = 'core'",
            [],
            |r| r.get(0),
        )?;
        if core_count == 0 {
            eprintln!(
                "警告：vectors 表没有核心词索引，语义检索将退化为空。请先运行 `python scripts/build_index.py` 建索引。"
            );
        }
    }

    // 向量加载到内存。
    let vectors = Arc::new(RwLock::new(VectorStore::load(&db.lock().unwrap())?));
    println!(
        "向量加载完成：core {} 条，vocab {} 条",
        vectors.read().unwrap().core.len(),
        vectors.read().unwrap().vocab.len()
    );

    std::thread::spawn(move || {
        println!("加载模型 {model_dir}（可能需要十几秒）...");
        let mut model = match ChatModel::load(std::path::Path::new(&model_dir)) {
            Ok(m) => m,
            Err(e) => {
                eprintln!("[gen] 模型加载失败: {e}");
                return;
            }
        };
        println!("模型加载完成（生成线程）");
        ready_flag.store(true, Ordering::SeqCst);
        while let Some(req) = gen_rx.blocking_recv() {
            let resp_tx = req.resp_tx;
            let result = model.chat_stream(
                &req.system,
                &req.history,
                &req.user,
                req.max_new_tokens,
                |delta| {
                    // 返回 false（客户端断开）时 chat_stream 提前终止。
                    resp_tx.blocking_send(delta.to_string()).is_ok()
                },
            );
            match result {
                Ok(full) => {
                    if let Err(e) = save_history(&gen_db, &req.nickname, &req.user, &full) {
                        eprintln!("[gen] 保存历史失败: {e}");
                    }
                }
                Err(e) => eprintln!("[gen] 生成错误: {e}"),
            }
            // resp_tx 在此 drop，客户端收到 SSE EOF。
        }
    });

    let app = Router::new()
        .route("/health", get(health))
        .route("/lookup", get(lookup))
        .route("/suggest", get(suggest))
        .route("/chat", post(chat))
        .route("/vocab", post(add_vocab).get(list_vocab))
        .route("/vocab/:id", delete(delete_vocab))
        .route("/chat/history", get(chat_history).delete(delete_history))
        .route("/review", get(review_queue).post(submit_review))
        .fallback_service(ServeDir::new(static_dir()))
        .with_state(AppState {
            ec,
            ce,
            gen_tx,
            ready,
            db,
            embedder,
            vectors,
        });

    let addr = "0.0.0.0:3000";
    println!("服务启动: http://{addr}");
    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app).await?;
    Ok(())
}

/// 静态前端目录：crates/server/static（基于 CARGO_MANIFEST_DIR，与运行目录无关）。
fn static_dir() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("static")
}

async fn health(State(st): State<AppState>) -> impl IntoResponse {
    if st.ready.load(Ordering::SeqCst) {
        (StatusCode::OK, "ok")
    } else {
        (StatusCode::SERVICE_UNAVAILABLE, "model loading")
    }
}
