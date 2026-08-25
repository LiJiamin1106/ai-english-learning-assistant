//! 数据库：SQLite 初始化 + 建表 + 迁移。

use rusqlite::Connection;

/// 打开/创建数据库并建表（vocab / chat_history / vectors）。
pub fn init_db(path: &str) -> anyhow::Result<Connection> {
    let conn = Connection::open(path)?;
    conn.execute(
        "CREATE TABLE IF NOT EXISTS vocab (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user TEXT NOT NULL,
            word TEXT NOT NULL,
            definition TEXT NOT NULL,
            source TEXT NOT NULL,
            created_at INTEGER NOT NULL,
            stability REAL,
            difficulty REAL,
            due INTEGER,
            last_review INTEGER,
            reps INTEGER NOT NULL DEFAULT 0,
            lapses INTEGER NOT NULL DEFAULT 0,
            UNIQUE(user, word)
        )",
        [],
    )?;
    // 迁移旧库：补 FSRS 字段（字段已存在则忽略）。
    for (col, ty) in [
        ("stability", "REAL"),
        ("difficulty", "REAL"),
        ("due", "INTEGER"),
        ("last_review", "INTEGER"),
        ("reps", "INTEGER NOT NULL DEFAULT 0"),
        ("lapses", "INTEGER NOT NULL DEFAULT 0"),
    ] {
        let _ = conn.execute(&format!("ALTER TABLE vocab ADD COLUMN {col} {ty}"), []);
    }
    conn.execute(
        "CREATE TABLE IF NOT EXISTS chat_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at INTEGER NOT NULL
        )",
        [],
    )?;
    conn.execute(
        "CREATE TABLE IF NOT EXISTS vectors (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            collection TEXT NOT NULL,
            user TEXT,
            text TEXT NOT NULL,
            vec BLOB NOT NULL
        )",
        [],
    )?;
    Ok(conn)
}

/// 当前 Unix 时间戳（秒）。
pub fn now_unix() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}
