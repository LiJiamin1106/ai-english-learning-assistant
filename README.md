# AI 英语学习助手

本地优先的英语学习助手，走「**查词 → 收藏 → 复习 → 应用**」的个人词库闭环。纯 Rust 后端 + CUDA 本地推理，无任何云端依赖，通过 cpolar 内网穿透在任何设备访问。

## 功能特性

- **双向词典查词**：StarDict 朗道英汉 / 汉英（43.5 万 + 40.5 万词条），按输入语言自动判断方向，支持前缀联想。
- **AI 助教对话**：Qwen2.5-1.5B（LoRA 微调 7 类雅思助教能力）+ candle CUDA 推理，SSE 流式输出，带 RAG 语义检索。
- **个人词库**：收藏时快照释义存入 SQLite，按昵称隔离，本地持久化。
- **会话记忆**：按昵称保存对话历史，推理时自动拼接最近 6 轮。
- **RAG 检索**：BGE-small-zh embedding + SQLite 向量，语义召回雅思高频词与个人词库。
- **FSRS 复习排程**：间隔重复算法，到期队列 + 四档评级（忘记 / 困难 / 良好 / 简单）。

## 快速开始

### 环境要求

- Windows + NVIDIA GPU（RTX 2070 / sm_75，8GB 显存，实测可跑 1.5B）
- CUDA 13.3 + cuDNN 9
- MSVC 工具链（`stable-x86_64-pc-windows-msvc`，项目级 override）

### 一键启动

双击 `start.bat`：拉起本地 server → 启动 cpolar 隧道 → 打印公网地址并打开浏览器。停止用 `stop.bat`。

首次使用需先配置 cpolar（到 https://www.cpolar.com 注册，后台拿到 authtoken）：

```
cpolar authtoken <你的token>
```

> cpolar 免费版公网地址为随机域名、约 24 小时变一次；每次启动看窗口打印的 `Public:` 行即可，脚本会自动抓最新地址。

### 构建

```
bash scripts/build_msvc.sh
```

脚本会设好 MSVC 的 PATH/LIB/INCLUDE + CUDA 环境后再 `cargo build`。

## 技术架构

Workspace 四个 crate：

| crate | 职责 |
|---|---|
| `domain` | 领域类型（`WordEntry`、`VocabItem`、`FsrsCard`） |
| `dict` | StarDict 解析 + 有序索引（二分查找 + 前缀范围扫描） |
| `ml` | candle 推理（Qwen2.5 生成 / BGE embedding） |
| `server` | axum HTTP 服务 + 内嵌前端 |

- **推理**：candle 0.11 + CUDA，用 **F32**（1.5B 约 6GB 显存；F16 会因 attention score 溢出产生 NaN，暂未上量化）。
- **存储**：词典 = StarDict 文件；个人数据 = SQLite（`vocab.db`）；向量 = SQLite `vectors` 表（BLOB 存 f32，内存暴力余弦 top-k）。
- **前端**：`crates/server/static/index.html` 单文件，无构建步骤。

## 目录结构

```
crates/             workspace 源码（domain / dict / ml / server）
models/             Qwen2.5-1.5B 合并模型（fp16 + LoRA）
data/finetune/      微调数据集（1201 条，7 类雅思助教数据）
scripts/            构建 / 训练 / 建索引脚本
stardict-*/         朗道英汉 / 汉英词典文件
vocab.db            个人词库 + 向量 + 会话历史
start.bat           一键启动
stop.bat            停止
cpolar_url.ps1      从 cpolar 日志提取公网地址
cpolar.exe          cpolar 客户端
```

## API

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 健康检查 |
| GET | `/lookup?word=X` | 查词（自动判断英汉 / 汉英方向） |
| GET | `/suggest?prefix=X` | 前缀联想 |
| POST | `/chat` | AI 对话（SSE 流式，带 `user` 字段） |
| GET | `/chat/history?user=X` | 读取会话历史 |
| DELETE | `/chat/history?user=X` | 清空会话历史 |
| POST | `/vocab` | 收藏到个人词库（幂等） |
| GET | `/vocab?user=X` | 个人词库列表 |
| DELETE | `/vocab/:id` | 删除词条 |
| GET | `/review?user=X` | 到期复习队列 |
| POST | `/review` | 提交评级（again / hard / good / easy） |

## 环境变量

| 变量 | 默认 | 说明 |
|---|---|---|
| `MODEL_DIR` | `models/qwen2.5-1.5b-merged` | 模型目录 |
| `EC_DIR` / `CE_DIR` | `stardict-langdao-*-2.4.2` | 英汉 / 汉英词典目录 |
| `VOCAB_DB` | `vocab.db` | SQLite 数据库路径 |

## 词典格式说明（已实测确认）

- 格式：StarDict 2.4.2（朗道英汉 / 汉英）
- `.idx`：`word(UTF-8, NUL 结尾) + u32 大端 offset + u32 大端 size`，按字节序排序
- `.dict.dz`：dictzip（gzip 兼容），`flate2` 解压
- 释义编码：UTF-8（尽管文件名带 `-gb`）
- 注意：原 idx 是大小写不敏感排序，代码里已重排为字节序（`crates/dict/src/lib.rs`）
