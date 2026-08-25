//! 测试 ml crate：加载合并模型，GPU 上生成一段回答。
use std::path::Path;

use ml::ChatModel;

fn main() -> anyhow::Result<()> {
    let model_dir = Path::new("models/qwen2.5-1.5b-merged");
    println!("加载模型 ...");
    let mut model = ChatModel::load(model_dir)?;
    println!("模型加载完成（CUDA）");

    let system = "你是一名面向国际高中雅思班学生的英语学习助教。学生的雅思水平在 4.0–6.5 分之间。请用中文讲解，内容准确、结构清晰、例句难度适中。讲解辨析和纠错时，要点出中国学生容易犯的错误。";
    let question = "important 和 crucial 有什么区别？";

    println!("开始生成 ...");
    let answer = model.chat(system, question, 256)?;
    println!("回答: {}", answer);
    Ok(())
}
