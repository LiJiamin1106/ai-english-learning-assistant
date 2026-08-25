//! 模型推理模块（candle，CUDA）：加载 Qwen2 合并模型并做对话生成。

use std::path::Path;

use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::generation::LogitsProcessor;
use candle_transformers::models::bert::{BertModel, Config as BertConfig};
use candle_transformers::models::qwen2::{Config, ModelForCausalLM};
use tokenizers::Tokenizer;

/// Qwen2.5 的结束符：`<|im_end|>`(151645) 与 `<|endoftext|>`(151643)。
const EOS_IDS: [u32; 2] = [151645, 151643];

pub struct ChatModel {
    model: ModelForCausalLM,
    tokenizer: Tokenizer,
    device: Device,
}

impl ChatModel {
    /// 从目录加载模型（config.json + tokenizer.json + model.safetensors），走 CUDA + F32。
    /// 注：F16 下 Qwen2.5 的 attention score（q@k^T）在 RTX 2070 上会溢出 fp16（>65504 → inf → NaN），
    /// 故用 F32（1.5B 约 6GB，8GB 显存可容纳）。
    pub fn load(model_dir: &Path) -> Result<Self> {
        let device = Device::new_cuda(0)?;
        let dtype = DType::F32;

        let config_path = model_dir.join("config.json");
        let config: Config = serde_json::from_str(&std::fs::read_to_string(&config_path)?)?;

        let tokenizer_path = model_dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tokenizer_path).map_err(anyhow::Error::msg)?;

        let weights_path = model_dir.join("model.safetensors");
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[weights_path], dtype, &device) }?;
        let model = ModelForCausalLM::new(&config, vb)?;

        Ok(Self {
            model,
            tokenizer,
            device,
        })
    }

    /// 按 Qwen2.5 chat 格式拼 prompt，生成助教回复（非流式，内部复用 chat_stream）。
    pub fn chat(&mut self, system: &str, user: &str, max_new_tokens: usize) -> Result<String> {
        self.chat_stream(system, &[], user, max_new_tokens, |_| true)
    }

    /// 流式生成：每产生一个 token 就回调一次完整累积文本（供 SSE 推送）。
    /// `history` 为历史对话（(role, content)，按时间顺序），拼在 system 之后、当前问题之前，实现多轮记忆。
    /// byte-level BPE 的单 token 会拆出半个 UTF-8 字符，故回调完整文本、前端替换显示。
    /// 返回完整回复文本。
    pub fn chat_stream(
        &mut self,
        system: &str,
        history: &[(String, String)],
        user: &str,
        max_new_tokens: usize,
        mut on_delta: impl FnMut(&str) -> bool,
    ) -> Result<String> {
        // 拼多轮 prompt：system + 历史对话 + 当前问题。
        let mut prompt = format!("<|im_start|>system\n{}<|im_end|>\n", system);
        for (role, content) in history {
            prompt.push_str(&format!("<|im_start|>{}\n{}<|im_end|>\n", role, content));
        }
        prompt.push_str(&format!(
            "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
            user
        ));

        let encoding = self
            .tokenizer
            .encode(prompt, true)
            .map_err(anyhow::Error::msg)?;
        let prompt_tokens: Vec<u32> = encoding.get_ids().to_vec();

        let mut logits_processor = LogitsProcessor::new(299_792_458, Some(0.7), Some(0.8));

        let mut pos = 0usize;
        let mut generated: Vec<u32> = Vec::new();

        // 每次生成前清空 KV cache，避免跨请求残留导致第二次生成出错。
        self.model.clear_kv_cache();

        // 预填充：整段 prompt 一次性前向（填充 KV cache）。
        let input = Tensor::new(&prompt_tokens[..], &self.device)?.unsqueeze(0)?;
        let logits = self.model.forward(&input, pos)?;
        pos = prompt_tokens.len();

        let mut next = logits_processor.sample(&logits.squeeze(0)?.squeeze(0)?)?;

        // 增量解码：每次喂一个 token。
        for _ in 0..max_new_tokens {
            if EOS_IDS.contains(&next) {
                break;
            }
            generated.push(next);
            // 发完整累积文本（避免 byte-level BPE 单 token 拆出半个 UTF-8 字符）。
            let full = self
                .tokenizer
                .decode(&generated, true)
                .map_err(anyhow::Error::msg)?;
            // 回调返回 false（如客户端断开）时提前终止，尽快释放锁。
            if !on_delta(&full) {
                break;
            }
            let input = Tensor::new(&[next], &self.device)?.unsqueeze(0)?;
            let logits = self.model.forward(&input, pos)?;
            pos += 1;
            next = logits_processor.sample(&logits.squeeze(0)?.squeeze(0)?)?;
        }

        let text = self
            .tokenizer
            .decode(&generated, true)
            .map_err(anyhow::Error::msg)?;
        Ok(text)
    }
}

/// 文本 embedding：加载 BGE-small-zh（BERT 架构），CPU 上做向量化（不抢 GPU 显存）。
pub struct Embedder {
    model: BertModel,
    tokenizer: Tokenizer,
    device: Device,
}

impl Embedder {
    /// 从目录加载（config.json + tokenizer.json + model.safetensors），走 CPU + F32。
    pub fn load(model_dir: &Path) -> Result<Self> {
        let device = Device::Cpu;
        let config_path = model_dir.join("config.json");
        let config: BertConfig = serde_json::from_str(&std::fs::read_to_string(&config_path)?)?;
        let tokenizer_path = model_dir.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tokenizer_path).map_err(anyhow::Error::msg)?;
        let weights_path = model_dir.join("model.safetensors");
        let vb =
            unsafe { VarBuilder::from_mmaped_safetensors(&[weights_path], DType::F32, &device)? };
        let model = BertModel::load(vb, &config)?;
        Ok(Self {
            model,
            tokenizer,
            device,
        })
    }

    /// 文本 → 512 维 L2 归一化向量（BGE：取 [CLS] token 的 hidden state）。
    pub fn embed(&self, text: &str) -> Result<Vec<f32>> {
        let encoding = self
            .tokenizer
            .encode(text, true)
            .map_err(anyhow::Error::msg)?;
        let ids: Vec<u32> = encoding.get_ids().to_vec();
        let input_ids = Tensor::new(&ids[..], &self.device)?.unsqueeze(0)?;
        let token_type_ids = input_ids.zeros_like()?;
        let attention_mask = input_ids.ones_like()?;
        let output = self
            .model
            .forward(&input_ids, &token_type_ids, Some(&attention_mask))?;
        // CLS 池化：取第 0 个 token（[CLS]）的 hidden state，再 L2 归一化。
        let cls = output.narrow(1, 0, 1)?.squeeze(1)?.squeeze(0)?;
        let mut v: Vec<f32> = cls.to_vec1()?;
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            for x in v.iter_mut() {
                *x /= norm;
            }
        }
        Ok(v)
    }
}
