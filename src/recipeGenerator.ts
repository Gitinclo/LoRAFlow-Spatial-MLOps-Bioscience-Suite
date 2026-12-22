import type { HardwareSizingResult, ChatTemplateFamily, GgufQuantLevel } from './trainingMath';

export interface RecipeGeneratorConfig {
  runName: string;
  domainLabel: string;
  datasetSha256: string;
  sizing: HardwareSizingResult;
  quant: GgufQuantLevel;
  epochs: number;
  smokeTestOnly: boolean;
}

const FAMILY_MARKERS: Record<
  ChatTemplateFamily,
  { instructionPart: string; responsePart: string; stopTokens: string[] }
> = {
  llama3: {
    instructionPart: '<|start_header_id|>user<|end_header_id|>\\n\\n',
    responsePart: '<|start_header_id|>assistant<|end_header_id|>\\n\\n',
    stopTokens: ['<|eot_id|>', '<|end_of_text|>'],
  },
  llama4: {
    instructionPart: '<|header_start|>user<|header_end|>\\n\\n',
    responsePart: '<|header_start|>assistant<|header_end|>\\n\\n',
    stopTokens: ['<|eot|>', '<|eom|>'],
  },
  qwen3: {
    instructionPart: '<|im_start|>user\\n',
    responsePart: '<|im_start|>assistant\\n',
    stopTokens: ['<|im_end|>', '<|endoftext|>'],
  },
  gemma3: {
    instructionPart: '<start_of_turn>user\\n',
    responsePart: '<start_of_turn>model\\n',
    stopTokens: ['<end_of_turn>', '<eos>'],
  },
};

export function generateDynamicUnslothScript(
  cfg: RecipeGeneratorConfig,
  opts: {
    rank: number;
    alpha: number;
    useRsLora: boolean;
    useDora: boolean;
    useFp8: boolean;
    useQl4Bit: boolean;
    seqLength: number;
    batchSize: number;
    targetScope: 'all_linear' | 'qv_only';
  }
): string {
  const m = cfg.sizing.model;
  const markers = FAMILY_MARKERS[m.family];
  const modules =
    opts.targetScope === 'all_linear'
      ? m.defaultTargetModules
      : ['q_proj', 'v_proj'];
  const effectiveAlpha = opts.useRsLora ? Math.min(opts.alpha, 16) : opts.alpha;

  return `# LoRAFlow Unsloth Training Script (2026 Hardened)
# Run: ${cfg.runName} | Domain: ${cfg.domainLabel}
# Dataset SHA-256: ${cfg.datasetSha256}
# Model: ${m.hfId} | Est Peak VRAM: ${cfg.sizing.totalTrainGiB.toFixed(2)} GiB (${cfg.sizing.fitStatus})

import json, torch
from datasets import load_dataset
from transformers import TrainerCallback
from unsloth import FastLanguageModel
from unsloth.chat_templates import train_on_responses_only
from trl import SFTTrainer, SFTConfig

class LoRAFlowTelemetryCallback(TrainerCallback):
    """Batches metrics every 50 steps for quota-safe Firestore sync."""
    def __init__(self, chunk_size=50):
        self.chunk_size = chunk_size
        self.buffer = []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        vram = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
        self.buffer.append({
            "step": state.global_step,
            "loss": logs.get("loss"),
            "lr": logs.get("learning_rate"),
            "vram_gib": round(vram, 3),
        })
        if len(self.buffer) >= self.chunk_size:
            with open(f"metric_chunk_{state.global_step}.json", "w") as f:
                json.dump(self.buffer, f)
            self.buffer.clear()

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="${m.hfId}",
    max_seq_length=${opts.seqLength},
    dtype=None,
    load_in_4bit=${opts.useQl4Bit ? 'True' : 'False'},
    load_in_fp8=${opts.useFp8 ? 'True' : 'False'},
)

model = FastLanguageModel.get_peft_model(
    model,
    r=${opts.rank},
    target_modules=${JSON.stringify(modules)},
    lora_alpha=${effectiveAlpha},
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing="unsloth",
    use_rslora=${opts.useRsLora ? 'True' : 'False'},
    use_dora=${opts.useDora ? 'True' : 'False'},
)

train_ds = load_dataset("json", data_files="./train.jsonl", split="train")
eval_ds = load_dataset("json", data_files="./eval.jsonl", split="train")

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=train_ds,
    eval_dataset=eval_ds,
    args=SFTConfig(
        output_dir="./outputs/${cfg.runName.replace(/[^a-zA-Z0-9_-]/g, '_')}",
        per_device_train_batch_size=${opts.batchSize},
        gradient_accumulation_steps=4,
        warmup_ratio=0.04,
        num_train_epochs=${cfg.epochs},
        ${cfg.smokeTestOnly ? 'max_steps=60,  # 60-step pre-flight verification' : '# max_steps=-1'}
        learning_rate=${cfg.sizing.recommendedLr},
        optim="adamw_8bit",
        lr_scheduler_type="cosine",
        max_grad_norm=1.0,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=0.25,
        save_strategy="steps",
        save_steps=0.5,
        load_best_model_at_end=True,
        completion_only_loss=True,
    ),
    callbacks=[LoRAFlowTelemetryCallback(chunk_size=50)],
)

trainer = train_on_responses_only(
    trainer,
    instruction_part="${markers.instructionPart}",
    response_part="${markers.responsePart}",
)

# Pre-flight label mask assertion
batch = next(iter(trainer.get_train_dataloader()))
masked = batch["input_ids"][0][batch["labels"][0] != -100]
assert len(masked) > 0, "Label mask error: zero supervised tokens!"
print("Verified completion tokens:", tokenizer.decode(masked)[:140])

trainer.train()

# Preserve SafeTensors adapter + merge 16-bit for GGUF export
model.save_pretrained("./adapter_safetensors")
tokenizer.save_pretrained("./adapter_safetensors")
model.save_pretrained_merged("./merged_16bit", tokenizer, save_method="merged_16bit")
`;
}

export function generatePeftTrlScript(
  cfg: RecipeGeneratorConfig,
  opts: {
    rank: number;
    alpha: number;
    useRsLora: boolean;
    useDora: boolean;
    useQl4Bit: boolean;
    seqLength: number;
    batchSize: number;
    targetScope: 'all_linear' | 'qv_only';
    useMessagesSchema: boolean;
  }
): string {
  const m = cfg.sizing.model;
  const modules =
    opts.targetScope === 'all_linear' ? m.defaultTargetModules : ['q_proj', 'v_proj'];
  const effectiveAlpha = opts.useRsLora ? Math.min(opts.alpha, 16) : opts.alpha;

  return `# LoRAFlow Hugging Face PEFT + TRL v0.20+ Script
# Uses native SFTConfig completion_only_loss / assistant_only_loss (TRL v0.20+ compliant)
# Dataset SHA-256: ${cfg.datasetSha256}

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from safetensors.torch import save_model
from trl import SFTTrainer, SFTConfig

model_id = "${m.hfId}"
tokenizer = AutoTokenizer.from_pretrained(model_id)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

${
  opts.useMessagesSchema
    ? `# Verify Jinja template contains {% generation %} before enabling assistant_only_loss
assert "{% generation %}" in (tokenizer.chat_template or ""), "Jinja template lacks {% generation %} tags; switch to prompt/completion schema!"`
    : '# Using explicit {"prompt": ..., "completion": ...} schema with completion_only_loss=True'
}

${
  opts.useQl4Bit
    ? `bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)`
    : 'bnb_config = None'
}

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    torch_dtype=torch.bfloat16,
    attn_implementation="flash_attention_2",
    device_map="auto",
)
${opts.useQl4Bit ? 'model = prepare_model_for_kbit_training(model)' : ''}

peft_cfg = LoraConfig(
    r=${opts.rank},
    lora_alpha=${effectiveAlpha},
    target_modules=${JSON.stringify(modules)},
    lora_dropout=0.0,
    bias="none",
    task_type="CAUSAL_LM",
    use_rslora=${opts.useRsLora ? 'True' : 'False'},
    use_dora=${opts.useDora ? 'True' : 'False'},
)
model = get_peft_model(model, peft_cfg)

train_ds = load_dataset("json", data_files="./train.jsonl", split="train")
eval_ds = load_dataset("json", data_files="./eval.jsonl", split="train")

sft_args = SFTConfig(
    output_dir="./outputs/${cfg.runName.replace(/[^a-zA-Z0-9_-]/g, '_')}",
    max_length=${opts.seqLength},
    per_device_train_batch_size=${opts.batchSize},
    gradient_accumulation_steps=4,
    learning_rate=${cfg.sizing.recommendedLr},
    num_train_epochs=${cfg.epochs},
    ${cfg.smokeTestOnly ? 'max_steps=60,' : '# max_steps=-1,'}
    bf16=True,
    optim="adamw_8bit",
    lr_scheduler_type="cosine",
    max_grad_norm=1.0,
    eval_strategy="steps",
    eval_steps=0.25,
    ${opts.useMessagesSchema ? 'assistant_only_loss=True,' : 'completion_only_loss=True,'}
)

trainer = SFTTrainer(
    model=model,
    args=sft_args,
    train_dataset=train_ds,
    eval_dataset=eval_ds,
    processing_class=tokenizer,
)

# Pre-flight masking check
batch = next(iter(trainer.get_train_dataloader()))
print("Supervised tokens preview:", tokenizer.decode(batch["input_ids"][0][batch["labels"][0] != -100])[:140])

trainer.train()
model.save_pretrained("./adapter_safetensors")
# Tied-embedding safe serialization via safetensors.torch.save_model
# save_model(merged_model, "./merged_16bit/model.safetensors")
`;
}

export function generateAxolotlYaml(
  cfg: RecipeGeneratorConfig,
  opts: {
    rank: number;
    alpha: number;
    useRsLora: boolean;
    useDora: boolean;
    useQl4Bit: boolean;
    seqLength: number;
    batchSize: number;
  }
): string {
  const m = cfg.sizing.model;
  const effectiveAlpha = opts.useRsLora ? Math.min(opts.alpha, 16) : opts.alpha;
  const chatTemplate = m.family === 'qwen3' ? 'qwen3' : m.family === 'gemma3' ? 'gemma3' : 'llama3';

  return `# LoRAFlow Axolotl v0.8+ Configuration
# Install plugin: pip install axolotl-cut-cross-entropy
# Dataset SHA-256: ${cfg.datasetSha256}

base_model: ${m.hfId}
load_in_4bit: ${opts.useQl4Bit}
adapter: ${opts.useQl4Bit ? 'qlora' : 'lora'}
lora_r: ${opts.rank}
lora_alpha: ${effectiveAlpha}
lora_dropout: 0.0
lora_target_linear: true
use_rslora: ${opts.useRsLora}
peft_use_dora: ${opts.useDora}

plugins:
  - axolotl.integrations.cut_cross_entropy.CutCrossEntropyPlugin

chat_template: ${chatTemplate}
datasets:
  - path: ./train.jsonl
    type: chat_template
    field_messages: messages
    roles_to_train: ["assistant"]

val_set_size: 0.0
test_datasets:
  - path: ./eval.jsonl
    type: chat_template
    field_messages: messages

sequence_len: ${opts.seqLength}
sample_packing: true
pad_to_sequence_len: true
micro_batch_size: ${opts.batchSize}
gradient_accumulation_steps: 4
num_epochs: ${cfg.epochs}
${cfg.smokeTestOnly ? 'max_steps: 60' : '# max_steps: -1'}
optimizer: adamw_8bit
lr_scheduler: cosine
learning_rate: ${cfg.sizing.recommendedLr}
bf16: auto
flash_attention: true
gradient_checkpointing: true
output_dir: ./outputs/${cfg.runName.replace(/[^a-zA-Z0-9_-]/g, '_')}
`;
}

export function generateAppleMlxScript(
  cfg: RecipeGeneratorConfig,
  opts: { rank: number; seqLength: number; batchSize: number }
): string {
  const m = cfg.sizing.model;
  return `#!/usr/bin/env bash
# LoRAFlow Apple Silicon MLX Recipe (Native Unified Memory · Zero CUDA)
# Dataset SHA-256: ${cfg.datasetSha256}
# Recommended over llama-finetune on macOS M1-M6 (avoids Metal backward bugs)

set -euo pipefail

# 1. Install mlx-lm (Python 3.11+ arm64)
# pip install -U mlx-lm

# 2. Prepare directory with single-line JSONL train.jsonl and valid.jsonl
mkdir -p ./mlx_dataset
cp ./train.jsonl ./mlx_dataset/train.jsonl
cp ./eval.jsonl ./mlx_dataset/valid.jsonl

# 3. Train QLoRA adapter with prompt masking and gradient checkpointing
python -m mlx_lm.lora \\
  --model ${m.mlxId} \\
  --train \\
  --data ./mlx_dataset \\
  --iters ${cfg.smokeTestOnly ? 60 : 600} \\
  --batch-size ${opts.batchSize} \\
  --grad-checkpoint \\
  --mask-prompt \\
  --learning-rate ${cfg.sizing.recommendedLr} \\
  --max-seq-length ${opts.seqLength} \\
  --adapter-path ./mlx_adapters

# 4. Fuse with --de-quantize before converting to GGUF to avoid 4-bit merge drift
python -m mlx_lm.fuse \\
  --model ${m.mlxId} \\
  --adapter-path ./mlx_adapters \\
  --save-path ./mlx_fused_fp16 \\
  --de-quantize
`;
}

export function generateOllamaAndMultiLoraExport(
  cfg: RecipeGeneratorConfig,
  quant: GgufQuantLevel
): { modelfile: string; serveMultiloraSh: string; mergeDequantPy: string } {
  const m = cfg.sizing.model;
  const stops = FAMILY_MARKERS[m.family].stopTokens;
  const slug = cfg.runName.toLowerCase().replace(/[^a-z0-9_-]/g, '-');

  const modelfile = `# LoRAFlow Merged Standalone GGUF Modelfile (Ollama v0.40+ Compatible)
# Note: Ollama v0.34.1+ requires standalone merged GGUF weights; convert merged 16-bit SafeTensors -> GGUF first.
# Run: ollama create ${slug} -f ./Modelfile

FROM ./${slug}-${quant}.gguf

PARAMETER num_ctx 8192
PARAMETER temperature 0.2
${stops.map((s) => `PARAMETER stop "${s}"`).join('\n')}

SYSTEM """You are a specialized LoRAFlow domain assistant (${cfg.domainLabel}). Provide exact, grounded engineering and domain answers."""
`;

  const serveMultiloraSh = `#!/usr/bin/env bash
# LoRAFlow Dual-Track Export & Concurrent Multi-LoRA Serving
# 1) Convert 16-bit merged model to GGUF (${quant} default preserves code/JSON accuracy)
# 2) Or keep modular per-domain adapters unmerged for llama-server --lora / vLLM

set -euo pipefail

# Track A: Merged Standalone GGUF for Ollama
python llama.cpp/convert_hf_to_gguf.py ./merged_16bit --outfile ./${slug}-f16.gguf --outtype f16
./llama.cpp/llama-quantize ./${slug}-f16.gguf ./${slug}-${quant}.gguf ${quant}

# Verify perplexity / KL divergence vs FP16 before deployment
./llama.cpp/llama-perplexity -m ./${slug}-${quant}.gguf --kl-divergence-base ./${slug}-f16.gguf -f ./eval.jsonl

# Track B: Concurrent Domain-Modular Multi-LoRA Serving (Zero Cross-Domain Merging Interference)
python llama.cpp/convert_lora_to_gguf.py ./adapter_safetensors --outfile ./adapter-${slug}-f16.gguf
./llama.cpp/llama-server \\
  -m ./base-${quant}.gguf \\
  --lora ./adapter-${slug}-f16.gguf \\
  -fa on -ctk q8_0 -ctv q8_0 --ctx-size 8192 --port 8080

# Alternative: vLLM Multi-LoRA Hot-Swap Serving
# vllm serve ${m.hfId} --enable-lora --lora-modules ${slug}=./adapter_safetensors
`;

  const mergeDequantPy = `# Optional QLoRA Dequantized-Base Merge Helper (Recommended to compare vs merged_16bit on <=8B models)
# Avoids quantization drift when merging NF4-trained adapters onto unquantized BF16 weights.
import torch
import bitsandbytes as bnb
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

base_id = "${m.hfId}"
bnb_cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
q_model = AutoModelForCausalLM.from_pretrained(base_id, quantization_config=bnb_cfg, device_map="cpu")

# Dequantize 4-bit weights back to BF16 before adding s * B @ A
for name, module in q_model.named_modules():
    if isinstance(module, bnb.nn.Linear4bit):
        dequant_w = bnb.functional.dequantize_4bit(module.weight.data, module.weight.quant_state).to(torch.bfloat16)
        module.weight = torch.nn.Parameter(dequant_w, requires_grad=False)

peft_model = PeftModel.from_pretrained(q_model, "./adapter_safetensors")
merged = peft_model.merge_and_unload()
merged.save_pretrained("./merged_dequant_16bit", safe_serialization=True)
AutoTokenizer.from_pretrained(base_id).save_pretrained("./merged_dequant_16bit")
print("Saved dequantized-merged 16-bit SafeTensors to ./merged_dequant_16bit")
`;

  return { modelfile, serveMultiloraSh, mergeDequantPy };
}

export function generateAiBomJson(params: {
  runName: string;
  domainLabel: string;
  datasetSha256: string;
  trainCount: number;
  evalCount: number;
  rejectedCount: number;
  zeroCrossSplitOverlap: boolean;
  sizing: HardwareSizingResult;
  framework: string;
  outputFormat: string;
  quant: GgufQuantLevel;
}): string {
  const m = params.sizing.model;
  return JSON.stringify(
    {
      bomFormat: 'LoRAFlow-AI-BOM-v1',
      specVersion: '2026.12',
      generatedAt: new Date().toISOString(),
      runName: params.runName,
      domain: params.domainLabel,
      compliance: {
        euAiActArticle50: {
          syntheticTrainingDataDisclosed: true,
          provenanceTag: 'C2PA-LoRAFlow-Local-Adapter',
          watermarkSurvivalNote: 'Preserve adapter_safetensors + SHA-256 sidecar across GGUF quant conversions.',
        },
        dataGovernance: {
          zeroCrossSplitClusterOverlap: params.zeroCrossSplitOverlap,
          clusterDeduplication: 'MinHash-LSH-112-14x8',
          promptInjectionSanitization: 'Spotlighting-Delimited-Structured-JSON',
        },
      },
      dataset: {
        datasetSha256: params.datasetSha256,
        trainExamples: params.trainCount,
        evalExamples: params.evalCount,
        rejectedRecords: params.rejectedCount,
        schemaFormat: params.outputFormat,
      },
      baseModel: {
        id: m.id,
        hfId: m.hfId,
        mlxId: m.mlxId,
        family: m.family,
        totalParamsB: m.totalB,
        activeParamsB: m.activeB,
        tiedEmbeddings: m.tiedEmbeddings,
      },
      hardwareSizing: {
        targetHardware: params.sizing.hardware.label,
        usableGiB: Number(params.sizing.usableGiB.toFixed(2)),
        estimatedPeakTrainGiB: Number(params.sizing.totalTrainGiB.toFixed(2)),
        fitStatus: params.sizing.fitStatus,
        framework: params.framework,
        targetGgufQuant: params.quant,
        projectedGgufSizeGiB: Number(params.sizing.ggufSizesGiB[params.quant].toFixed(2)),
      },
    },
    null,
    2
  );
}

