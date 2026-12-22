export type ChatTemplateFamily = 'llama3' | 'llama4' | 'qwen3' | 'gemma3';
export type AdaptationMethod = 'qlora_nf4' | 'bf16_lora' | 'fp8_lora' | 'dora';
export type TargetModuleScope = 'all_linear' | 'qv_only';
export type FrameworkTarget = 'unsloth' | 'hf_peft' | 'axolotl' | 'apple_mlx' | 'ollama_gguf';
export type GgufQuantLevel = 'IQ4_XS' | 'Q4_K_M' | 'Q5_K_M' | 'Q6_K' | 'Q8_0';

export interface ModelGeometry {
  id: string;
  label: string;
  hfId: string;
  mlxId: string;
  family: ChatTemplateFamily;
  L: number;
  d: number;
  d_ff: number;
  n_q: number;
  n_kv: number;
  head_dim: number;
  V: number;
  tiedEmbeddings: boolean;
  totalB: number;
  activeB: number;
  isMoe?: boolean;
  moeExperts?: number;
  moeShared?: number;
  swaRatio?: number; // e.g. 5 local layers per 1 global layer (Gemma 3 = 5)
  swaWindow?: number;
  visionEncoderM?: number;
  defaultTargetModules: string[];
}

export const VERIFIED_MODELS: ModelGeometry[] = [
  {
    id: 'llama-3.2-1b',
    label: 'Llama 3.2 1B',
    hfId: 'unsloth/Llama-3.2-1B-Instruct',
    mlxId: 'mlx-community/Llama-3.2-1B-Instruct-4bit',
    family: 'llama3',
    L: 16,
    d: 2048,
    d_ff: 8192,
    n_q: 32,
    n_kv: 8,
    head_dim: 64,
    V: 128256,
    tiedEmbeddings: true,
    totalB: 1.24,
    activeB: 1.24,
    defaultTargetModules: ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
  },
  {
    id: 'llama-3.2-3b',
    label: 'Llama 3.2 3B',
    hfId: 'unsloth/Llama-3.2-3B-Instruct',
    mlxId: 'mlx-community/Llama-3.2-3B-Instruct-4bit',
    family: 'llama3',
    L: 28,
    d: 3072,
    d_ff: 8192,
    n_q: 24,
    n_kv: 8,
    head_dim: 128,
    V: 128256,
    tiedEmbeddings: true,
    totalB: 3.21,
    activeB: 3.21,
    defaultTargetModules: ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
  },
  {
    id: 'llama-3.1-8b',
    label: 'Llama 3.1 8B',
    hfId: 'unsloth/Meta-Llama-3.1-8B-Instruct',
    mlxId: 'mlx-community/Meta-Llama-3.1-8B-Instruct-4bit',
    family: 'llama3',
    L: 32,
    d: 4096,
    d_ff: 14336,
    n_q: 32,
    n_kv: 8,
    head_dim: 128,
    V: 128256,
    tiedEmbeddings: false,
    totalB: 8.03,
    activeB: 8.03,
    defaultTargetModules: ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
  },
  {
    id: 'llama-3.1-70b',
    label: 'Llama 3.1 70B',
    hfId: 'unsloth/Meta-Llama-3.1-70B-Instruct',
    mlxId: 'mlx-community/Meta-Llama-3.1-70B-Instruct-4bit',
    family: 'llama3',
    L: 80,
    d: 8192,
    d_ff: 28672,
    n_q: 64,
    n_kv: 8,
    head_dim: 128,
    V: 128256,
    tiedEmbeddings: false,
    totalB: 70.55,
    activeB: 70.55,
    defaultTargetModules: ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
  },
  {
    id: 'llama-4-scout',
    label: 'Llama 4 Scout (MoE 16E+1S)',
    hfId: 'unsloth/Llama-4-Scout-17B-16E-Instruct',
    mlxId: 'mlx-community/Llama-4-Scout-17B-16E-Instruct-4bit',
    family: 'llama4',
    L: 48,
    d: 5120,
    d_ff: 8192,
    n_q: 40,
    n_kv: 8,
    head_dim: 128,
    V: 202048,
    tiedEmbeddings: false,
    totalB: 108.62,
    activeB: 17.0,
    isMoe: true,
    moeExperts: 16,
    moeShared: 1,
    defaultTargetModules: ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
  },
  {
    id: 'qwen-3-8b',
    label: 'Qwen 3 8B',
    hfId: 'unsloth/Qwen3-8B',
    mlxId: 'mlx-community/Qwen3-8B-4bit',
    family: 'qwen3',
    L: 36,
    d: 4096,
    d_ff: 12288,
    n_q: 32,
    n_kv: 8,
    head_dim: 128,
    V: 151936,
    tiedEmbeddings: false,
    totalB: 8.19,
    activeB: 8.19,
    defaultTargetModules: ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
  },
  {
    id: 'qwen-3-14b',
    label: 'Qwen 3 14B',
    hfId: 'unsloth/Qwen3-14B',
    mlxId: 'mlx-community/Qwen3-14B-4bit',
    family: 'qwen3',
    L: 40,
    d: 5120,
    d_ff: 17408,
    n_q: 40,
    n_kv: 8,
    head_dim: 128,
    V: 151936,
    tiedEmbeddings: false,
    totalB: 14.77,
    activeB: 14.77,
    defaultTargetModules: ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
  },
  {
    id: 'qwen-3-32b',
    label: 'Qwen 3 32B',
    hfId: 'unsloth/Qwen3-32B',
    mlxId: 'mlx-community/Qwen3-32B-4bit',
    family: 'qwen3',
    L: 64,
    d: 5120,
    d_ff: 25600,
    n_q: 64,
    n_kv: 8,
    head_dim: 128,
    V: 151936,
    tiedEmbeddings: false,
    totalB: 32.76,
    activeB: 32.76,
    defaultTargetModules: ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
  },
  {
    id: 'qwen-3-30b-a3b',
    label: 'Qwen 3 30B-A3B (MoE 128E)',
    hfId: 'unsloth/Qwen3-30B-A3B-Instruct-2507',
    mlxId: 'mlx-community/Qwen3-30B-A3B-4bit',
    family: 'qwen3',
    L: 48,
    d: 2048,
    d_ff: 768,
    n_q: 32,
    n_kv: 4,
    head_dim: 128,
    V: 151936,
    tiedEmbeddings: false,
    totalB: 30.53,
    activeB: 3.3,
    isMoe: true,
    moeExperts: 128,
    moeShared: 0,
    defaultTargetModules: ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
  },
  {
    id: 'gemma-3-1b',
    label: 'Gemma 3 1B (SWA 5:1)',
    hfId: 'unsloth/gemma-3-1b-it',
    mlxId: 'mlx-community/gemma-3-1b-it-4bit',
    family: 'gemma3',
    L: 26,
    d: 1152,
    d_ff: 6912,
    n_q: 4,
    n_kv: 1,
    head_dim: 256,
    V: 262144,
    tiedEmbeddings: true,
    swaRatio: 5,
    swaWindow: 512,
    totalB: 1.0,
    activeB: 1.0,
    defaultTargetModules: ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
  },
  {
    id: 'gemma-3-4b',
    label: 'Gemma 3 4B (+SigLIP)',
    hfId: 'unsloth/gemma-3-4b-it',
    mlxId: 'mlx-community/gemma-3-4b-it-4bit',
    family: 'gemma3',
    L: 34,
    d: 2560,
    d_ff: 10240,
    n_q: 8,
    n_kv: 4,
    head_dim: 256,
    V: 262208,
    tiedEmbeddings: true,
    swaRatio: 5,
    swaWindow: 1024,
    visionEncoderM: 417,
    totalB: 4.3,
    activeB: 4.3,
    defaultTargetModules: ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
  },
  {
    id: 'gemma-3-12b',
    label: 'Gemma 3 12B (+SigLIP)',
    hfId: 'unsloth/gemma-3-12b-it',
    mlxId: 'mlx-community/gemma-3-12b-it-4bit',
    family: 'gemma3',
    L: 48,
    d: 3840,
    d_ff: 15360,
    n_q: 16,
    n_kv: 8,
    head_dim: 256,
    V: 262208,
    tiedEmbeddings: true,
    swaRatio: 5,
    swaWindow: 1024,
    visionEncoderM: 417,
    totalB: 12.18,
    activeB: 12.18,
    defaultTargetModules: ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
  },
  {
    id: 'gemma-3-27b',
    label: 'Gemma 3 27B (+SigLIP)',
    hfId: 'unsloth/gemma-3-27b-it',
    mlxId: 'mlx-community/gemma-3-27b-it-4bit',
    family: 'gemma3',
    L: 62,
    d: 5376,
    d_ff: 21504,
    n_q: 32,
    n_kv: 16,
    head_dim: 128,
    V: 262208,
    tiedEmbeddings: true,
    swaRatio: 5,
    swaWindow: 1024,
    visionEncoderM: 417,
    totalB: 27.43,
    activeB: 27.43,
    defaultTargetModules: ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
  },
];

export interface HardwareTier {
  id: string;
  label: string;
  platform: 'nvidia' | 'apple_silicon';
  nominalGb: number;
  usableGiB: number;
  bandwidthGbS: number;
  supportsHardwareFp8: boolean;
  softwareFp8Note?: string;
  cudaMin?: string;
}

export const HARDWARE_TIERS: HardwareTier[] = [
  {
    id: 'rtx-3060-12',
    label: 'RTX 3060 / 4070 / 5070 (12 GB)',
    platform: 'nvidia',
    nominalGb: 12,
    usableGiB: 12 * 0.9313,
    bandwidthGbS: 504,
    supportsHardwareFp8: false,
  },
  {
    id: 'rtx-4080-16',
    label: 'RTX 4080 / 5080 / 4060 Ti (16 GB)',
    platform: 'nvidia',
    nominalGb: 16,
    usableGiB: 16 * 0.9313,
    bandwidthGbS: 717,
    supportsHardwareFp8: false,
    softwareFp8Note: 'Ada software FP8 saves VRAM without inference speedup.',
  },
  {
    id: 'rtx-4090-24',
    label: 'RTX 4090 / 3090 (24 GB)',
    platform: 'nvidia',
    nominalGb: 24,
    usableGiB: 24 * 0.9313,
    bandwidthGbS: 1008,
    supportsHardwareFp8: false,
    softwareFp8Note: 'Ada software FP8 saves VRAM without throughput lift vs FP16.',
  },
  {
    id: 'rtx-5090-32',
    label: 'RTX 5090 Blackwell (32 GB)',
    platform: 'nvidia',
    nominalGb: 32,
    usableGiB: 32 * 0.9313,
    bandwidthGbS: 1792,
    supportsHardwareFp8: true,
    cudaMin: 'CUDA 12.8+',
  },
  {
    id: 'l40s-48',
    label: 'NVIDIA L40S / RTX 6000 Ada (48 GB)',
    platform: 'nvidia',
    nominalGb: 48,
    usableGiB: 48 * 0.9313,
    bandwidthGbS: 864,
    supportsHardwareFp8: true,
  },
  {
    id: 'h100-80',
    label: 'NVIDIA A100 / H100 (80 GB)',
    platform: 'nvidia',
    nominalGb: 80,
    usableGiB: 80 * 0.9313,
    bandwidthGbS: 3350,
    supportsHardwareFp8: true,
  },
  {
    id: 'mac-24',
    label: 'Apple Silicon 24 GB Unified (75% GPU Cap)',
    platform: 'apple_silicon',
    nominalGb: 24,
    usableGiB: 24 * 0.75,
    bandwidthGbS: 273,
    supportsHardwareFp8: false,
  },
  {
    id: 'mac-32',
    label: 'Apple Silicon 32 GB Unified (75% GPU Cap)',
    platform: 'apple_silicon',
    nominalGb: 32,
    usableGiB: 32 * 0.75,
    bandwidthGbS: 400,
    supportsHardwareFp8: false,
  },
  {
    id: 'mac-64',
    label: 'Apple Silicon 64 GB Unified (75% GPU Cap)',
    platform: 'apple_silicon',
    nominalGb: 64,
    usableGiB: 64 * 0.75,
    bandwidthGbS: 546,
    supportsHardwareFp8: false,
  },
  {
    id: 'mac-128',
    label: 'Apple Silicon 128 GB Unified (75% GPU Cap)',
    platform: 'apple_silicon',
    nominalGb: 128,
    usableGiB: 128 * 0.75,
    bandwidthGbS: 800,
    supportsHardwareFp8: false,
  },
];

export const GGUF_BPW: Record<GgufQuantLevel, number> = {
  IQ4_XS: 4.46,
  Q4_K_M: 4.89,
  Q5_K_M: 5.7,
  Q6_K: 6.56,
  Q8_0: 8.5,
};

export interface HardwareSizingInput {
  modelId: string;
  hardwareId: string;
  method: AdaptationMethod;
  framework: FrameworkTarget;
  rank: number;
  alpha: number;
  useRsLora: boolean;
  targetModules: TargetModuleScope;
  seqLength: number;
  batchSize: number;
  overrideAppleCap90?: boolean;
}

export interface HardwareSizingResult {
  model: ModelGeometry;
  hardware: HardwareTier;
  usableGiB: number;
  trainableParamsM: number;
  trainablePct: number;
  doraMagParamsM: number;
  staticModelGiB: number;
  adapterAndOptGiB: number;
  kvCache8KGiB: number;
  kvCacheSeqGiB: number;
  activationGiB: number;
  doraTransientGiB: number;
  runtimeOverheadGiB: number;
  totalTrainGiB: number;
  utilizationPct: number;
  fitStatus: 'Fits' | 'Tight' | 'OOM';
  effectiveScale: number;
  rsLoraWarning: string | null;
  warnings: string[];
  ggufSizesGiB: Record<GgufQuantLevel, number>;
  recommendedQuant: GgufQuantLevel;
  recommendedLr: string;
}

const GIB = 1024 ** 3;

export function calculateVramSizing(input: HardwareSizingInput): HardwareSizingResult {
  const model = VERIFIED_MODELS.find((m) => m.id === input.modelId) || VERIFIED_MODELS[2];
  const hardware = HARDWARE_TIERS.find((h) => h.id === input.hardwareId) || HARDWARE_TIERS[2];

  const usableGiB =
    hardware.platform === 'apple_silicon' && input.overrideAppleCap90
      ? hardware.nominalGb * 0.9
      : hardware.usableGiB;

  const qDim = model.n_q * model.head_dim;
  const kvDim = model.n_kv * model.head_dim;
  const numExperts = model.isMoe ? (model.moeExperts || 1) + (model.moeShared || 0) : 1;

  // Trainable parameters per layer
  const attnAll4 = 2 * (model.d + qDim) + 2 * (model.d + kvDim);
  const attnQV = (model.d + qDim) + (model.d + kvDim);
  const mlpAll3 = 3 * (model.d + model.d_ff) * numExperts;

  const loraParams =
    model.L *
    input.rank *
    (input.targetModules === 'all_linear' ? attnAll4 + mlpAll3 : attnQV);
  const doraMagParams =
    model.L * (qDim + 2 * kvDim + 2 * model.d + 2 * model.d_ff * (model.isMoe ? 1 : 1));

  const totalParams = model.totalB * 1e9;
  const trainableParamsM = loraParams / 1e6;
  const trainablePct = (loraParams / totalParams) * 100;
  const doraMagParamsM = doraMagParams / 1e6;

  // Embedding vs linear parameter split
  const embParams = model.V * model.d * (model.tiedEmbeddings ? 1 : 2);
  const visionParams = (model.visionEncoderM || 0) * 1e6;
  const linParams = Math.max(0, totalParams - embParams - visionParams);

  let staticModelGiB = 0;
  if (input.method === 'qlora_nf4') {
    // 4.127 bpw for NF4-DQ linear + BF16 embeddings & vision
    staticModelGiB = (linParams * (4.127 / 8) + (embParams + visionParams) * 2) / GIB;
  } else if (input.method === 'fp8_lora') {
    staticModelGiB = (linParams * 1 + (embParams + visionParams) * 2) / GIB;
  } else {
    // bf16_lora or dora (over BF16 base by default)
    staticModelGiB = (totalParams * 2) / GIB;
  }

  // Adapter weights (2B) + grads (2B) + adamw_8bit optimizer states (2B) = 6 B/param
  const activeTrainParams = input.method === 'dora' ? loraParams + doraMagParams : loraParams;
  const adapterAndOptGiB = (activeTrainParams * 6) / GIB;

  // KV Cache with Gemma 3 5:1 Sliding Window Attention
  const computeKvGiB = (seq: number) => {
    let globalL = model.L;
    let localL = 0;
    if (model.swaRatio && model.swaWindow) {
      globalL = Math.max(1, Math.floor(model.L / (model.swaRatio + 1)));
      localL = model.L - globalL;
    }
    const win = model.swaWindow || seq;
    const totalTokensAttn = globalL * seq + localL * Math.min(seq, win);
    return (2 * input.batchSize * model.n_kv * model.head_dim * 2 * totalTokensAttn) / GIB;
  };

  const kvCache8KGiB = computeKvGiB(8192);
  const kvCacheSeqGiB = computeKvGiB(input.seqLength);

  // Calibrated Activation Curves: Unsloth/MLX Cut Cross-Entropy vs Standard HF+FA2
  const usesCce =
    input.framework === 'unsloth' ||
    input.framework === 'axolotl' ||
    input.framework === 'apple_mlx';
  let activationGiB = 0;
  if (usesCce) {
    // Empirical 1.60 * single-layer recompute (34*B*S*d) + 0.02 GiB CCE buffer
    activationGiB = (1.6 * 34 * input.batchSize * input.seqLength * model.d) / GIB + 0.02;
  } else {
    // Standard HF + FA2 without CCE: 1.80 * (layer checkpoints + recompute + FP32 logits)
    const rawBytes =
      2 * input.batchSize * input.seqLength * model.d * model.L +
      34 * input.batchSize * input.seqLength * model.d +
      8 * input.batchSize * input.seqLength * model.V;
    activationGiB = (1.8 * rawBytes) / GIB;
  }

  // Standard PEFT DoRA transient dense temporary & identity matrix overhead (arXiv:2603.22276)
  const doraTransientGiB =
    input.method === 'dora'
      ? Math.max(1.2, (3.5 * model.d_ff * model.d * 2 + model.d * model.d * 2) / GIB + 0.9)
      : 0;

  const runtimeOverheadGiB = hardware.platform === 'apple_silicon' ? 0.85 : 1.15;
  const totalTrainGiB =
    staticModelGiB + adapterAndOptGiB + activationGiB + doraTransientGiB + runtimeOverheadGiB;
  const utilizationPct = (totalTrainGiB / usableGiB) * 100;
  const fitStatus: 'Fits' | 'Tight' | 'OOM' =
    utilizationPct <= 85 ? 'Fits' : utilizationPct <= 95 ? 'Tight' : 'OOM';

  // rsLoRA scaling guardrail
  const effectiveScale = input.useRsLora
    ? input.alpha / Math.sqrt(input.rank)
    : input.alpha / input.rank;
  const rsLoraWarning =
    input.useRsLora && effectiveScale > 4.0
      ? `rsLoRA scaling α/√r = ${effectiveScale.toFixed(2)} exceeds 4.0 stability bound — lower α (e.g., 16) to avoid divergence.`
      : null;

  const warnings: string[] = [];
  if (rsLoraWarning) warnings.push(rsLoraWarning);
  if (input.method === 'dora') {
    warnings.push(
      `DoRA adds ~${doraTransientGiB.toFixed(2)} GiB transient PEFT allocation overhead; benchmark QLoRA/BF16 LoRA first.`
    );
  }
  if (model.isMoe) {
    warnings.push(
      `Sparse MoE (${model.totalB}B total / ${model.activeB}B active) requires full parameter VRAM residency plus ~${Math.round(model.totalB * 2)} GB host RAM during 16-bit-to-4-bit conversion.`
    );
  }
  if (input.method === 'fp8_lora' && !hardware.supportsHardwareFp8) {
    warnings.push(
      hardware.softwareFp8Note ||
        'Selected GPU lacks native FP8 Tensor Cores; FP8 saves VRAM without throughput acceleration.'
    );
  }
  if (hardware.platform === 'apple_silicon' && input.framework !== 'apple_mlx') {
    warnings.push(
      'macOS Apple Silicon runs best with Apple MLX (mlx_lm.lora); Unsloth and bitsandbytes require NVIDIA CUDA.'
    );
  }
  if (hardware.platform === 'nvidia' && input.framework === 'apple_mlx') {
    warnings.push('Apple MLX recipes target Apple Silicon Macs; switch to Unsloth or PEFT for NVIDIA CUDA.');
  }

  // GGUF File Size Projections
  const ggufSizesGiB: Record<GgufQuantLevel, number> = {
    IQ4_XS: (totalParams * (GGUF_BPW.IQ4_XS / 8)) / GIB,
    Q4_K_M: (totalParams * (GGUF_BPW.Q4_K_M / 8)) / GIB,
    Q5_K_M: (totalParams * (GGUF_BPW.Q5_K_M / 8)) / GIB,
    Q6_K: (totalParams * (GGUF_BPW.Q6_K / 8)) / GIB,
    Q8_0: (totalParams * (GGUF_BPW.Q8_0 / 8)) / GIB,
  };

  const recommendedQuant: GgufQuantLevel =
    model.totalB <= 2 ? 'Q8_0' : model.totalB <= 15 ? 'Q5_K_M' : 'Q4_K_M';

  const recommendedLr =
    model.totalB >= 60 ? '3e-5' : model.totalB >= 20 ? '1e-4' : '1.5e-4';

  return {
    model,
    hardware,
    usableGiB,
    trainableParamsM,
    trainablePct,
    doraMagParamsM,
    staticModelGiB,
    adapterAndOptGiB,
    kvCache8KGiB,
    kvCacheSeqGiB,
    activationGiB,
    doraTransientGiB,
    runtimeOverheadGiB,
    totalTrainGiB,
    utilizationPct,
    fitStatus,
    effectiveScale,
    rsLoraWarning,
    warnings,
    ggufSizesGiB,
    recommendedQuant,
    recommendedLr,
  };
}
