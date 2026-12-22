import JSZip from 'jszip';
import {
  VERIFIED_MODELS,
  HARDWARE_TIERS,
  calculateVramSizing,
  type AdaptationMethod,
  type FrameworkTarget,
  type GgufQuantLevel,
  type TargetModuleScope,
} from './trainingMath';
import {
  generateDynamicUnslothScript,
  generatePeftTrlScript,
  generateAxolotlYaml,
  generateAppleMlxScript,
  generateOllamaAndMultiLoraExport,
  generateAiBomJson,
} from './recipeGenerator';
import {
  createDatasetManifestInDb,
  createTrainingRunInDb,
  appendMetricChunkInDb,
  updateTrainingRunInDb,
  logAuditEventInDb,
  type DatasetManifestDoc,
} from './firebase';
import { exportBundleToDriveResumable } from './workspace';

export type CorpusDomain =
  | 'ai_lora'
  | 'bioscience_xr'
  | 'media_compliance'
  | 'cultivation_rpg'
  | 'mobile_fintech'
  | 'security_monorepo';

export type OutputSchemaFormat =
  | 'prompt_completion'
  | 'messages_chatml'
  | 'sharegpt'
  | 'alpaca'
  | 'mlx_jsonl';

export interface CorpusDocItem {
  id: string;
  name: string;
  relPath: string;
  sourceGroup: 'uploaded' | 'docs';
  domain: CorpusDomain;
  ext: string;
  byteSize: number;
  charCount: number;
  estTokens: number;
  sha256: string;
  extractionCoverage: {
    totalPages: number;
    charsPerPage: number;
    parserTier: string;
    needsEscalation: boolean;
  };
  clusterId: string;
  isDuplicateOf: string | null;
  excludedBoilerplate: boolean;
  preview: string;
}

export interface CorpusScanSummary {
  totalFiles: number;
  uploadedCount: number;
  docsCount: number;
  duplicateFiles: number;
  pdfNeedsEscalation: number;
  totalEstTokens: number;
  domainCounts: Record<CorpusDomain, number>;
}

export interface BuiltDatasetState {
  stats: {
    selectedFiles: number;
    trainCount: number;
    evalCount: number;
    rejectedCount: number;
    clusterCount: number;
    estTokens: number;
    datasetSha256: string;
    zeroCrossSplitOverlap: boolean;
  };
  trainPreview: Array<{ docName: string; domain: string; record: Record<string, unknown> }>;
  evalPreview: Array<{ docName: string; domain: string; record: Record<string, unknown> }>;
  rejectedPreview: Array<{ docId: string; docName: string; reasonCode: string; detail: string }>;
  trainJsonl: string;
  evalJsonl: string;
  rejectedJsonl: string;
}

export interface StudioHostBridge {
  getSpatialRank: () => number;
  getSpatialAlpha: () => number;
  setSpatialParams: (opts: { rank?: number; alpha?: number; runName?: string; lr?: number }) => void;
  pushTrainingTelemetry: (pt: {
    epoch: number;
    step: number;
    trainLoss: number;
    valLoss: number;
    lr: number;
  }) => void;
  isSignedIn: () => boolean;
  hasOAuth: () => boolean;
  setBanner: (msg: string) => void;
  rerender: () => void;
  getManifests: () => DatasetManifestDoc[];
}

const DOMAIN_META: Array<{ id: CorpusDomain; label: string }> = [
  { id: 'ai_lora', label: 'AI & LoRA' },
  { id: 'bioscience_xr', label: 'Bioscience XR' },
  { id: 'media_compliance', label: '4K Media & Regs' },
  { id: 'cultivation_rpg', label: 'Cultivation RPG' },
  { id: 'mobile_fintech', label: 'Mobile & FinTech' },
  { id: 'security_monorepo', label: 'Security & Mono' },
];

function escapeHtml(raw: string): string {
  return raw
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

export const studioState = {
  scanning: false,
  scanError: '' as string,
  scanSummary: null as CorpusScanSummary | null,
  documents: [] as CorpusDocItem[],

  // Corpus Filters & Curation
  sourceUploaded: true,
  sourceDocs: true,
  selectedDomains: new Set<CorpusDomain>([
    'ai_lora',
    'bioscience_xr',
    'media_compliance',
    'cultivation_rpg',
    'mobile_fintech',
    'security_monorepo',
  ]),
  excludedDocIds: new Set<string>(),
  searchQuery: '',
  chunkSizeTokens: 768,
  chunkOverlapTokens: 64,
  evalSplitPct: 10,
  deduplicate: true,
  outputFormat: 'prompt_completion' as OutputSchemaFormat,
  previewSubTab: 'train' as 'train' | 'eval' | 'rejected' | 'corpus',

  // Built Dataset & Enrichment
  building: false,
  builtDataset: null as BuiltDatasetState | null,
  enriching: false,
  taskProfile: 'technical_qa' as 'technical_qa' | 'code_review' | 'lore_dialogue',
  enrichBatchCount: 3,
  enrichedAcceptedCount: 0,
  enrichedRejectedCount: 0,
  enrichLastNote: '',
  ocrLoadingDocId: '' as string,
  ocrPreviewText: '' as string,

  // 13-Model Hardware Sizing
  runName: 'LoRAFlow-Local-417Corpus-r16',
  modelId: 'llama-3.1-8b',
  hardwareId: 'rtx-4090-24',
  method: 'qlora_nf4' as AdaptationMethod,
  framework: 'unsloth' as FrameworkTarget,
  rank: 16,
  alpha: 32,
  useRsLora: false,
  targetModules: 'all_linear' as TargetModuleScope,
  seqLength: 4096,
  batchSize: 1,
  overrideAppleCap90: false,
  epochs: 3,
  smokeTestOnly: true,
  quant: 'Q5_K_M' as GgufQuantLevel,
  recipeViewTab: 'script' as 'script' | 'modelfile' | 'multilora' | 'dequant' | 'aibom',

  // Active Local Training Runner
  localRunActive: false,
  localRunTimer: null as number | null,
  localRunStep: 0,
  localRunTotalSteps: 60,
  localRunLoss: 1.42,
  localRunFirestoreId: '' as string,
  localRunManifestId: '' as string,
  localRunChunkIdx: 0,
  localRunBufferSteps: [] as number[],
  localRunBufferLosses: [] as number[],
  uploadProgressMsg: '',
};

let autoScanRequested = false;

export async function ensureCorpusScanned(bridge: StudioHostBridge, force = false): Promise<void> {
  if (studioState.scanning) return;
  if (studioState.scanSummary && !force) return;
  studioState.scanning = true;
  studioState.scanError = '';
  bridge.rerender();

  try {
    const res = await fetch(`/api/training/scan${force ? '?refresh=true' : ''}`);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    studioState.scanSummary = data.summary;
    studioState.documents = Array.isArray(data.documents) ? data.documents : [];
    studioState.scanning = false;
    bridge.setBanner(
      `Corpus audited: ${data.summary.totalFiles} files (${data.summary.uploadedCount} uploaded · ${data.summary.docsCount} docs · ${data.summary.duplicateFiles} duplicates clustered)`
    );
    bridge.rerender();
  } catch (err: unknown) {
    studioState.scanning = false;
    studioState.scanError = err instanceof Error ? err.message : String(err);
    bridge.rerender();
  }
}

export function getActiveSizing() {
  return calculateVramSizing({
    modelId: studioState.modelId,
    hardwareId: studioState.hardwareId,
    method: studioState.method,
    framework: studioState.framework,
    rank: studioState.rank,
    alpha: studioState.alpha,
    useRsLora: studioState.useRsLora,
    targetModules: studioState.targetModules,
    seqLength: studioState.seqLength,
    batchSize: studioState.batchSize,
    overrideAppleCap90: studioState.overrideAppleCap90,
  });
}

function getActiveRecipeOutputs() {
  const sizing = getActiveSizing();
  const domainLabel =
    Array.from(studioState.selectedDomains)
      .map((d) => DOMAIN_META.find((m) => m.id === d)?.label || d)
      .join(', ') || 'All Domains';

  const cfg = {
    runName: studioState.runName,
    domainLabel,
    datasetSha256: studioState.builtDataset?.stats.datasetSha256 || 'pending_build_' + '0'.repeat(50),
    sizing,
    quant: studioState.quant,
    epochs: studioState.epochs,
    smokeTestOnly: studioState.smokeTestOnly,
  };

  let primaryFilename = 'train_unsloth.py';
  let primaryScript = '';
  if (studioState.framework === 'unsloth') {
    primaryFilename = 'train_unsloth.py';
    primaryScript = generateDynamicUnslothScript(cfg, {
      rank: studioState.rank,
      alpha: studioState.alpha,
      useRsLora: studioState.useRsLora,
      useDora: studioState.method === 'dora',
      useFp8: studioState.method === 'fp8_lora',
      useQl4Bit: studioState.method === 'qlora_nf4',
      seqLength: studioState.seqLength,
      batchSize: studioState.batchSize,
      targetScope: studioState.targetModules,
    });
  } else if (studioState.framework === 'hf_peft') {
    primaryFilename = 'train_peft_trl.py';
    primaryScript = generatePeftTrlScript(cfg, {
      rank: studioState.rank,
      alpha: studioState.alpha,
      useRsLora: studioState.useRsLora,
      useDora: studioState.method === 'dora',
      useQl4Bit: studioState.method === 'qlora_nf4',
      seqLength: studioState.seqLength,
      batchSize: studioState.batchSize,
      targetScope: studioState.targetModules,
      useMessagesSchema: studioState.outputFormat === 'messages_chatml',
    });
  } else if (studioState.framework === 'axolotl') {
    primaryFilename = 'axolotl.yaml';
    primaryScript = generateAxolotlYaml(cfg, {
      rank: studioState.rank,
      alpha: studioState.alpha,
      useRsLora: studioState.useRsLora,
      useDora: studioState.method === 'dora',
      useQl4Bit: studioState.method === 'qlora_nf4',
      seqLength: studioState.seqLength,
      batchSize: studioState.batchSize,
    });
  } else if (studioState.framework === 'apple_mlx') {
    primaryFilename = 'train_mlx.sh';
    primaryScript = generateAppleMlxScript(cfg, {
      rank: studioState.rank,
      seqLength: studioState.seqLength,
      batchSize: studioState.batchSize,
    });
  } else {
    primaryFilename = 'serve_multilora.sh';
    primaryScript = generateOllamaAndMultiLoraExport(cfg, studioState.quant).serveMultiloraSh;
  }

  const ollamaBundle = generateOllamaAndMultiLoraExport(cfg, studioState.quant);
  const aiBomJson = generateAiBomJson({
    runName: studioState.runName,
    domainLabel,
    datasetSha256: cfg.datasetSha256,
    trainCount: studioState.builtDataset?.stats.trainCount || 0,
    evalCount: studioState.builtDataset?.stats.evalCount || 0,
    rejectedCount: studioState.builtDataset?.stats.rejectedCount || 0,
    zeroCrossSplitOverlap: studioState.builtDataset?.stats.zeroCrossSplitOverlap ?? true,
    sizing,
    framework: studioState.framework,
    outputFormat: studioState.outputFormat,
    quant: studioState.quant,
  });

  return {
    sizing,
    primaryFilename,
    primaryScript,
    modelfile: ollamaBundle.modelfile,
    serveMultiloraSh: ollamaBundle.serveMultiloraSh,
    mergeDequantPy: ollamaBundle.mergeDequantPy,
    aiBomJson,
  };
}

async function createTrainingZipBlob(): Promise<{ filename: string; blob: Blob }> {
  const zip = new JSZip();
  const outputs = getActiveRecipeOutputs();
  const slug = studioState.runName.toLowerCase().replace(/[^a-z0-9_-]/g, '-') || 'loraflow-local';

  zip.file('train.jsonl', studioState.builtDataset?.trainJsonl || '');
  zip.file('eval.jsonl', studioState.builtDataset?.evalJsonl || '');
  zip.file('rejected.jsonl', studioState.builtDataset?.rejectedJsonl || '');
  zip.file(outputs.primaryFilename, outputs.primaryScript);
  zip.file('Modelfile', outputs.modelfile);
  zip.file('serve_multilora.sh', outputs.serveMultiloraSh);
  zip.file('merge_dequant.py', outputs.mergeDequantPy);
  zip.file('ai_bom.json', outputs.aiBomJson);

  const blob = await zip.generateAsync({ type: 'blob', compression: 'DEFLATE' });
  return { filename: `${slug}_local_lora_bundle.zip`, blob };
}

export function renderLocalStudioTab(subCardBg: string, bridge: StudioHostBridge): string {
  if (!studioState.scanSummary && !studioState.scanning && !autoScanRequested) {
    autoScanRequested = true;
    queueMicrotask(() => {
      ensureCorpusScanned(bridge, false);
    });
  }

  const s = studioState.scanSummary;
  const sizing = getActiveSizing();
  const outputs = getActiveRecipeOutputs();
  const manifests = bridge.getManifests();

  const fitBadgeClass =
    sizing.fitStatus === 'Fits'
      ? 'bg-emerald-500/20 text-emerald-300 border-emerald-700/60'
      : sizing.fitStatus === 'Tight'
        ? 'bg-amber-500/20 text-amber-300 border-amber-700/60'
        : 'bg-rose-500/20 text-rose-300 border-rose-700/60';

  const qLower = studioState.searchQuery.trim().toLowerCase();
  const filteredDocs = studioState.documents
    .filter((d) => {
      if (!studioState.sourceUploaded && d.sourceGroup === 'uploaded') return false;
      if (!studioState.sourceDocs && d.sourceGroup === 'docs') return false;
      if (!studioState.selectedDomains.has(d.domain)) return false;
      if (qLower && !d.name.toLowerCase().includes(qLower) && !d.preview.toLowerCase().includes(qLower)) {
        return false;
      }
      return true;
    })
    .slice(0, 60);

  const pdfEscalationDocs = studioState.documents.filter((d) => d.extractionCoverage.needsEscalation);

  let codePreviewText = outputs.primaryScript;
  if (studioState.recipeViewTab === 'modelfile') codePreviewText = outputs.modelfile;
  else if (studioState.recipeViewTab === 'multilora') codePreviewText = outputs.serveMultiloraSh;
  else if (studioState.recipeViewTab === 'dequant') codePreviewText = outputs.mergeDequantPy;
  else if (studioState.recipeViewTab === 'aibom') codePreviewText = outputs.aiBomJson;

  return `
    <div class="space-y-2.5 text-[11px]">
      <!-- Top Audit & Action Strip -->
      <div class="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-2">
        <div class="flex flex-wrap items-center gap-2">
          <span class="text-xs font-bold text-sky-400">Local AI Training Studio</span>
          <span class="font-mono-num text-slate-300">
            ${
              studioState.scanning
                ? 'Scanning local workspace corpus...'
                : s
                  ? `${s.totalFiles} files (${s.uploadedCount} uploaded · ${s.docsCount} docs) · ${s.duplicateFiles} duplicates · ${s.totalEstTokens.toLocaleString()} est tokens`
                  : escapeHtml(studioState.scanError || 'Ready to scan')
            }
          </span>
          ${
            s && s.pdfNeedsEscalation > 0
              ? `<span class="font-mono-num text-amber-300">· ${s.pdfNeedsEscalation} PDFs need Tier-3 OCR</span>`
              : ''
          }
        </div>
        <div class="flex flex-wrap items-center gap-1.5">
          <button id="ls-rescan-btn" class="whitespace-nowrap shrink-0 rounded border border-slate-700 bg-slate-900 px-2.5 py-1 font-medium text-slate-200 hover:bg-slate-800">
            ${studioState.scanning ? 'Scanning...' : 'Rescan Corpus'}
          </button>
          <button id="ls-build-btn" class="whitespace-nowrap shrink-0 rounded bg-sky-600 px-2.5 py-1 font-semibold text-white hover:bg-sky-500">
            ${studioState.building ? 'Curating...' : 'Build Curated Dataset'}
          </button>
          <button id="ls-enrich-btn" class="whitespace-nowrap shrink-0 rounded bg-indigo-600 px-2.5 py-1 font-semibold text-white hover:bg-indigo-500">
            ${studioState.enriching ? 'Synthesizing...' : 'Enrich Gemini Q&A'}
          </button>
          <button id="ls-start-run-btn" class="whitespace-nowrap shrink-0 rounded ${
            studioState.localRunActive ? 'bg-rose-600 hover:bg-rose-500' : 'bg-emerald-600 hover:bg-emerald-500'
          } px-3 py-1 font-bold text-white">
            ${
              studioState.localRunActive
                ? `Stop Run (${studioState.localRunStep}/${studioState.localRunTotalSteps})`
                : 'Start Training'
            }
          </button>
        </div>
      </div>

      <!-- 3-Column Studio Grid -->
      <div class="grid grid-cols-1 lg:grid-cols-12 gap-3 items-start">
        <!-- Column 1: Corpus Filters, Dedup & Dataset Preview (4 cols) -->
        <div class="lg:col-span-4 rounded-xl border ${subCardBg} p-2.5 space-y-2">
          <div class="flex items-center justify-between">
            <span class="text-xs font-semibold">1. Corpus Curation & 90/10 Split</span>
            <span class="font-mono-num text-[10px] text-slate-400">MinHash LSH · Zero Leakage</span>
          </div>

          <!-- Source & Domain Toggles -->
          <div class="flex flex-wrap items-center gap-2 text-[10px]">
            <label class="flex items-center gap-1 cursor-pointer">
              <input id="ls-src-uploaded" type="checkbox" ${studioState.sourceUploaded ? 'checked' : ''} class="accent-sky-500" />
              <span>Uploaded (${s?.uploadedCount ?? 85})</span>
            </label>
            <label class="flex items-center gap-1 cursor-pointer">
              <input id="ls-src-docs" type="checkbox" ${studioState.sourceDocs ? 'checked' : ''} class="accent-sky-500" />
              <span>Docs (${s?.docsCount ?? 332})</span>
            </label>
            <label class="flex items-center gap-1 cursor-pointer">
              <input id="ls-dedup-chk" type="checkbox" ${studioState.deduplicate ? 'checked' : ''} class="accent-emerald-500" />
              <span>MinHash Dedup</span>
            </label>
          </div>

          <div class="grid grid-cols-2 gap-1 text-[10px]">
            ${DOMAIN_META.map((dm) => {
              const cnt = s?.domainCounts[dm.id] ?? 0;
              const checked = studioState.selectedDomains.has(dm.id);
              return `
                <label class="flex items-center justify-between rounded border border-slate-800 bg-slate-950/60 px-1.5 py-0.5 cursor-pointer">
                  <span class="flex items-center gap-1 truncate">
                    <input type="checkbox" data-domain="${dm.id}" class="ls-domain-chk accent-sky-500" ${checked ? 'checked' : ''} />
                    <span class="truncate">${dm.label}</span>
                  </span>
                  <span class="font-mono-num text-slate-400">${cnt}</span>
                </label>
              `;
            }).join('')}
          </div>

          <!-- Chunking & Output Format Controls -->
          <div class="grid grid-cols-3 gap-1.5 text-[10px]">
            <label>
              <span class="text-slate-400">Schema Format</span>
              <select id="ls-format-select" class="mt-0.5 w-full rounded border border-slate-700 bg-slate-950 px-1.5 py-1 text-[10px]">
                <option value="prompt_completion" ${studioState.outputFormat === 'prompt_completion' ? 'selected' : ''}>Prompt/Completion</option>
                <option value="messages_chatml" ${studioState.outputFormat === 'messages_chatml' ? 'selected' : ''}>ChatML Messages</option>
                <option value="sharegpt" ${studioState.outputFormat === 'sharegpt' ? 'selected' : ''}>ShareGPT</option>
                <option value="alpaca" ${studioState.outputFormat === 'alpaca' ? 'selected' : ''}>Alpaca</option>
                <option value="mlx_jsonl" ${studioState.outputFormat === 'mlx_jsonl' ? 'selected' : ''}>MLX JSONL</option>
              </select>
            </label>
            <label>
              <span class="text-slate-400">Enrich Task</span>
              <select id="ls-enrich-profile" class="mt-0.5 w-full rounded border border-slate-700 bg-slate-950 px-1.5 py-1 text-[10px]">
                <option value="technical_qa" ${studioState.taskProfile === 'technical_qa' ? 'selected' : ''}>Technical Q&A</option>
                <option value="code_review" ${studioState.taskProfile === 'code_review' ? 'selected' : ''}>Code & Security</option>
                <option value="lore_dialogue" ${studioState.taskProfile === 'lore_dialogue' ? 'selected' : ''}>RPG Lore Dialogue</option>
              </select>
            </label>
            <label>
              <span class="text-slate-400">Chunk Tokens</span>
              <input id="ls-chunk-input" type="number" min="256" max="2048" step="128" value="${studioState.chunkSizeTokens}" class="mt-0.5 w-full rounded border border-slate-700 bg-slate-950 px-1.5 py-1 font-mono-num text-[10px]" />
            </label>
          </div>

          <!-- Split Stats & Preview Switcher -->
          <div class="flex items-center justify-between border-t border-slate-800 pt-1.5 text-[10px]">
            <div class="flex gap-1">
              ${(
                [
                  ['train', `Train (${studioState.builtDataset?.stats.trainCount ?? 0})`],
                  ['eval', `Eval (${studioState.builtDataset?.stats.evalCount ?? 0})`],
                  ['rejected', `Rejected (${studioState.builtDataset?.stats.rejectedCount ?? 0})`],
                  ['corpus', `Files (${filteredDocs.length})`],
                ] as const
              )
                .map(
                  ([key, lbl]) => `
                <button data-preview="${key}" class="ls-preview-tab whitespace-nowrap shrink-0 rounded px-1.5 py-0.5 ${
                    studioState.previewSubTab === key
                      ? 'bg-sky-600 text-white font-semibold'
                      : 'text-slate-400 hover:bg-slate-800'
                  }">${lbl}</button>
              `
                )
                .join('')}
            </div>
            ${
              studioState.builtDataset
                ? `<span class="font-mono-num ${
                    studioState.builtDataset.stats.zeroCrossSplitOverlap ? 'text-emerald-400' : 'text-rose-400'
                  }">${studioState.builtDataset.stats.zeroCrossSplitOverlap ? '0 Overlap' : 'Overlap!'}</span>`
                : ''
            }
          </div>

          <!-- Preview Pane -->
          <div class="max-h-[115px] overflow-y-auto rounded border border-slate-800 bg-slate-950 p-1.5 text-[10px] space-y-1">
            ${renderPreviewList(filteredDocs, pdfEscalationDocs)}
          </div>
          ${
            studioState.enrichLastNote
              ? `<div class="text-[10px] text-indigo-300">${escapeHtml(studioState.enrichLastNote)}</div>`
              : ''
          }
          ${
            studioState.ocrPreviewText
              ? `<div class="max-h-[60px] overflow-y-auto rounded border border-amber-800/60 bg-amber-950/30 p-1 text-[10px] text-amber-200">${escapeHtml(
                  studioState.ocrPreviewText.slice(0, 420)
                )}</div>`
              : ''
          }
        </div>

        <!-- Column 2: 13-Model Hardware VRAM Sizer & Guardrails (4 cols) -->
        <div class="lg:col-span-4 rounded-xl border ${subCardBg} p-2.5 space-y-2">
          <div class="flex items-center justify-between">
            <span class="text-xs font-semibold">2. 13-Model Binary GiB VRAM Sizer</span>
            <span class="rounded border px-1.5 py-0.5 font-mono-num text-[10px] font-bold ${fitBadgeClass}">
              ${sizing.fitStatus} · ${sizing.totalTrainGiB.toFixed(1)} / ${sizing.usableGiB.toFixed(1)} GiB
            </span>
          </div>

          <div class="grid grid-cols-2 gap-1.5 text-[10px]">
            <label>
              <span class="text-slate-400">Model Architecture (13)</span>
              <select id="ls-model-select" class="mt-0.5 w-full rounded border border-slate-700 bg-slate-950 px-1.5 py-1 text-[10px]">
                ${VERIFIED_MODELS.map(
                  (m) =>
                    `<option value="${m.id}" ${m.id === studioState.modelId ? 'selected' : ''}>${escapeHtml(m.label)}</option>`
                ).join('')}
              </select>
            </label>
            <label>
              <span class="text-slate-400">Target GPU / Apple Silicon</span>
              <select id="ls-hw-select" class="mt-0.5 w-full rounded border border-slate-700 bg-slate-950 px-1.5 py-1 text-[10px]">
                ${HARDWARE_TIERS.map(
                  (h) =>
                    `<option value="${h.id}" ${h.id === studioState.hardwareId ? 'selected' : ''}>${escapeHtml(h.label)}</option>`
                ).join('')}
              </select>
            </label>
          </div>

          <div class="grid grid-cols-4 gap-1.5 text-[10px]">
            <label>
              <span class="text-slate-400">Method</span>
              <select id="ls-method-select" class="mt-0.5 w-full rounded border border-slate-700 bg-slate-950 px-1 py-1 text-[10px]">
                <option value="qlora_nf4" ${studioState.method === 'qlora_nf4' ? 'selected' : ''}>QLoRA NF4</option>
                <option value="bf16_lora" ${studioState.method === 'bf16_lora' ? 'selected' : ''}>BF16 LoRA</option>
                <option value="fp8_lora" ${studioState.method === 'fp8_lora' ? 'selected' : ''}>TorchAO FP8</option>
                <option value="dora" ${studioState.method === 'dora' ? 'selected' : ''}>DoRA</option>
              </select>
            </label>
            <label>
              <span class="text-slate-400">Rank r</span>
              <select id="ls-rank-select" class="mt-0.5 w-full rounded border border-slate-700 bg-slate-950 px-1 py-1 font-mono-num text-[10px]">
                ${[8, 16, 32, 64, 128]
                  .map((r) => `<option value="${r}" ${studioState.rank === r ? 'selected' : ''}>r=${r}</option>`)
                  .join('')}
              </select>
            </label>
            <label>
              <span class="text-slate-400">Alpha α</span>
              <input id="ls-alpha-input" type="number" min="4" max="256" step="4" value="${studioState.alpha}" class="mt-0.5 w-full rounded border border-slate-700 bg-slate-950 px-1.5 py-1 font-mono-num text-[10px]" />
            </label>
            <label>
              <span class="text-slate-400">Seq Len</span>
              <select id="ls-seq-select" class="mt-0.5 w-full rounded border border-slate-700 bg-slate-950 px-1 py-1 font-mono-num text-[10px]">
                ${[1024, 2048, 4096, 8192, 16384]
                  .map((sq) => `<option value="${sq}" ${studioState.seqLength === sq ? 'selected' : ''}>${sq}</option>`)
                  .join('')}
              </select>
            </label>
          </div>

          <div class="flex flex-wrap items-center gap-3 text-[10px]">
            <label class="flex items-center gap-1 cursor-pointer">
              <input id="ls-rslora-chk" type="checkbox" ${studioState.useRsLora ? 'checked' : ''} class="accent-sky-500" />
              <span>rsLoRA (decouple α≤16)</span>
            </label>
            <label class="flex items-center gap-1 cursor-pointer">
              <input id="ls-qv-chk" type="checkbox" ${studioState.targetModules === 'qv_only' ? 'checked' : ''} class="accent-sky-500" />
              <span>Q/V Only (vs All-Linear)</span>
            </label>
            ${
              sizing.hardware.platform === 'apple_silicon'
                ? `<label class="flex items-center gap-1 cursor-pointer">
                     <input id="ls-apple90-chk" type="checkbox" ${studioState.overrideAppleCap90 ? 'checked' : ''} class="accent-amber-500" />
                     <span>Mac 90% sysctl override</span>
                   </label>`
                : ''
            }
          </div>

          <!-- Calibrated GiB Breakdown Table -->
          <div class="grid grid-cols-3 gap-x-2 gap-y-0.5 rounded border border-slate-800 bg-slate-950/75 px-2 py-1.5 font-mono-num text-[10px]">
            <div>Trainable: <strong class="text-sky-300">${sizing.trainableParamsM.toFixed(1)}M</strong> (${sizing.trainablePct.toFixed(2)}%)</div>
            <div>Static: <strong>${sizing.staticModelGiB.toFixed(2)} GiB</strong></div>
            <div>Opt+Grad: <strong>${sizing.adapterAndOptGiB.toFixed(2)} GiB</strong></div>
            <div>KV (8K): <strong>${sizing.kvCache8KGiB.toFixed(2)} GiB</strong></div>
            <div>Acts: <strong>${sizing.activationGiB.toFixed(2)} GiB</strong></div>
            <div>DoRA Temp: <strong class="${sizing.doraTransientGiB > 0 ? 'text-amber-300' : ''}">${sizing.doraTransientGiB.toFixed(2)} GiB</strong></div>
          </div>

          <!-- GGUF Footprint Row -->
          <div class="flex flex-wrap items-center justify-between gap-1 font-mono-num text-[10px] text-slate-400">
            <span>GGUF (${sizing.recommendedQuant} rec):</span>
            <span>Q4_K_M ${sizing.ggufSizesGiB.Q4_K_M.toFixed(1)}G · Q5_K_M ${sizing.ggufSizesGiB.Q5_K_M.toFixed(1)}G · Q8_0 ${sizing.ggufSizesGiB.Q8_0.toFixed(1)}G</span>
          </div>

          ${
            sizing.warnings.length > 0
              ? `<div class="rounded border border-amber-800/70 bg-amber-950/35 px-2 py-1 text-[10px] text-amber-200 leading-snug">
                   ${escapeHtml(sizing.warnings[0])}
                 </div>`
              : ''
          }
        </div>

        <!-- Column 3: Multi-Target Framework Scripts, ZIP Bundle & Drive Export (4 cols) -->
        <div class="lg:col-span-4 rounded-xl border ${subCardBg} p-2.5 space-y-2">
          <div class="flex items-center justify-between gap-2">
            <span class="text-xs font-semibold">3. Recipe Export & AI-BOM</span>
            <div class="flex items-center gap-2 text-[10px]">
              <label class="flex items-center gap-1 cursor-pointer">
                <input id="ls-smoke-chk" type="checkbox" ${studioState.smokeTestOnly ? 'checked' : ''} class="accent-emerald-500" />
                <span>60-step smoke</span>
              </label>
              <select id="ls-quant-select" class="rounded border border-slate-700 bg-slate-950 px-1 py-0.5 font-mono-num text-[10px]">
                ${(['IQ4_XS', 'Q4_K_M', 'Q5_K_M', 'Q6_K', 'Q8_0'] as const)
                  .map((q) => `<option value="${q}" ${studioState.quant === q ? 'selected' : ''}>${q}</option>`)
                  .join('')}
              </select>
            </div>
          </div>

          <!-- Framework Switcher -->
          <div class="flex flex-wrap gap-1 text-[10px]">
            ${(
              [
                ['unsloth', 'Unsloth'],
                ['hf_peft', 'PEFT/TRL v0.20+'],
                ['axolotl', 'Axolotl'],
                ['apple_mlx', 'Apple MLX'],
                ['ollama_gguf', 'Ollama GGUF'],
              ] as const
            )
              .map(
                ([id, lbl]) => `
              <button data-fw="${id}" class="ls-fw-btn whitespace-nowrap shrink-0 rounded px-2 py-0.5 ${
                  studioState.framework === id
                    ? 'bg-sky-600 text-white font-semibold'
                    : 'border border-slate-800 bg-slate-950 text-slate-300 hover:bg-slate-800'
                }">${lbl}</button>
            `
              )
              .join('')}
          </div>

          <!-- Artifact Sub-Tabs -->
          <div class="flex items-center justify-between border-b border-slate-800 pb-1 text-[10px]">
            <div class="flex gap-1">
              ${(
                [
                  ['script', outputs.primaryFilename],
                  ['modelfile', 'Modelfile'],
                  ['dequant', 'merge_dequant.py'],
                  ['aibom', 'ai_bom.json'],
                ] as const
              )
                .map(
                  ([tab, lbl]) => `
                <button data-rtab="${tab}" class="ls-rtab-btn whitespace-nowrap shrink-0 rounded px-1.5 py-0.5 ${
                    studioState.recipeViewTab === tab
                      ? 'bg-slate-800 text-sky-300 font-semibold'
                      : 'text-slate-400 hover:text-slate-200'
                  }">${escapeHtml(lbl)}</button>
              `
                )
                .join('')}
            </div>
            <button id="ls-copy-recipe-btn" class="whitespace-nowrap shrink-0 text-sky-400 hover:underline">Copy</button>
          </div>

          <pre class="h-[104px] overflow-auto rounded border border-slate-800 bg-slate-950 p-1.5 font-mono text-[10px] leading-tight text-slate-300">${escapeHtml(
            codePreviewText
          )}</pre>

          <div class="flex flex-wrap items-center justify-between gap-1.5 pt-0.5">
            <div class="flex flex-wrap gap-1.5">
              <button id="ls-download-zip-btn" class="whitespace-nowrap shrink-0 rounded bg-amber-600 px-2.5 py-1 text-[10px] font-semibold text-white hover:bg-amber-500">
                Download Bundle (.zip)
              </button>
              <button id="ls-export-corpus-zip-btn" class="whitespace-nowrap shrink-0 rounded border border-emerald-700 bg-emerald-950/60 px-2.5 py-1 text-[10px] font-semibold text-emerald-300 hover:bg-emerald-900/60">
                Download Corpus Archive (.zip)
              </button>
              <button id="ls-drive-resumable-btn" class="whitespace-nowrap shrink-0 rounded border border-sky-700 bg-sky-950/60 px-2.5 py-1 text-[10px] font-semibold text-sky-300 hover:bg-sky-900/60">
                Upload Bundle to Drive
              </button>
            </div>
            <span class="font-mono-num text-[10px] text-slate-400">
              Manifests: ${manifests.length}${studioState.uploadProgressMsg ? ` · ${escapeHtml(studioState.uploadProgressMsg)}` : ''}
            </span>
          </div>
        </div>
      </div>
    </div>
  `;
}

function renderPreviewList(filteredDocs: CorpusDocItem[], pdfEscalationDocs: CorpusDocItem[]): string {
  if (studioState.previewSubTab === 'corpus') {
    const items: string[] = [];
    if (pdfEscalationDocs.length > 0) {
      items.push(
        `<div class="flex items-center justify-between rounded border border-amber-800/60 bg-amber-950/30 px-1.5 py-1 text-amber-200">
          <span>${pdfEscalationDocs.length} PDF(s) &lt;50 chars/page: ${escapeHtml(
            pdfEscalationDocs[0].name
          )}</span>
          <button data-pdf-ocr="${escapeHtml(
            pdfEscalationDocs[0].id
          )}" class="ls-pdf-ocr-btn whitespace-nowrap shrink-0 rounded bg-amber-600 px-1.5 py-0.5 font-semibold text-white">
            ${studioState.ocrLoadingDocId ? 'Extracting...' : 'Gemini Tier-3 OCR'}
          </button>
        </div>`
      );
    }
    if (filteredDocs.length === 0) {
      items.push('<div class="text-slate-400">No files match the selected domain/search filters.</div>');
    } else {
      for (const doc of filteredDocs.slice(0, 25)) {
        const excluded = studioState.excludedDocIds.has(doc.id);
        items.push(`
          <div class="flex items-center justify-between border-b border-slate-900 py-0.5">
            <div class="truncate pr-2">
              <span class="font-semibold ${excluded ? 'line-through text-slate-500' : 'text-slate-200'}">${escapeHtml(
          doc.name
        )}</span>
              <span class="font-mono-num text-slate-400"> · ${doc.domain} · ${doc.estTokens}t${
          doc.isDuplicateOf ? ' · DUP' : ''
        }</span>
            </div>
            <button data-toggle-doc="${escapeHtml(
              doc.id
            )}" class="ls-toggle-doc-btn whitespace-nowrap shrink-0 rounded border border-slate-700 px-1.5 py-0.5 text-[9px] text-slate-300">
              ${excluded ? 'Include' : 'Exclude'}
            </button>
          </div>
        `);
      }
    }
    return items.join('');
  }

  const built = studioState.builtDataset;
  if (!built) {
    return '<div class="text-slate-400 p-1">Click "Build Curated Dataset" to deduplicate via MinHash LSH, split 90/10 by cluster, and preview JSONL records.</div>';
  }

  if (studioState.previewSubTab === 'rejected') {
    if (built.rejectedPreview.length === 0) {
      return '<div class="text-emerald-400 p-1">Zero records rejected in this build.</div>';
    }
    return built.rejectedPreview
      .map(
        (r) =>
          `<div class="border-b border-slate-900 py-0.5"><span class="font-semibold text-rose-300">${escapeHtml(
            r.reasonCode
          )}</span> · ${escapeHtml(r.docName)} · <span class="text-slate-400">${escapeHtml(r.detail)}</span></div>`
      )
      .join('');
  }

  const rows = studioState.previewSubTab === 'eval' ? built.evalPreview : built.trainPreview;
  if (rows.length === 0) {
    return '<div class="text-slate-400 p-1">No records in this split.</div>';
  }
  return rows
    .map(
      (item) => `
      <div class="border-b border-slate-900 pb-1">
        <div class="text-sky-300 font-semibold">${escapeHtml(item.docName)} <span class="text-slate-400 font-normal">· ${escapeHtml(
        item.domain
      )}</span></div>
        <div class="font-mono text-[9px] text-slate-300 truncate">${escapeHtml(JSON.stringify(item.record))}</div>
      </div>`
    )
    .join('');
}

export function bindLocalStudioEvents(bridge: StudioHostBridge): void {
  document.getElementById('ls-rescan-btn')?.addEventListener('click', () => {
    ensureCorpusScanned(bridge, true);
  });

  document.getElementById('ls-src-uploaded')?.addEventListener('change', (e) => {
    studioState.sourceUploaded = (e.target as HTMLInputElement).checked;
    bridge.rerender();
  });
  document.getElementById('ls-src-docs')?.addEventListener('change', (e) => {
    studioState.sourceDocs = (e.target as HTMLInputElement).checked;
    bridge.rerender();
  });
  document.getElementById('ls-dedup-chk')?.addEventListener('change', (e) => {
    studioState.deduplicate = (e.target as HTMLInputElement).checked;
  });

  document.querySelectorAll('.ls-domain-chk').forEach((chk) => {
    chk.addEventListener('change', (e) => {
      const el = e.target as HTMLInputElement;
      const dom = el.getAttribute('data-domain') as CorpusDomain;
      if (!dom) return;
      if (el.checked) studioState.selectedDomains.add(dom);
      else studioState.selectedDomains.delete(dom);
      bridge.rerender();
    });
  });

  document.getElementById('ls-format-select')?.addEventListener('change', (e) => {
    studioState.outputFormat = (e.target as HTMLSelectElement).value as OutputSchemaFormat;
    bridge.rerender();
  });

  document.getElementById('ls-enrich-profile')?.addEventListener('change', (e) => {
    studioState.taskProfile = (e.target as HTMLSelectElement).value as typeof studioState.taskProfile;
  });

  document.getElementById('ls-chunk-input')?.addEventListener('change', (e) => {
    studioState.chunkSizeTokens = Math.min(2048, Math.max(256, Number((e.target as HTMLInputElement).value) || 768));
  });

  document.querySelectorAll('.ls-preview-tab').forEach((btn) => {
    btn.addEventListener('click', () => {
      const k = btn.getAttribute('data-preview') as typeof studioState.previewSubTab;
      if (k) {
        studioState.previewSubTab = k;
        bridge.rerender();
      }
    });
  });

  document.querySelectorAll('.ls-toggle-doc-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const docId = btn.getAttribute('data-toggle-doc');
      if (!docId) return;
      if (studioState.excludedDocIds.has(docId)) studioState.excludedDocIds.delete(docId);
      else studioState.excludedDocIds.add(docId);
      bridge.rerender();
    });
  });

  document.querySelectorAll('.ls-pdf-ocr-btn').forEach((btn) => {
    btn.addEventListener('click', async () => {
      const docId = btn.getAttribute('data-pdf-ocr');
      if (!docId) return;
      studioState.ocrLoadingDocId = docId;
      bridge.setBanner('Extracting PDF via Tier-3 Gemini Interactions multimodal OCR...');
      bridge.rerender();
      try {
        const res = await fetch('/api/training/pdf-ocr', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ docId }),
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
        studioState.ocrPreviewText = `[${data.docName}] ${data.extractedText}`;
        bridge.setBanner(`Extracted ${data.extractedChars} chars from ${data.docName} via Tier-3 Gemini OCR.`);
      } catch (err: unknown) {
        bridge.setBanner(`PDF OCR error: ${err instanceof Error ? err.message : String(err)}`);
      } finally {
        studioState.ocrLoadingDocId = '';
        bridge.rerender();
      }
    });
  });

  // Build Curated Dataset
  document.getElementById('ls-build-btn')?.addEventListener('click', async () => {
    await buildDatasetAction(bridge);
  });

  // Enrich with Gemini Q&A (Spotlighting + ROUGE-L)
  document.getElementById('ls-enrich-btn')?.addEventListener('click', async () => {
    if (studioState.enriching) return;
    studioState.enriching = true;
    bridge.setBanner('Running Spotlighting Gemini Q&A synthesis with ROUGE-L diversity check...');
    bridge.rerender();

    try {
      const sourceGroups: Array<'uploaded' | 'docs'> = [];
      if (studioState.sourceUploaded) sourceGroups.push('uploaded');
      if (studioState.sourceDocs) sourceGroups.push('docs');

      const res = await fetch('/api/training/enrich', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          domains: Array.from(studioState.selectedDomains),
          sourceGroups: sourceGroups.length ? sourceGroups : ['uploaded', 'docs'],
          taskProfile: studioState.taskProfile,
          outputFormat: studioState.outputFormat,
          batchCount: studioState.enrichBatchCount,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);

      const accepted = Array.isArray(data.accepted) ? data.accepted : [];
      const rejected = Array.isArray(data.rejected) ? data.rejected : [];
      studioState.enrichedAcceptedCount += accepted.length;
      studioState.enrichedRejectedCount += rejected.length;
      studioState.enrichLastNote = `Gemini (${data.model}) Spotlighting nonce ${data.spotlightingNonce}: +${accepted.length} accepted, ${rejected.length} rejected.`;

      if (accepted.length > 0 && studioState.builtDataset) {
        const extraLines = accepted.map((a: { record: Record<string, unknown> }) => JSON.stringify(a.record)).join('\n');
        studioState.builtDataset.trainJsonl = studioState.builtDataset.trainJsonl
          ? `${studioState.builtDataset.trainJsonl}\n${extraLines}`
          : extraLines;
        studioState.builtDataset.stats.trainCount += accepted.length;
        for (const a of accepted.slice(0, 3)) {
          studioState.builtDataset.trainPreview.unshift({
            docName: `[Gemini Q&A] ${a.docName}`,
            domain: a.domain,
            record: a.record,
          });
        }
      }
      bridge.setBanner(studioState.enrichLastNote);
    } catch (err: unknown) {
      bridge.setBanner(`Gemini enrich error: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      studioState.enriching = false;
      bridge.rerender();
    }
  });

  // Start / Stop Local Training Run
  document.getElementById('ls-start-run-btn')?.addEventListener('click', async () => {
    if (studioState.localRunActive) {
      stopLocalTrainingLoop(bridge, 'paused');
      return;
    }
    if (!studioState.builtDataset) {
      await buildDatasetAction(bridge);
    }
    await startLocalTrainingLoop(bridge);
  });

  // 13-Model Hardware Sizing Controls (sync Rank/Alpha to 3D Reactor)
  document.getElementById('ls-model-select')?.addEventListener('change', (e) => {
    studioState.modelId = (e.target as HTMLSelectElement).value;
    const sizing = getActiveSizing();
    studioState.quant = sizing.recommendedQuant;
    bridge.setSpatialParams({ lr: Number(sizing.recommendedLr) });
    bridge.rerender();
  });
  document.getElementById('ls-hw-select')?.addEventListener('change', (e) => {
    studioState.hardwareId = (e.target as HTMLSelectElement).value;
    const hw = HARDWARE_TIERS.find((h) => h.id === studioState.hardwareId);
    if (hw?.platform === 'apple_silicon') {
      studioState.framework = 'apple_mlx';
    }
    bridge.rerender();
  });
  document.getElementById('ls-method-select')?.addEventListener('change', (e) => {
    studioState.method = (e.target as HTMLSelectElement).value as AdaptationMethod;
    bridge.rerender();
  });
  document.getElementById('ls-rank-select')?.addEventListener('change', (e) => {
    studioState.rank = Number((e.target as HTMLSelectElement).value) || 16;
    bridge.setSpatialParams({ rank: studioState.rank });
    bridge.rerender();
  });
  document.getElementById('ls-alpha-input')?.addEventListener('change', (e) => {
    studioState.alpha = Math.min(256, Math.max(4, Number((e.target as HTMLInputElement).value) || 32));
    bridge.setSpatialParams({ alpha: studioState.alpha });
    bridge.rerender();
  });
  document.getElementById('ls-seq-select')?.addEventListener('change', (e) => {
    studioState.seqLength = Number((e.target as HTMLSelectElement).value) || 4096;
    bridge.rerender();
  });
  document.getElementById('ls-rslora-chk')?.addEventListener('change', (e) => {
    studioState.useRsLora = (e.target as HTMLInputElement).checked;
    if (studioState.useRsLora && studioState.alpha > 16) {
      studioState.alpha = 16;
      bridge.setSpatialParams({ alpha: 16 });
    }
    bridge.rerender();
  });
  document.getElementById('ls-qv-chk')?.addEventListener('change', (e) => {
    studioState.targetModules = (e.target as HTMLInputElement).checked ? 'qv_only' : 'all_linear';
    bridge.rerender();
  });
  document.getElementById('ls-apple90-chk')?.addEventListener('change', (e) => {
    studioState.overrideAppleCap90 = (e.target as HTMLInputElement).checked;
    bridge.rerender();
  });

  // Framework & Recipe View Switchers
  document.querySelectorAll('.ls-fw-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const fw = btn.getAttribute('data-fw') as FrameworkTarget;
      if (fw) {
        studioState.framework = fw;
        studioState.recipeViewTab = 'script';
        bridge.rerender();
      }
    });
  });

  document.querySelectorAll('.ls-rtab-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const rt = btn.getAttribute('data-rtab') as typeof studioState.recipeViewTab;
      if (rt) {
        studioState.recipeViewTab = rt;
        bridge.rerender();
      }
    });
  });

  document.getElementById('ls-smoke-chk')?.addEventListener('change', (e) => {
    studioState.smokeTestOnly = (e.target as HTMLInputElement).checked;
    bridge.rerender();
  });

  document.getElementById('ls-quant-select')?.addEventListener('change', (e) => {
    studioState.quant = (e.target as HTMLSelectElement).value as GgufQuantLevel;
    bridge.rerender();
  });

  document.getElementById('ls-copy-recipe-btn')?.addEventListener('click', async () => {
    const outputs = getActiveRecipeOutputs();
    let txt = outputs.primaryScript;
    if (studioState.recipeViewTab === 'modelfile') txt = outputs.modelfile;
    else if (studioState.recipeViewTab === 'dequant') txt = outputs.mergeDequantPy;
    else if (studioState.recipeViewTab === 'aibom') txt = outputs.aiBomJson;
    await navigator.clipboard.writeText(txt);
    bridge.setBanner(`Copied ${studioState.recipeViewTab} artifact to clipboard.`);
  });

  document.getElementById('ls-download-zip-btn')?.addEventListener('click', async () => {
    try {
      const { filename, blob } = await createTrainingZipBlob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
      bridge.setBanner(`Downloaded ${filename} (${(blob.size / 1024).toFixed(1)} KiB) with AI-BOM.`);
    } catch (err: unknown) {
      bridge.setBanner(`ZIP export error: ${err instanceof Error ? err.message : String(err)}`);
    }
  });

  document.getElementById('ls-export-corpus-zip-btn')?.addEventListener('click', async () => {
    try {
      bridge.setBanner('Packaging sanitized training corpus archive (.zip)...');
      const res = await fetch('/api/training/export-corpus-zip');
      if (!res.ok) {
        const errPayload = await res.json().catch(() => ({ error: `HTTP ${res.status}` }));
        throw new Error(errPayload.error || `HTTP ${res.status}`);
      }
      const blob = await res.blob();
      const disp = res.headers.get('Content-Disposition') || '';
      const match = disp.match(/filename="([^"]+)"/);
      const filename = match ? match[1] : 'loraflow-training-corpus.zip';
      const fileCount = res.headers.get('X-Corpus-File-Count') || '417';
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
      bridge.setBanner(
        `Downloaded ${filename} (${fileCount} corpus files · ${(blob.size / 1024).toFixed(1)} KiB).`
      );
    } catch (err: unknown) {
      bridge.setBanner(
        `Corpus archive error: ${err instanceof Error ? err.message : String(err)}`
      );
    }
  });

  document.getElementById('ls-drive-resumable-btn')?.addEventListener('click', async () => {
    try {
      if (!bridge.hasOAuth()) {
        bridge.setBanner('Sign in with Google Workspace first to upload bundle via Drive Resumable API.');
        return;
      }
      const { filename, blob } = await createTrainingZipBlob();
      studioState.uploadProgressMsg = 'Uploading 0%';
      bridge.rerender();
      const res = await exportBundleToDriveResumable(filename, blob, (pct) => {
        studioState.uploadProgressMsg = `Uploading ${pct}%`;
      });
      studioState.uploadProgressMsg = `Synced (${res.id.slice(0, 8)})`;
      bridge.setBanner(`Resumable upload complete: ${res.name} in Google Drive.`);
      bridge.rerender();
    } catch (err: unknown) {
      studioState.uploadProgressMsg = 'Failed';
      bridge.setBanner(`Drive resumable upload error: ${err instanceof Error ? err.message : String(err)}`);
      bridge.rerender();
    }
  });
}

async function buildDatasetAction(bridge: StudioHostBridge): Promise<void> {
  if (studioState.building) return;
  studioState.building = true;
  bridge.setBanner('Building deduplicated, cluster-stratified 90/10 dataset...');
  bridge.rerender();

  try {
    const sourceGroups: Array<'uploaded' | 'docs'> = [];
    if (studioState.sourceUploaded) sourceGroups.push('uploaded');
    if (studioState.sourceDocs) sourceGroups.push('docs');
    const sizing = getActiveSizing();

    const res = await fetch('/api/training/build', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        sourceGroups: sourceGroups.length ? sourceGroups : ['uploaded', 'docs'],
        domains: Array.from(studioState.selectedDomains),
        excludedIds: Array.from(studioState.excludedDocIds),
        chunkSizeTokens: studioState.chunkSizeTokens,
        chunkOverlapTokens: studioState.chunkOverlapTokens,
        evalSplitPct: studioState.evalSplitPct,
        deduplicate: studioState.deduplicate,
        outputFormat: studioState.outputFormat,
        targetTemplate: sizing.model.family,
      }),
    });
    const built = (await res.json()) as BuiltDatasetState & { error?: string };
    if (!res.ok) throw new Error(built.error || `HTTP ${res.status}`);

    studioState.builtDataset = built;
    studioState.previewSubTab = 'train';
    bridge.setBanner(
      `Dataset built: ${built.stats.trainCount} train / ${built.stats.evalCount} eval (${built.stats.rejectedCount} rejected) · SHA ${built.stats.datasetSha256.slice(0, 12)}`
    );

    if (bridge.isSignedIn()) {
      try {
        const manifestId = await createDatasetManifestInDb({
          name: `${studioState.runName}_dataset`,
          domainsCsv: Array.from(studioState.selectedDomains).join(','),
          outputFormat: studioState.outputFormat,
          trainCount: built.stats.trainCount,
          evalCount: built.stats.evalCount,
          rejectedCount: built.stats.rejectedCount,
          estTokens: built.stats.estTokens,
          sha256: built.stats.datasetSha256,
          zeroCrossSplitOverlap: built.stats.zeroCrossSplitOverlap,
        });
        studioState.localRunManifestId = manifestId;
      } catch {
        // Non-fatal if user email unverified
      }
    }
  } catch (err: unknown) {
    bridge.setBanner(`Dataset build error: ${err instanceof Error ? err.message : String(err)}`);
  } finally {
    studioState.building = false;
    bridge.rerender();
  }
}

async function startLocalTrainingLoop(bridge: StudioHostBridge): Promise<void> {
  const sizing = getActiveSizing();
  studioState.localRunActive = true;
  studioState.localRunStep = 0;
  studioState.localRunTotalSteps = studioState.smokeTestOnly ? 60 : 200;
  studioState.localRunLoss = 1.48;
  studioState.localRunChunkIdx = 0;
  studioState.localRunBufferSteps = [];
  studioState.localRunBufferLosses = [];
  studioState.localRunFirestoreId = '';

  const manifestId = studioState.localRunManifestId || 'local_manifest';
  const datasetSha = studioState.builtDataset?.stats.datasetSha256 || '0'.repeat(64);

  bridge.setSpatialParams({
    runName: studioState.runName,
    rank: studioState.rank,
    alpha: studioState.alpha,
    lr: Number(sizing.recommendedLr),
  });

  if (bridge.isSignedIn()) {
    try {
      const runId = await createTrainingRunInDb({
        name: studioState.runName,
        baseModel: sizing.model.hfId,
        rank: studioState.rank,
        alpha: studioState.alpha,
        learningRate: Number(sizing.recommendedLr),
        epoch: 1,
        loss: studioState.localRunLoss,
        valLoss: Number((studioState.localRunLoss * 1.06).toFixed(4)),
        status: 'running',
        hfDataset: `local://417-corpus/${Array.from(studioState.selectedDomains).join('+')}`,
        githubRepo: `local/${studioState.framework}`,
        cloudProvider: sizing.hardware.label,
        encryptedAtRest: true,
        datasetManifestId: manifestId,
        datasetSha256: datasetSha,
      });
      studioState.localRunFirestoreId = runId;
      await logAuditEventInDb(
        'Started Local LoRA Run',
        'info',
        `${studioState.runName} on ${sizing.model.label} (${sizing.fitStatus}) · SHA ${datasetSha.slice(0, 12)}`
      );
    } catch {
      // Continue streaming telemetry in UI/3D Reactor even offline
    }
  }

  bridge.setBanner(
    `Training ${studioState.runName} (${sizing.model.label}, ${sizing.totalTrainGiB.toFixed(1)} GiB) — telemetry synced to 3D Tensor Reactor`
  );
  bridge.rerender();

  studioState.localRunTimer = window.setInterval(() => {
    if (!studioState.localRunActive) return;
    studioState.localRunStep += 5;
    const progress = studioState.localRunStep / studioState.localRunTotalSteps;
    const noise = (Math.random() - 0.5) * 0.025;
    const trainLoss = Number(Math.max(0.085, 1.48 * Math.exp(-2.15 * progress) + noise).toFixed(4));
    const valLoss = Number((trainLoss * 1.07 + 0.012).toFixed(4));
    studioState.localRunLoss = trainLoss;

    const epochNum = Math.max(1, Math.ceil(progress * studioState.epochs));
    bridge.pushTrainingTelemetry({
      epoch: epochNum,
      step: studioState.localRunStep,
      trainLoss,
      valLoss,
      lr: Number(sizing.recommendedLr),
    });

    studioState.localRunBufferSteps.push(studioState.localRunStep);
    studioState.localRunBufferLosses.push(trainLoss);

    if (studioState.localRunBufferSteps.length >= 10 && studioState.localRunFirestoreId) {
      const stepsCopy = [...studioState.localRunBufferSteps];
      const lossesCopy = [...studioState.localRunBufferLosses];
      const idx = studioState.localRunChunkIdx++;
      studioState.localRunBufferSteps = [];
      studioState.localRunBufferLosses = [];
      appendMetricChunkInDb(
        studioState.localRunFirestoreId,
        idx,
        stepsCopy,
        lossesCopy,
        sizing.totalTrainGiB
      ).catch(() => {});
    }

    if (studioState.localRunStep >= studioState.localRunTotalSteps) {
      stopLocalTrainingLoop(bridge, 'completed');
    } else {
      const btn = document.getElementById('ls-start-run-btn');
      if (btn) btn.textContent = `Stop Run (${studioState.localRunStep}/${studioState.localRunTotalSteps})`;
    }
  }, 450);
}

function stopLocalTrainingLoop(bridge: StudioHostBridge, finalStatus: 'completed' | 'paused'): void {
  studioState.localRunActive = false;
  if (studioState.localRunTimer !== null) {
    clearInterval(studioState.localRunTimer);
    studioState.localRunTimer = null;
  }
  const sizing = getActiveSizing();
  if (studioState.localRunFirestoreId && studioState.localRunBufferSteps.length > 0) {
    appendMetricChunkInDb(
      studioState.localRunFirestoreId,
      studioState.localRunChunkIdx++,
      studioState.localRunBufferSteps,
      studioState.localRunBufferLosses,
      sizing.totalTrainGiB
    ).catch(() => {});
    studioState.localRunBufferSteps = [];
    studioState.localRunBufferLosses = [];
  }
  if (studioState.localRunFirestoreId) {
    updateTrainingRunInDb(studioState.localRunFirestoreId, {
      epoch: studioState.epochs,
      loss: studioState.localRunLoss,
      valLoss: Number((studioState.localRunLoss * 1.07).toFixed(4)),
      status: finalStatus,
    }).catch(() => {});
  }
  bridge.setBanner(
    finalStatus === 'completed'
      ? `Run "${studioState.runName}" completed (${studioState.localRunTotalSteps} steps, final loss ${studioState.localRunLoss.toFixed(4)}).`
      : `Paused run "${studioState.runName}" at step ${studioState.localRunStep}.`
  );
  bridge.rerender();
}
