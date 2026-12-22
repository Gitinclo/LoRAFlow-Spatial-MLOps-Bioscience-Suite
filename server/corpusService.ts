import { Worker } from 'node:worker_threads';
import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import JSZip from 'jszip';
import type {
  BuildDatasetOptions,
  ChunkRecord,
  CorpusDocumentMeta,
  CorpusDomain,
} from './corpusWorker';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const WORKSPACE_ROOT = path.resolve(__dirname, '..');

export interface CorpusScanResult {
  summary: {
    totalFiles: number;
    uploadedCount: number;
    docsCount: number;
    duplicateFiles: number;
    pdfNeedsEscalation: number;
    totalEstTokens: number;
    domainCounts: Record<CorpusDomain, number>;
  };
  documents: CorpusDocumentMeta[];
}

async function realpathIfExists(dirPath: string): Promise<string | null> {
  try {
    const stat = await fs.stat(dirPath);
    if (!stat.isDirectory()) return null;
    return await fs.realpath(dirPath);
  } catch {
    return null;
  }
}

export async function getPermittedRoots(): Promise<{ uploaded: string | null; docs: string | null }> {
  const uploaded = await realpathIfExists(path.join(WORKSPACE_ROOT, 'public', 'assets', 'aistudio'));
  const docs = await realpathIfExists(path.join(WORKSPACE_ROOT, 'docs'));
  return { uploaded, docs };
}

/**
 * Strict CWE-22 path confinement validator rejecting null bytes, traversal segments,
 * double-URL encoding, sibling-prefix tricks, and out-of-root symlinks.
 */
export async function assertSafePathInsideRoot(
  userInput: string,
  canonicalRoot: string
): Promise<string> {
  if (!userInput || userInput.includes('\0')) {
    throw new Error('Invalid path: null byte or empty path rejected.');
  }
  const decodedOnce = decodeURIComponent(userInput);
  if (decodedOnce.includes('%') || decodedOnce.includes('..') || path.isAbsolute(decodedOnce)) {
    throw new Error('Invalid path: traversal, double-encoding, or absolute path rejected.');
  }
  if (/^[a-zA-Z]:/.test(decodedOnce) || decodedOnce.startsWith('\\\\')) {
    throw new Error('Invalid path: drive-letter or UNC path rejected.');
  }
  const candidate = path.resolve(canonicalRoot, decodedOnce);
  if (!candidate.startsWith(canonicalRoot + path.sep)) {
    throw new Error('Access denied: resolved candidate escapes root boundary.');
  }
  const realCandidate = await fs.realpath(candidate);
  if (!realCandidate.startsWith(canonicalRoot + path.sep)) {
    throw new Error('Access denied: symlink target escapes root boundary.');
  }
  return realCandidate;
}

function runCorpusWorker<T>(workerData: Record<string, unknown>): Promise<T> {
  return new Promise((resolve, reject) => {
    const workerPath = path.join(__dirname, 'corpusWorker.ts');
    const worker = new Worker(workerPath, {
      workerData,
      execArgv: process.execArgv,
    });
    let settled = false;
    worker.on('message', (msg: { ok: boolean; error?: string } & T) => {
      if (settled) return;
      settled = true;
      if (!msg.ok) {
        reject(new Error(msg.error || 'Corpus worker failed'));
      } else {
        resolve(msg);
      }
    });
    worker.on('error', (err) => {
      if (!settled) {
        settled = true;
        reject(err);
      }
    });
    worker.on('exit', (code) => {
      if (!settled && code !== 0) {
        settled = true;
        reject(new Error(`Corpus worker exited with code ${code}`));
      }
    });
  });
}

let cachedScan: CorpusScanResult | null = null;
let opaqueDocIndex = new Map<string, CorpusDocumentMeta>();

export async function scanCorpusCached(forceRefresh = false): Promise<CorpusScanResult> {
  if (cachedScan && !forceRefresh) {
    return cachedScan;
  }
  const roots = await getPermittedRoots();
  const res = await runCorpusWorker<CorpusScanResult>({
    action: 'scan',
    roots,
  });
  cachedScan = {
    summary: res.summary,
    documents: res.documents,
  };
  opaqueDocIndex = new Map(res.documents.map((d) => [d.id, d]));
  return cachedScan;
}

export function getDocumentMetaByOpaqueId(docId: string): CorpusDocumentMeta | undefined {
  return opaqueDocIndex.get(docId);
}

export async function buildCuratedDataset(options: BuildDatasetOptions) {
  const roots = await getPermittedRoots();
  return await runCorpusWorker<{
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
    trainPreview: unknown[];
    evalPreview: unknown[];
    rejectedPreview: unknown[];
    trainJsonl: string;
    evalJsonl: string;
    rejectedJsonl: string;
  }>({
    action: 'build',
    roots,
    buildOptions: options,
  });
}

export async function getChunksForEnrichment(
  domains: CorpusDomain[],
  sourceGroups: Array<'uploaded' | 'docs'>,
  limit = 6,
  chunkSizeTokens = 768
): Promise<ChunkRecord[]> {
  const roots = await getPermittedRoots();
  const res = await runCorpusWorker<{ chunks: ChunkRecord[] }>({
    action: 'getChunks',
    roots,
    chunkRequest: {
      domains,
      sourceGroups,
      limit,
      chunkSizeTokens,
    },
  });
  return res.chunks;
}

/**
 * Computes word-level ROUGE-L F1 similarity for Self-Instruct prompt deduplication (threshold 0.7).
 */
export function computeRougeLF1(a: string, b: string): number {
  const tokA = a
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, ' ')
    .split(/\s+/)
    .filter(Boolean);
  const tokB = b
    .toLowerCase()
    .replace(/[^a-z0-9\s]/g, ' ')
    .split(/\s+/)
    .filter(Boolean);
  if (tokA.length === 0 || tokB.length === 0) return 0;

  const m = tokA.length;
  const n = tokB.length;
  let prev = new Uint16Array(n + 1);
  let curr = new Uint16Array(n + 1);

  for (let i = 1; i <= m; i++) {
    for (let j = 1; j <= n; j++) {
      if (tokA[i - 1] === tokB[j - 1]) {
        curr[j] = prev[j - 1] + 1;
      } else {
        curr[j] = prev[j] > curr[j - 1] ? prev[j] : curr[j - 1];
      }
    }
    const tmp = prev;
    prev = curr;
    curr = tmp;
    curr.fill(0);
  }

  const lcs = prev[n];
  if (lcs === 0) return 0;
  const prec = lcs / m;
  const rec = lcs / n;
  return (2 * prec * rec) / (prec + rec);
}

/**
 * Packages all indexed corpus documents (uploaded assets + docs/) alongside a JSON manifest
 * and local Git restoration instructions into a compressed ZIP archive.
 */
export async function buildCorpusArchiveZip(): Promise<{
  filename: string;
  buffer: Buffer;
  fileCount: number;
}> {
  const scan = await scanCorpusCached(false);
  const roots = await getPermittedRoots();
  const zip = new JSZip();

  let added = 0;
  const manifestEntries: Array<{
    id: string;
    relPath: string;
    sourceGroup: 'uploaded' | 'docs';
    domain: CorpusDomain;
    byteSize: number;
    estTokens: number;
    sha256: string;
  }> = [];

  for (const doc of scan.documents) {
    let safePath: string | null = null;
    if (doc.sourceGroup === 'uploaded' && roots.uploaded) {
      const rel = doc.relPath.replace(/^public\/assets\/aistudio\//, '');
      safePath = await assertSafePathInsideRoot(rel, roots.uploaded);
    } else if (doc.sourceGroup === 'docs' && roots.docs) {
      const rel = doc.relPath.replace(/^docs\//, '');
      safePath = await assertSafePathInsideRoot(rel, roots.docs);
    }
    if (!safePath) continue;

    const bytes = await fs.readFile(safePath);
    zip.file(doc.relPath, bytes);
    added++;
    manifestEntries.push({
      id: doc.id,
      relPath: doc.relPath,
      sourceGroup: doc.sourceGroup,
      domain: doc.domain,
      byteSize: doc.byteSize,
      estTokens: doc.estTokens,
      sha256: doc.sha256,
    });
  }

  zip.file(
    'corpus-manifest.json',
    JSON.stringify(
      {
        generatedAt: new Date().toISOString(),
        summary: scan.summary,
        archivedFiles: added,
        documents: manifestEntries,
      },
      null,
      2
    )
  );

  zip.file(
    'CORPUS_RESTORE.md',
    [
      '# LoRAFlow Training Corpus Archive',
      '',
      `Contains **${added}** sanitized corpus files (\`${scan.summary.uploadedCount}\` uploaded assets + \`${scan.summary.docsCount}\` docs Markdown files).`,
      '',
      '## Restore Into a Fresh Local Clone',
      '```bash',
      'unzip loraflow-training-corpus.zip -d ./loraflow-repo',
      '```',
      '',
      '## Optional: Force-Push Corpus to a Dedicated Git Branch',
      'Because `public/assets/aistudio/` and `docs/` are ignored in `.gitignore` so AI Studio GitHub commits stay compact, use `-f` only if you want to archive the corpus in a separate branch:',
      '```bash',
      'git checkout -b corpus-archive',
      'git add -f public/assets/aistudio docs',
      'git commit -m "Archive 417-file sanitized training corpus"',
      'git push -u origin corpus-archive',
      '```',
      '',
    ].join('\n')
  );

  const buffer = await zip.generateAsync({
    type: 'nodebuffer',
    compression: 'DEFLATE',
    compressionOptions: { level: 6 },
  });

  const stamp = new Date().toISOString().slice(0, 10);
  return {
    filename: `loraflow-training-corpus-${added}-${stamp}.zip`,
    buffer,
    fileCount: added,
  };
}

