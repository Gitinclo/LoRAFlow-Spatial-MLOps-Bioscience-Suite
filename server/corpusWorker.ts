import { parentPort, workerData } from 'node:worker_threads';
import fs from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
import { extractText, getDocumentProxy } from 'unpdf';

export type CorpusDomain =
  | 'ai_lora'
  | 'bioscience_xr'
  | 'media_compliance'
  | 'cultivation_rpg'
  | 'mobile_fintech'
  | 'security_monorepo';

export interface ExtractionCoverage {
  totalPages: number;
  charsPerPage: number;
  parserTier: 'utf8-direct' | 'unpdf-tier1' | 'pdf-needs-tier2-ocr';
  needsEscalation: boolean;
}

export interface CorpusDocumentMeta {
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
  extractionCoverage: ExtractionCoverage;
  clusterId: string;
  isDuplicateOf: string | null;
  excludedBoilerplate: boolean;
  preview: string;
}

export interface ChunkRecord {
  chunkId: string;
  docId: string;
  docName: string;
  domain: CorpusDomain;
  sourceGroup: 'uploaded' | 'docs';
  headingPath: string;
  text: string;
  charCount: number;
  estTokens: number;
  clusterId: string;
  paraSha256: string;
}

export interface BuildDatasetOptions {
  sourceGroups: Array<'uploaded' | 'docs'>;
  domains: CorpusDomain[];
  excludedIds: string[];
  chunkSizeTokens: number;
  chunkOverlapTokens: number;
  evalSplitPct: number;
  deduplicate: boolean;
  proseJaccard: number;
  codeJaccard: number;
  outputFormat:
    | 'prompt_completion'
    | 'messages_chatml'
    | 'sharegpt'
    | 'alpaca'
    | 'mlx_jsonl';
  targetTemplate: 'llama3' | 'llama4' | 'qwen3' | 'gemma3';
  maxDocs?: number;
}

export interface FormattedExample {
  split: 'train' | 'eval';
  domain: CorpusDomain;
  docId: string;
  docName: string;
  clusterId: string;
  chunkId: string;
  record: Record<string, unknown>;
}

export interface RejectedRecord {
  docId: string;
  docName: string;
  reasonCode: 'BOILERPLATE' | 'TOO_SHORT' | 'EXACT_DUPLICATE' | 'NEAR_DUPLICATE' | 'LOW_COVERAGE';
  detail: string;
}

interface IndexedEntry {
  meta: CorpusDocumentMeta;
  canonicalPath: string;
  rawText: string;
}

interface WorkerPayload {
  action: 'scan' | 'build' | 'getChunks';
  roots: {
    uploaded: string | null;
    docs: string | null;
  };
  buildOptions?: BuildDatasetOptions;
  chunkRequest?: {
    domains: CorpusDomain[];
    sourceGroups: Array<'uploaded' | 'docs'>;
    limit: number;
    chunkSizeTokens: number;
  };
}

const DOMAIN_LABELS: Record<CorpusDomain, string> = {
  ai_lora: 'AI & LoRA Scaling',
  bioscience_xr: 'Bioscience & Spatial XR',
  media_compliance: '4K Media & Compliance',
  cultivation_rpg: 'Cultivation RPG Lore',
  mobile_fintech: 'Mobile & FinTech',
  security_monorepo: 'Security & Monorepo',
};

const CODE_EXTENSIONS = new Set(['.sol', '.ps1', '.ts', '.tsx', '.js', '.py', '.json']);

// Deterministic seeded PRNG for MinHash LSH (112 hashes = 14 bands x 8 rows)
const NUM_HASHES = 112;
const BANDS = 14;
const ROWS = 8;
const PRIME = 4294967311;

const HASH_A: number[] = [];
const HASH_B: number[] = [];
for (let i = 0; i < NUM_HASHES; i++) {
  // LCG deterministic constants
  HASH_A.push(((i * 2654435761 + 1013904223) >>> 0) | 1);
  HASH_B.push(((i * 2246822519 + 3266489917) >>> 0) | 1);
}

function normalizeText(input: string): string {
  return input
    .replace(/\r\n/g, '\n')
    .replace(/\r/g, '\n')
    .replace(/[ \t]+\n/g, '\n')
    .replace(/\n{3,}/g, '\n\n')
    .trim();
}

function sha256Hex(text: string): string {
  return crypto.createHash('sha256').update(text, 'utf8').digest('hex');
}

function estimateTokens(text: string): number {
  return Math.max(1, Math.ceil(text.length / 3.8));
}

function detectDomain(relPath: string, name: string, sample: string): CorpusDomain {
  const lower = `${relPath}/${name}`.toLowerCase();
  if (lower.startsWith('docs/runs/') || lower.startsWith('docs/checkpoints/') || lower.startsWith('docs/api-reference/')) {
    return 'ai_lora';
  }
  if (lower.startsWith('docs/bioscience/') || lower.startsWith('docs/spatial-xr/')) {
    return 'bioscience_xr';
  }
  if (lower.startsWith('docs/security-compliance/') || lower.startsWith('docs/workspace/')) {
    return 'security_monorepo';
  }

  if (
    lower.includes('ai_parameters') ||
    lower.includes('loraflow') ||
    lower.includes('lora') ||
    lower.includes('qlora') ||
    lower.includes('openapi') ||
    lower.includes('upgrade_quick_reference') ||
    lower.includes('leo_ai_studio') ||
    lower.includes('research_report') ||
    lower.includes('applet_access_history')
  ) {
    return 'ai_lora';
  }
  if (
    lower.includes('cultivation') ||
    lower.includes('mmorpg') ||
    lower.includes('history_') ||
    lower.includes('what_happened') ||
    lower.includes('can_you_build') ||
    lower.includes('okay') ||
    lower.includes('yes_3c5f') ||
    lower.includes('22_18')
  ) {
    return 'cultivation_rpg';
  }
  if (
    lower.includes('creatorpulse') ||
    lower.includes('below_is_a_drop-in') ||
    lower.includes('sk5yn') ||
    lower.includes('steel_heat') ||
    lower.includes('saas_monetization') ||
    lower.includes('product_overview') ||
    lower.includes('high-security')
  ) {
    return 'media_compliance';
  }
  if (
    lower.includes('pulsenet') ||
    lower.includes('speed-test') ||
    lower.includes('speed_test') ||
    lower.includes('crestlend') ||
    lower.includes('loan') ||
    lower.includes('android_ram') ||
    lower.includes('mainactivity') ||
    lower.includes('memoryandstorage') ||
    lower.includes('proguard') ||
    lower.includes('fine_tune') ||
    lower.includes('adb') ||
    lower.includes('subcricption') ||
    lower.includes('subscription') ||
    lower.includes('roommigration') ||
    lower.includes('mytoken.sol') ||
    lower.includes('setup_lending') ||
    lower.includes('what_can_implement') ||
    lower.includes('what_you_think') ||
    lower.includes('would_you_like') ||
    lower.includes('share_your_pulsenet') ||
    lower.includes('design_a_concrete') ||
    lower.includes('create_a_phased') ||
    lower.includes('yes__draft') ||
    lower.includes('yes_draft')
  ) {
    return 'mobile_fintech';
  }
  if (
    lower.includes('audit') ||
    lower.includes('monorepo') ||
    lower.includes('comprehensive_guide') ||
    lower.includes('security') ||
    lower.includes('github') ||
    lower.includes('md_list') ||
    lower.includes('30-repository') ||
    lower.includes('batch_30') ||
    lower.includes('git_lfs') ||
    lower.includes('dummy_environment') ||
    lower.includes('path-filtered') ||
    lower.includes('history-preserving') ||
    lower.includes('root_ai_agent') ||
    lower.includes('root_monorepo') ||
    lower.includes('unified_') ||
    lower.includes('ultimate_monorepo') ||
    lower.includes('draft_a_root') ||
    lower.includes('review_implementation') ||
    lower.includes('convert_this_full') ||
    lower.includes('generate_a_structured') ||
    lower.includes('full_audit')
  ) {
    return 'security_monorepo';
  }

  const snippet = sample.slice(0, 1200).toLowerCase();
  if (snippet.includes('cultivation') || snippet.includes('qi') || snippet.includes('sect') || snippet.includes('realm')) {
    return 'cultivation_rpg';
  }
  if (snippet.includes('lora') || snippet.includes('qlora') || snippet.includes('gguf') || snippet.includes('transformer')) {
    return 'ai_lora';
  }
  if (snippet.includes('alphafold') || snippet.includes('uniprot') || snippet.includes('plddt')) {
    return 'bioscience_xr';
  }
  if (snippet.includes('ffmpeg') || snippet.includes('120 fps') || snippet.includes('c2pa') || snippet.includes('eu ai act')) {
    return 'media_compliance';
  }
  if (snippet.includes('android') || snippet.includes('loan') || snippet.includes('kotlin') || snippet.includes('pulsenet')) {
    return 'mobile_fintech';
  }
  return 'security_monorepo';
}

function fnv1a32(str: string): number {
  let hash = 0x811c9dc5;
  for (let i = 0; i < str.length; i++) {
    hash ^= str.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193);
  }
  return hash >>> 0;
}

function computeMinHashSignature(text: string): Uint32Array {
  const sig = new Uint32Array(NUM_HASHES);
  sig.fill(0xffffffff);
  const words = text
    .toLowerCase()
    .replace(/[^a-z0-9_\s]/g, ' ')
    .split(/\s+/)
    .filter(Boolean);

  if (words.length < 5) {
    const h = fnv1a32(words.join(' ') || text.slice(0, 64));
    for (let i = 0; i < NUM_HASHES; i++) {
      sig[i] = ((HASH_A[i] * h + HASH_B[i]) % PRIME) >>> 0;
    }
    return sig;
  }

  const maxShingles = Math.min(words.length - 4, 450);
  for (let w = 0; w < maxShingles; w++) {
    const shingle = `${words[w]} ${words[w + 1]} ${words[w + 2]} ${words[w + 3]} ${words[w + 4]}`;
    const hv = fnv1a32(shingle);
    for (let i = 0; i < NUM_HASHES; i++) {
      const val = ((HASH_A[i] * hv + HASH_B[i]) % PRIME) >>> 0;
      if (val < sig[i]) sig[i] = val;
    }
  }
  return sig;
}

function estimateJaccard(a: Uint32Array, b: Uint32Array): number {
  let equal = 0;
  for (let i = 0; i < NUM_HASHES; i++) {
    if (a[i] === b[i]) equal++;
  }
  return equal / NUM_HASHES;
}

async function walkDirectoryConfined(
  canonicalRoot: string,
  basePrefix: string,
  out: Array<{ canonicalPath: string; relPath: string; name: string }>
) {
  const entries = await fs.readdir(canonicalRoot, { withFileTypes: true });
  for (const entry of entries) {
    if (entry.name.startsWith('.')) {
      continue;
    }
    const candidate = path.join(canonicalRoot, entry.name);
    const resolved = await fs.realpath(candidate);
    if (!resolved.startsWith(canonicalRoot + path.sep) && resolved !== canonicalRoot) {
      continue; // Confine strictly against symlink escapes
    }
    const rel = `${basePrefix}/${entry.name}`;
    if (entry.isDirectory()) {
      await walkDirectoryConfined(resolved, rel, out);
    } else if (entry.isFile()) {
      out.push({ canonicalPath: resolved, relPath: rel, name: entry.name });
    }
  }
}

async function readCorpusText(
  canonicalPath: string,
  ext: string
): Promise<{ text: string; coverage: ExtractionCoverage }> {
  if (ext === '.pdf') {
    const buffer = await fs.readFile(canonicalPath);
    const uint8 = new Uint8Array(buffer);
    try {
      const pdf = await getDocumentProxy(uint8);
      const { totalPages, text } = await extractText(pdf, { mergePages: true });
      const cleaned = normalizeText(typeof text === 'string' ? text : String(text || ''));
      const pages = Math.max(1, totalPages || 1);
      const charsPerPage = Math.round(cleaned.length / pages);
      const needsEscalation = charsPerPage < 50;
      return {
        text: cleaned,
        coverage: {
          totalPages: pages,
          charsPerPage,
          parserTier: needsEscalation ? 'pdf-needs-tier2-ocr' : 'unpdf-tier1',
          needsEscalation,
        },
      };
    } catch {
      return {
        text: '',
        coverage: {
          totalPages: 1,
          charsPerPage: 0,
          parserTier: 'pdf-needs-tier2-ocr',
          needsEscalation: true,
        },
      };
    }
  }

  const raw = await fs.readFile(canonicalPath, 'utf8');
  const cleaned = normalizeText(raw);
  return {
    text: cleaned,
    coverage: {
      totalPages: 1,
      charsPerPage: cleaned.length,
      parserTier: 'utf8-direct',
      needsEscalation: false,
    },
  };
}

function stripFrontmatter(md: string): string {
  if (md.startsWith('---\n')) {
    const end = md.indexOf('\n---\n', 4);
    if (end !== -1 && end < 1200) {
      return md.slice(end + 5).trim();
    }
  }
  return md;
}

function chunkMarkdownHeaderTree(
  doc: CorpusDocumentMeta,
  rawText: string,
  chunkSizeTokens: number,
  overlapTokens: number
): ChunkRecord[] {
  const body = stripFrontmatter(rawText);
  const lines = body.split('\n');
  const sections: Array<{ headingPath: string; content: string }> = [];
  const stack: string[] = [];
  let currentLines: string[] = [];

  const flush = () => {
    const content = currentLines.join('\n').trim();
    if (content.length >= 40) {
      sections.push({
        headingPath: stack.length ? stack.join(' > ') : doc.name,
        content,
      });
    }
    currentLines = [];
  };

  for (const line of lines) {
    const m = /^(#{1,3})\s+(.+)$/.exec(line);
    if (m) {
      flush();
      const level = m[1].length;
      const title = m[2].trim();
      stack.splice(level - 1);
      stack[level - 1] = title;
      currentLines.push(line);
    } else {
      currentLines.push(line);
    }
  }
  flush();

  const maxChars = Math.max(400, chunkSizeTokens * 3.8);
  const overlapChars = Math.min(Math.floor(maxChars * 0.4), overlapTokens * 3.8);
  const chunks: ChunkRecord[] = [];
  let idx = 0;

  for (const sec of sections) {
    if (sec.content.length <= maxChars) {
      const text = `[Context: ${sec.headingPath}]\n${sec.content}`;
      chunks.push({
        chunkId: `${doc.id}_c${idx++}`,
        docId: doc.id,
        docName: doc.name,
        domain: doc.domain,
        sourceGroup: doc.sourceGroup,
        headingPath: sec.headingPath,
        text,
        charCount: text.length,
        estTokens: estimateTokens(text),
        clusterId: doc.clusterId,
        paraSha256: sha256Hex(normalizeText(sec.content)),
      });
    } else {
      let start = 0;
      while (start < sec.content.length) {
        let end = Math.min(sec.content.length, Math.floor(start + maxChars));
        if (end < sec.content.length) {
          const nl = sec.content.lastIndexOf('\n', end);
          if (nl > start + maxChars * 0.5) end = nl;
        }
        const slice = sec.content.slice(start, end).trim();
        if (slice.length >= 40) {
          const text = `[Context: ${sec.headingPath}]\n${slice}`;
          chunks.push({
            chunkId: `${doc.id}_c${idx++}`,
            docId: doc.id,
            docName: doc.name,
            domain: doc.domain,
            sourceGroup: doc.sourceGroup,
            headingPath: sec.headingPath,
            text,
            charCount: text.length,
            estTokens: estimateTokens(text),
            clusterId: doc.clusterId,
            paraSha256: sha256Hex(normalizeText(slice)),
          });
        }
        if (end >= sec.content.length) break;
        start = Math.max(start + 1, Math.floor(end - overlapChars));
      }
    }
  }
  return chunks;
}

function chunkCodeAstBoundaries(
  doc: CorpusDocumentMeta,
  rawText: string,
  chunkSizeTokens: number
): ChunkRecord[] {
  // cAST-inspired structural boundary splitting keeping Solidity contracts, PS1 functions, and TS/JS symbols intact
  const boundaryRegex = /^(?=(?:contract|library|interface|function|modifier|event|export\s+(?:async\s+)?function|export\s+class|async\s+function|class\s+|region\b|#region))/im;
  const lines = rawText.split('\n');
  const blocks: string[] = [];
  let buf: string[] = [];

  for (const line of lines) {
    if (boundaryRegex.test(line.trimStart()) && buf.length > 0) {
      blocks.push(buf.join('\n').trim());
      buf = [line];
    } else {
      buf.push(line);
    }
  }
  if (buf.length > 0) blocks.push(buf.join('\n').trim());

  const maxChars = Math.max(600, chunkSizeTokens * 3.8);
  const merged: string[] = [];
  let current = '';

  for (const b of blocks) {
    if (!b) continue;
    if (current && current.length + b.length + 2 <= maxChars) {
      current = `${current}\n\n${b}`;
    } else {
      if (current) merged.push(current);
      if (b.length <= maxChars) {
        current = b;
      } else {
        // Split oversized block on blank lines
        const subs = b.split(/\n{2,}/);
        let acc = '';
        for (const s of subs) {
          if (acc && acc.length + s.length + 2 <= maxChars) {
            acc += `\n\n${s}`;
          } else {
            if (acc) merged.push(acc);
            acc = s.slice(0, maxChars);
          }
        }
        current = acc;
      }
    }
  }
  if (current) merged.push(current);

  return merged
    .filter((m) => m.length >= 40)
    .map((m, idx) => ({
      chunkId: `${doc.id}_ast${idx}`,
      docId: doc.id,
      docName: doc.name,
      domain: doc.domain,
      sourceGroup: doc.sourceGroup,
      headingPath: `${doc.name} [AST Block ${idx + 1}]`,
      text: m,
      charCount: m.length,
      estTokens: estimateTokens(m),
      clusterId: doc.clusterId,
      paraSha256: sha256Hex(normalizeText(m)),
    }));
}

async function scanAllCorpus(roots: { uploaded: string | null; docs: string | null }): Promise<IndexedEntry[]> {
  const fileRefs: Array<{ canonicalPath: string; relPath: string; name: string; sourceGroup: 'uploaded' | 'docs' }> = [];

  if (roots.uploaded) {
    const canonicalUploaded = await fs.realpath(roots.uploaded);
    const upRefs: Array<{ canonicalPath: string; relPath: string; name: string }> = [];
    await walkDirectoryConfined(canonicalUploaded, 'public/assets/aistudio', upRefs);
    for (const r of upRefs) fileRefs.push({ ...r, sourceGroup: 'uploaded' });
  }

  if (roots.docs) {
    const canonicalDocs = await fs.realpath(roots.docs);
    const docRefs: Array<{ canonicalPath: string; relPath: string; name: string }> = [];
    await walkDirectoryConfined(canonicalDocs, 'docs', docRefs);
    for (const r of docRefs) fileRefs.push({ ...r, sourceGroup: 'docs' });
  }

  const entries: IndexedEntry[] = [];
  const exactMap = new Map<string, string>(); // sha256 -> first docId
  const lshBuckets = new Map<string, number[]>();
  const signatures: Uint32Array[] = [];

  for (let i = 0; i < fileRefs.length; i++) {
    const ref = fileRefs[i];
    const stat = await fs.stat(ref.canonicalPath);
    const ext = path.extname(ref.name).toLowerCase() || '.txt';
    const { text, coverage } = await readCorpusText(ref.canonicalPath, ext);
    const id = `doc_${sha256Hex(ref.relPath).slice(0, 16)}`;
    const sha256 = sha256Hex(text);
    const domain = detectDomain(ref.relPath, ref.name, text);
    const excludedBoilerplate = ref.relPath === 'docs/README.md' || text.length < 40;

    let isDuplicateOf: string | null = null;
    if (exactMap.has(sha256)) {
      isDuplicateOf = exactMap.get(sha256)!;
    } else if (text.length >= 40) {
      exactMap.set(sha256, id);
    }

    const sig = computeMinHashSignature(text);
    signatures.push(sig);
    let clusterId = `cl_${sha256.slice(0, 10)}`;

    const threshold = CODE_EXTENSIONS.has(ext) ? 0.85 : 0.75;
    let matchedCluster: string | null = null;

    if (!excludedBoilerplate) {
      for (let b = 0; b < BANDS; b++) {
        const start = b * ROWS;
        const key = `${b}:${Array.from(sig.subarray(start, start + ROWS)).join(',')}`;
        const candidates = lshBuckets.get(key);
        if (candidates) {
          for (const candIdx of candidates) {
            const candEntry = entries[candIdx];
            if (!candEntry) continue;
            if (estimateJaccard(sig, signatures[candIdx]) >= threshold) {
              matchedCluster = candEntry.meta.clusterId;
              if (!isDuplicateOf) {
                isDuplicateOf = candEntry.meta.id;
              }
              break;
            }
          }
        }
        if (matchedCluster) break;
      }
      if (matchedCluster) {
        clusterId = matchedCluster;
      }
      for (let b = 0; b < BANDS; b++) {
        const start = b * ROWS;
        const key = `${b}:${Array.from(sig.subarray(start, start + ROWS)).join(',')}`;
        const list = lshBuckets.get(key) || [];
        list.push(entries.length);
        lshBuckets.set(key, list);
      }
    }

    entries.push({
      canonicalPath: ref.canonicalPath,
      rawText: text,
      meta: {
        id,
        name: ref.name,
        relPath: ref.relPath,
        sourceGroup: ref.sourceGroup,
        domain,
        ext,
        byteSize: stat.size,
        charCount: text.length,
        estTokens: estimateTokens(text),
        sha256,
        extractionCoverage: coverage,
        clusterId,
        isDuplicateOf,
        excludedBoilerplate,
        preview: text.slice(0, 220).replace(/\s+/g, ' '),
      },
    });
  }

  return entries;
}

function formatTrainingRecord(
  chunk: ChunkRecord,
  format: BuildDatasetOptions['outputFormat']
): Record<string, unknown> {
  const domainLabel = DOMAIN_LABELS[chunk.domain];
  const prompt = `Explain and apply the technical or domain specification from "${chunk.headingPath}" (${domainLabel}):`;
  const systemPrompt = `You are a domain-specialized LoRAFlow assistant trained on ${domainLabel}. Answer accurately with full technical precision.`;
  const completion = chunk.text;

  switch (format) {
    case 'prompt_completion':
      return {
        prompt: `${systemPrompt}\n\nUser: ${prompt}\nAssistant:`,
        completion: ` ${completion}`,
        domain: chunk.domain,
        source: chunk.docName,
      };
    case 'mlx_jsonl':
      return {
        prompt: `${prompt}`,
        completion: `${completion}`,
      };
    case 'messages_chatml':
      return {
        messages: [
          { role: 'system', content: systemPrompt },
          { role: 'user', content: prompt },
          { role: 'assistant', content: completion },
        ],
      };
    case 'sharegpt':
      return {
        conversations: [
          { from: 'system', value: systemPrompt },
          { from: 'human', value: prompt },
          { from: 'gpt', value: completion },
        ],
      };
    case 'alpaca':
      return {
        instruction: prompt,
        input: `Source: ${chunk.docName} · Domain: ${domainLabel}`,
        output: completion,
      };
  }
}

function buildDatasetFromEntries(entries: IndexedEntry[], opts: BuildDatasetOptions) {
  const excludedSet = new Set(opts.excludedIds || []);
  const sourceSet = new Set(opts.sourceGroups);
  const domainSet = new Set(opts.domains);

  const selected = entries.filter(
    (e) =>
      sourceSet.has(e.meta.sourceGroup) &&
      domainSet.has(e.meta.domain) &&
      !excludedSet.has(e.meta.id)
  );

  const capped = opts.maxDocs ? selected.slice(0, opts.maxDocs) : selected;
  const rejected: RejectedRecord[] = [];
  const allChunks: ChunkRecord[] = [];
  const seenParaHashes = new Set<string>();

  for (const entry of capped) {
    if (entry.meta.excludedBoilerplate) {
      rejected.push({
        docId: entry.meta.id,
        docName: entry.meta.name,
        reasonCode: 'BOILERPLATE',
        detail: 'Excluded index or empty source file.',
      });
      continue;
    }
    if (entry.meta.extractionCoverage.needsEscalation && entry.meta.charCount < 40) {
      rejected.push({
        docId: entry.meta.id,
        docName: entry.meta.name,
        reasonCode: 'LOW_COVERAGE',
        detail: `PDF extracted ${entry.meta.extractionCoverage.charsPerPage} chars/page (<50). Needs Tier 2/OCR.`,
      });
      continue;
    }
    if (opts.deduplicate && entry.meta.isDuplicateOf) {
      rejected.push({
        docId: entry.meta.id,
        docName: entry.meta.name,
        reasonCode: 'NEAR_DUPLICATE',
        detail: `Clustered with ${entry.meta.isDuplicateOf} via SHA-256 / MinHash LSH.`,
      });
      continue;
    }

    const docChunks = CODE_EXTENSIONS.has(entry.meta.ext)
      ? chunkCodeAstBoundaries(entry.meta, entry.rawText, opts.chunkSizeTokens)
      : chunkMarkdownHeaderTree(entry.meta, entry.rawText, opts.chunkSizeTokens, opts.chunkOverlapTokens);

    for (const c of docChunks) {
      if (c.charCount < 45) {
        rejected.push({
          docId: c.docId,
          docName: c.docName,
          reasonCode: 'TOO_SHORT',
          detail: `Chunk ${c.chunkId} below 45 chars.`,
        });
        continue;
      }
      if (opts.deduplicate && seenParaHashes.has(c.paraSha256)) {
        rejected.push({
          docId: c.docId,
          docName: c.docName,
          reasonCode: 'EXACT_DUPLICATE',
          detail: `Paragraph hash ${c.paraSha256.slice(0, 12)} already seen.`,
        });
        continue;
      }
      seenParaHashes.add(c.paraSha256);
      allChunks.push(c);
    }
  }

  // Cluster-stratified train/eval split (zero document or cluster leakage across train/eval)
  const clusterGroups = new Map<string, ChunkRecord[]>();
  for (const ch of allChunks) {
    const list = clusterGroups.get(ch.clusterId) || [];
    list.push(ch);
    clusterGroups.set(ch.clusterId, list);
  }

  const evalRatio = Math.max(0.05, Math.min(0.3, opts.evalSplitPct / 100));
  const targetEvalCount = Math.max(1, Math.round(allChunks.length * evalRatio));
  const evalChunks: ChunkRecord[] = [];
  const trainChunks: ChunkRecord[] = [];

  // Deterministic ordering by cluster SHA so splits are reproducible
  const sortedClusters = Array.from(clusterGroups.entries()).sort((a, b) => a[0].localeCompare(b[0]));
  for (let i = 0; i < sortedClusters.length; i++) {
    const [, group] = sortedClusters[i];
    if (evalChunks.length < targetEvalCount && (i % Math.max(2, Math.round(1 / evalRatio)) === 0 || sortedClusters.length - i === 1 && evalChunks.length === 0)) {
      evalChunks.push(...group);
    } else {
      trainChunks.push(...group);
    }
  }

  // Guard: if train ended up empty on tiny dataset, move last eval chunk
  if (trainChunks.length === 0 && evalChunks.length > 1) {
    trainChunks.push(evalChunks.pop()!);
  }

  // Assert zero cross-split cluster or document overlap
  const trainClusterSet = new Set(trainChunks.map((c) => c.clusterId));
  const evalClusterSet = new Set(evalChunks.map((c) => c.clusterId));
  let zeroCrossSplitOverlap = true;
  for (const cid of evalClusterSet) {
    if (trainClusterSet.has(cid)) {
      zeroCrossSplitOverlap = false;
      break;
    }
  }

  const trainExamples: FormattedExample[] = trainChunks.map((c) => ({
    split: 'train',
    domain: c.domain,
    docId: c.docId,
    docName: c.docName,
    clusterId: c.clusterId,
    chunkId: c.chunkId,
    record: formatTrainingRecord(c, opts.outputFormat),
  }));

  const evalExamples: FormattedExample[] = evalChunks.map((c) => ({
    split: 'eval',
    domain: c.domain,
    docId: c.docId,
    docName: c.docName,
    clusterId: c.clusterId,
    chunkId: c.chunkId,
    record: formatTrainingRecord(c, opts.outputFormat),
  }));

  const trainJsonl = trainExamples.map((e) => JSON.stringify(e.record)).join('\n');
  const evalJsonl = evalExamples.map((e) => JSON.stringify(e.record)).join('\n');
  const rejectedJsonl = rejected.map((r) => JSON.stringify(r)).join('\n');
  const datasetSha256 = sha256Hex(`${trainJsonl}\n---\n${evalJsonl}`);
  const totalTokens = allChunks.reduce((acc, c) => acc + c.estTokens, 0);

  return {
    stats: {
      selectedFiles: capped.length,
      trainCount: trainExamples.length,
      evalCount: evalExamples.length,
      rejectedCount: rejected.length,
      clusterCount: clusterGroups.size,
      estTokens: totalTokens,
      datasetSha256,
      zeroCrossSplitOverlap,
    },
    trainPreview: trainExamples.slice(0, 8),
    evalPreview: evalExamples.slice(0, 4),
    rejectedPreview: rejected.slice(0, 8),
    trainJsonl,
    evalJsonl,
    rejectedJsonl,
  };
}

async function run() {
  const payload = workerData as WorkerPayload;
  const entries = await scanAllCorpus(payload.roots);

  if (payload.action === 'scan') {
    const domainCounts: Record<CorpusDomain, number> = {
      ai_lora: 0,
      bioscience_xr: 0,
      media_compliance: 0,
      cultivation_rpg: 0,
      mobile_fintech: 0,
      security_monorepo: 0,
    };
    let totalTokens = 0;
    let duplicateFiles = 0;
    let pdfNeedsEscalation = 0;
    let uploadedCount = 0;
    let docsCount = 0;

    for (const e of entries) {
      domainCounts[e.meta.domain]++;
      totalTokens += e.meta.estTokens;
      if (e.meta.isDuplicateOf) duplicateFiles++;
      if (e.meta.extractionCoverage.needsEscalation) pdfNeedsEscalation++;
      if (e.meta.sourceGroup === 'uploaded') uploadedCount++;
      else docsCount++;
    }

    parentPort?.postMessage({
      ok: true,
      summary: {
        totalFiles: entries.length,
        uploadedCount,
        docsCount,
        duplicateFiles,
        pdfNeedsEscalation,
        totalEstTokens: totalTokens,
        domainCounts,
      },
      documents: entries.map((e) => e.meta),
    });
    return;
  }

  if (payload.action === 'build' && payload.buildOptions) {
    const result = buildDatasetFromEntries(entries, payload.buildOptions);
    parentPort?.postMessage({ ok: true, ...result });
    return;
  }

  if (payload.action === 'getChunks' && payload.chunkRequest) {
    const domainSet = new Set(payload.chunkRequest.domains);
    const sourceSet = new Set(payload.chunkRequest.sourceGroups);
    const filtered = entries.filter(
      (e) =>
        !e.meta.excludedBoilerplate &&
        !e.meta.isDuplicateOf &&
        domainSet.has(e.meta.domain) &&
        sourceSet.has(e.meta.sourceGroup)
    );
    const chunks: ChunkRecord[] = [];
    for (const e of filtered) {
      if (chunks.length >= payload.chunkRequest.limit) break;
      const docChunks = CODE_EXTENSIONS.has(e.meta.ext)
        ? chunkCodeAstBoundaries(e.meta, e.rawText, payload.chunkRequest.chunkSizeTokens)
        : chunkMarkdownHeaderTree(e.meta, e.rawText, payload.chunkRequest.chunkSizeTokens, 64);
      for (const c of docChunks) {
        chunks.push(c);
        if (chunks.length >= payload.chunkRequest.limit) break;
      }
    }
    parentPort?.postMessage({ ok: true, chunks });
  }
}

run().catch((err) => {
  parentPort?.postMessage({ ok: false, error: err instanceof Error ? err.message : String(err) });
});
