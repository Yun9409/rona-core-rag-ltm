import type {
  CharacterCard,
  EngineSettings,
  GroupWorldview,
  LorebookCategory,
  LorebookEntry,
  LorebookSettings,
  LtmMemoryNode,
  LtmOntologySource,
  LtmOntologyStatus,
  LtmOntologyTier,
} from './types/studio';
import {
  getOntologyAuthorityScore,
  inferLtmCategory,
  LTM_CATEGORY_META,
  resolveLtmOntologyMeta,
} from './ltmEngine';
import { estimateTextTokens } from './localBackends';
import { getEffectiveContextSizeForRuntime } from './onDeviceLifecycle';
import {
  cosineSimilarity,
  embedTextsWithAdapter,
  isSemanticEmbeddingUsable,
} from './mlKitGenAiService';

export type UnifiedRagSourceType =
  | 'char_profile'
  | 'char_lore'
  | 'world_overview'
  | 'world_lore'
  | 'ltm'
  | 'knowledge_doc';

export type KnowledgeDocumentScope = 'global' | 'worldview' | 'character';

export interface KnowledgeDocumentChunkInput {
  index?: number;
  title?: string;
  content: string;
  pageStart?: number;
  pageEnd?: number;
  charCount?: number;
  keywords?: string[];
}

export interface KnowledgeDocumentInput {
  docId: string;
  docTitle: string;
  scope: KnowledgeDocumentScope;
  targetId?: string;
  chunks: KnowledgeDocumentChunkInput[];
  updatedAt?: number | string;
}

export type UnifiedRagTier = 1 | 2 | 3;
export type UnifiedRagMode = 'solo' | 'group' | 'workshop';
export type UnifiedRagRuntimeProfile = 'litert' | 'llama' | 'aicore' | 'api';

export interface UnifiedRagChunk {
  id: string;
  entityKey: string;
  sourceType: UnifiedRagSourceType;
  scope: 'character' | 'worldview' | 'ltm' | 'knowledge_doc';
  characterId?: string;
  characterName?: string;
  worldviewId?: string;
  worldviewName?: string;
  knowledgeDocId?: string;
  knowledgeDocTitle?: string;
  knowledgeDocScope?: KnowledgeDocumentScope;
  knowledgeDocTargetId?: string;
  knowledgeDocPageStart?: number;
  knowledgeDocPageEnd?: number;
  ltmNodeId?: string;
  ltmScope?: 'solo' | 'group';
  ltmSessionId?: string;
  ltmPrimaryCharId?: string;
  ltmParticipantCharIds?: string[];
  ltmPinned?: boolean;
  ltmImportance?: 1 | 2 | 3 | 4 | 5;
  ltmTurnRange?: [number, number];
  /** 경량 온톨로지 계층: Gold('page') / Bronze('snippet') (선택) */
  tier?: LtmOntologyTier;
  /** 경량 온톨로지 상태: 'published' / 'draft' (선택) */
  status?: LtmOntologyStatus;
  /** 경량 온톨로지 도메인 (선택) */
  domain?: string;
  /** 출처 및 신뢰도 메타데이터 (선택) */
  source?: LtmOntologySource;
  loreCategory?: LorebookCategory;
  title: string;
  content: string;
  tokens: string[];
  keywords: string[];
  aliases: string[];
  secondaryKeys?: string[];
  selective?: boolean;
  caseSensitive?: boolean;
  useRegex?: boolean;
  activationPercent?: number;
  alwaysInclude: boolean;
  isCoreIdentity?: boolean;
  insertionOrder: number;
  priorityWeight: number;
  termFreqs: Map<string, number>;
  docLength: number;
  tokenCost: number;
  contentHash: string;
}

export interface UnifiedRagHit {
  chunk: UnifiedRagChunk;
  tier: UnifiedRagTier;
  score: number;
  matchedTerms: string[];
  hopFromTitle?: string;
  rrfScore?: number;
  denseScore?: number;
}

export interface UnifiedRagTraceEntry {
  id: string;
  timestamp: string;
  caller: string;
  mode: UnifiedRagMode;
  called: boolean;
  querySummary: string;
  hitCount: number;
  tierCounts: { tier1: number; tier2: number; tier3: number };
  totalIndexed: number;
  scopedCandidates: number;
  totalTokensUsed: number;
  tokenBudget: number;
  runtimeProfile: UnifiedRagRuntimeProfile;
  durationMs: number;
  hitTitles: string[];
  hopLinks: string[];
  omittedAlwaysOnCount?: number;
  omittedAlwaysOnTitles?: string[];
  warnings?: string[];
}

export type UnifiedRagEmptyReason =
  | 'disabled'
  | 'no_indexed_data'
  | 'no_scoped_data'
  | 'no_query_match';

export type UnifiedRagRetrievalMode =
  | 'hybrid_rrf'
  | 'hybrid_embedding'
  | 'subword_lexical'
  | 'autonomous_tool';

export interface UnifiedRagResult {
  hits: UnifiedRagHit[];
  loreHits: UnifiedRagHit[];
  ltmHits: UnifiedRagHit[];
  knowledgeDocHits?: UnifiedRagHit[];
  tierCounts: { tier1: number; tier2: number; tier3: number };
  totalTokensUsed: number;
  tokenBudget: number;
  runtimeProfile: UnifiedRagRuntimeProfile;
  promptBlock: string;
  omittedAlwaysOnCount: number;
  omittedAlwaysOnTitles: string[];
  warnings: string[];
  trace: UnifiedRagTraceEntry;
  totalIndexedCount?: number;
  scopedCandidateCount?: number;
  emptyReason?: UnifiedRagEmptyReason;
  retrievalMode?: UnifiedRagRetrievalMode;
}

export interface UnifiedRagSyncOptions {
  settings?: EngineSettings;
  loreChunkMaxChars?: number;
}

export interface UnifiedRagSearchOptions {
  caller: string;
  mode: UnifiedRagMode;
  query: string;
  recentTurns?: string[];
  keywords?: string[];
  activeCharacterId?: string;
  participantCharacterIds?: string[];
  linkedCharacterIds?: string[];
  worldviewId?: string;
  sessionId?: string;
  excludeSelfProfileCharId?: string;
  ltmEnabled?: boolean;
  includeCharToCharInSolo?: boolean;
  maxLtmHits?: number;
  activeTurnCount?: number;
  sentHistoryWindow?: number;
  settings?: EngineSettings;
  loreSettings?: LorebookSettings;
  tokenBudgetOverride?: number;
  enabled?: boolean;
  silentPreview?: boolean;
  includeLtm?: boolean;
  includeLore?: boolean;
  includeKnowledgeDocs?: boolean;
  onlyKnowledgeDocs?: boolean;
  signal?: AbortSignal;
}

const STOPWORDS = new Set([
  '그리고',
  '하지만',
  '그러나',
  '있다',
  '없다',
  '하는',
  '했다',
  '이다',
  '된다',
  '것이다',
  '그녀',
  '그는',
  '나는',
  '너는',
  '우리',
  'the',
  'and',
  'for',
  'with',
  'that',
  'this',
  'from',
  'into',
  'about',
  'are',
  'was',
  'were',
]);

const KO_PARTICLE_RE =
  /([\uAC00-\uD7A3]{2,})(?:으로|에서|까지|부터|처럼|보다|에게|한테|은|는|이|가|을|를|의|에|로|와|과|도|만)$/;

const KO_ENDING_RE =
  /(했잖아|했어|했어요|했던|하는|하고|해서|할까|인가|인지|였어|이었어|이라서|이랑|하고는|에서는|으로부터|에게서|한테서)$/u;

const HAN_OR_HANGUL_RE = /[\uAC00-\uD7A3\u4E00-\u9FFF]/;

function fnv1aHash(str: string): string {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return (h >>> 0).toString(36);
}

function deterministicPercent(seed: string): number {
  let h = 2166136261;
  for (let i = 0; i < seed.length; i++) {
    h ^= seed.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return (h >>> 0) % 100;
}

const chunkEmbeddingCache = new Map<string, number[]>();
const queryEmbeddingCache = new Map<string, number[]>();
const embeddingInFlight = new Set<string>();
let semanticCacheVersion = 0;
let activeEmbeddingProviderTag = '';

export function clearUnifiedRagEmbeddingCache(): void {
  chunkEmbeddingCache.clear();
  queryEmbeddingCache.clear();
  embeddingInFlight.clear();
  activeEmbeddingProviderTag = '';
  semanticCacheVersion += 1;
}

function syncEmbeddingProviderTag(provider?: string): void {
  const next = (provider || '').trim();
  if (!next) return;
  if (activeEmbeddingProviderTag && activeEmbeddingProviderTag !== next) {
    chunkEmbeddingCache.clear();
    queryEmbeddingCache.clear();
  }
  activeEmbeddingProviderTag = next;
}

function storeQueryEmbedding(qHash: string, vector: number[]): void {
  if (!Array.isArray(vector) || vector.length === 0) return;
  if (queryEmbeddingCache.size >= 120) {
    const first = queryEmbeddingCache.keys().next().value;
    if (first) queryEmbeddingCache.delete(first);
  }
  queryEmbeddingCache.set(qHash, vector);
  semanticCacheVersion += 1;
}

function storeChunkEmbedding(contentHash: string, vector: number[]): void {
  if (!Array.isArray(vector) || vector.length === 0) return;
  if (chunkEmbeddingCache.size >= 2000) {
    const first = chunkEmbeddingCache.keys().next().value;
    if (first) chunkEmbeddingCache.delete(first);
  }
  chunkEmbeddingCache.set(contentHash, vector);
  semanticCacheVersion += 1;
}

async function warmSemanticEmbeddingsBatch(
  queryText: string,
  chunks: UnifiedRagChunk[],
  settings?: EngineSettings,
  signal?: AbortSignal,
  maxChunksToEmbed = 64
): Promise<{ queryReady: boolean; embeddedChunks: number; provider?: string }> {
  if (!isSemanticEmbeddingUsable(settings)) {
    return { queryReady: false, embeddedChunks: 0 };
  }

  let provider: string | undefined;
  let embeddedChunks = 0;

  // 1) 미캐싱 청크 배치 임베딩 (role: 'document')
  const pendingChunks: UnifiedRagChunk[] = [];
  const seenHashes = new Set<string>();
  for (const chunk of chunks) {
    if (pendingChunks.length >= maxChunksToEmbed) break;
    if (chunkEmbeddingCache.has(chunk.contentHash) || seenHashes.has(chunk.contentHash)) continue;
    const inflightKey = `c:${chunk.contentHash}`;
    if (embeddingInFlight.has(inflightKey)) continue;
    const docText = `${chunk.title}\n${chunk.content}`.normalize('NFC').trim().slice(0, 800);
    if (!docText) continue;
    seenHashes.add(chunk.contentHash);
    pendingChunks.push(chunk);
  }

  if (pendingChunks.length > 0 && !signal?.aborted) {
    const batchSize = 32;
    for (let offset = 0; offset < pendingChunks.length; offset += batchSize) {
      if (signal?.aborted) break;
      const slice = pendingChunks.slice(offset, offset + batchSize);
      const keys = slice.map((c) => `c:${c.contentHash}`);
      for (const k of keys) embeddingInFlight.add(k);
      try {
        const texts = slice.map((c) => `${c.title}\n${c.content}`.normalize('NFC').trim().slice(0, 800));
        const res = await embedTextsWithAdapter(texts, {
          role: 'document',
          settings,
          signal,
        });
        if (res?.provider) {
          provider = res.provider;
          syncEmbeddingProviderTag(res.provider);
        }
        const vectors = Array.isArray(res?.vectors) ? res.vectors : [];
        for (let i = 0; i < Math.min(slice.length, vectors.length); i++) {
          const vec = vectors[i];
          if (Array.isArray(vec) && vec.length > 0) {
            storeChunkEmbedding(slice[i].contentHash, vec);
            embeddedChunks += 1;
          }
        }
      } catch {
        /* 임베딩 서버 일시 오류 시 어휘 검색으로 안전 폴백 */
      } finally {
        for (const k of keys) embeddingInFlight.delete(k);
      }
    }
  }

  // 2) 사용자 쿼리 임베딩 (role: 'query')
  const cleanQ = (queryText || '').normalize('NFC').trim().slice(0, 500);
  let queryReady = false;
  if (cleanQ.length >= 2 && !signal?.aborted) {
    const qHash = fnv1aHash(cleanQ);
    if (queryEmbeddingCache.has(qHash)) {
      queryReady = true;
    } else if (!embeddingInFlight.has(`q:${qHash}`)) {
      embeddingInFlight.add(`q:${qHash}`);
      try {
        const res = await embedTextsWithAdapter([cleanQ], {
          role: 'query',
          settings,
          signal,
        });
        if (res?.provider) {
          provider = res.provider;
          syncEmbeddingProviderTag(res.provider);
        }
        const vec = res?.vectors?.[0];
        if (Array.isArray(vec) && vec.length > 0) {
          storeQueryEmbedding(qHash, vec);
          queryReady = true;
        }
      } catch {
        /* 임베딩 오류 시 어휘 검색으로 폴백 */
      } finally {
        embeddingInFlight.delete(`q:${qHash}`);
      }
    }
  }

  return { queryReady, embeddedChunks, provider };
}

function scheduleUnifiedRagEmbeddingWarm(
  queryText: string,
  chunks: UnifiedRagChunk[],
  settings?: EngineSettings
): void {
  if (!isSemanticEmbeddingUsable(settings)) {
    return;
  }
  void warmSemanticEmbeddingsBatch(queryText, chunks, settings, undefined, 24).catch(() => {});
}

function escapeRegExp(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

export function tokenizeUnified(text: string): {
  wordTokens: string[];
  bigramTokens: string[];
  allTokens: string[];
  termFreqs: Map<string, number>;
} {
  const raw = (text || '')
    .normalize('NFC')
    .toLowerCase()
    .replace(/\{\{[^}]+\}\}/g, ' ')
    .replace(/[^\p{L}\p{N}\s_-]/gu, ' ')
    .split(/[\s_]+/)
    .map((w) => w.trim())
    .filter((w) => w.length >= 2 && !STOPWORDS.has(w));

  const wordTokens: string[] = [];
  const bigramTokens: string[] = [];
  const termFreqs = new Map<string, number>();

  const bump = (tok: string) => {
    termFreqs.set(tok, (termFreqs.get(tok) || 0) + 1);
  };

  for (const token of raw) {
    wordTokens.push(token);
    bump(token);

    let stem = token;
    if (token.length >= 3) {
      const endingStripped = token.replace(KO_ENDING_RE, '');
      if (
        endingStripped !== token &&
        endingStripped.length >= 2 &&
        !STOPWORDS.has(endingStripped)
      ) {
        stem = endingStripped;
        wordTokens.push(endingStripped);
        bump(endingStripped);
      }

      const m = KO_PARTICLE_RE.exec(stem);
      if (m?.[1] && m[1].length >= 2 && !STOPWORDS.has(m[1])) {
        stem = m[1];
        wordTokens.push(stem);
        bump(stem);
      } else if (stem !== token) {
        const mOrig = KO_PARTICLE_RE.exec(token);
        if (
          mOrig?.[1] &&
          mOrig[1].length >= 2 &&
          mOrig[1] !== stem &&
          !STOPWORDS.has(mOrig[1])
        ) {
          wordTokens.push(mOrig[1]);
          bump(mOrig[1]);
        }
      }
    }

    if (stem.length >= 2 && HAN_OR_HANGUL_RE.test(stem)) {
      const maxEnd = Math.min(stem.length - 1, 16);
      for (let i = 0; i < maxEnd; i++) {
        const bg = `2g:${stem.slice(i, i + 2)}`;
        bigramTokens.push(bg);
        bump(bg);
      }
      if (stem.length >= 3) {
        const maxTriEnd = Math.min(stem.length - 2, 14);
        for (let i = 0; i < maxTriEnd; i++) {
          const tg = `3g:${stem.slice(i, i + 3)}`;
          bigramTokens.push(tg);
          bump(tg);
        }
      }
    }
  }

  return {
    wordTokens: Array.from(new Set(wordTokens)),
    bigramTokens: Array.from(new Set(bigramTokens)),
    allTokens: Array.from(termFreqs.keys()),
    termFreqs,
  };
}

export function computeLexicalSubwordSimilarity(
  queryTermFreqs: Map<string, number>,
  chunkTermFreqs: Map<string, number>
): number {
  if (queryTermFreqs.size === 0 || chunkTermFreqs.size === 0) return 0;
  let dot = 0;
  let normQ = 0;
  let normC = 0;
  for (const [term, qv] of queryTermFreqs.entries()) {
    if (qv <= 0) continue;
    normQ += qv * qv;
    const cv = chunkTermFreqs.get(term);
    if (cv && cv > 0) {
      dot += qv * cv;
    }
  }
  if (dot <= 0 || normQ <= 0) return 0;
  for (const cv of chunkTermFreqs.values()) {
    if (cv > 0) normC += cv * cv;
  }
  if (normC <= 0) return 0;
  return dot / (Math.sqrt(normQ) * Math.sqrt(normC));
}

function formatUnifiedRagPromptBlock(hits: UnifiedRagHit[]): string {
  return hits
    .map((h) => {
      const tierLabel =
        h.tier === 1
          ? '핵심'
          : h.tier === 3
            ? `연관:${h.hopFromTitle || '1-hop'}`
            : '검색';
      const srcLabel =
        h.chunk.sourceType === 'world_overview' || h.chunk.sourceType === 'world_lore'
          ? `세계관:${h.chunk.worldviewName || '공유'}`
          : h.chunk.sourceType === 'char_lore'
            ? `로어:${h.chunk.characterName || '캐릭터'}`
            : h.chunk.sourceType === 'knowledge_doc'
              ? `문서:${h.chunk.knowledgeDocTitle || '지식문서'}`
              : h.chunk.sourceType === 'ltm'
                ? '장기기억'
                : `인물:${h.chunk.characterName || '캐릭터'}`;
      return `- [${tierLabel} | ${srcLabel} | ${h.chunk.title}] ${h.chunk.content}`;
    })
    .join('\n');
}

function chunkText(text: string, maxChars = 320): string[] {
  const clean = (text || '').trim();
  if (!clean) return [];

  const paragraphs = clean
    .split(/\r?\n{2,}|\r?\n/)
    .map((p) => p.trim())
    .filter(Boolean);

  const chunks: string[] = [];
  for (const para of paragraphs) {
    if (para.length <= maxChars) {
      chunks.push(para);
      continue;
    }

    const sentences = para
      .split(/(?<=[.!?。])\s+|(?<=,)\s+/)
      .map((s) => s.trim())
      .filter(Boolean);

    let buffer = '';
    for (const part of sentences) {
      if (!buffer) {
        if (part.length <= maxChars) {
          buffer = part;
        } else {
          for (let i = 0; i < part.length; i += maxChars) {
            const slice = part.slice(i, i + maxChars).trim();
            if (slice) chunks.push(slice);
          }
        }
        continue;
      }
      if (buffer.length + 1 + part.length <= maxChars) {
        buffer = `${buffer} ${part}`;
      } else {
        chunks.push(buffer);
        if (part.length <= maxChars) {
          buffer = part;
        } else {
          for (let i = 0; i < part.length; i += maxChars) {
            const slice = part.slice(i, i + maxChars).trim();
            if (slice) chunks.push(slice);
          }
          buffer = '';
        }
      }
    }
    if (buffer) {
      chunks.push(buffer);
    }
  }

  return chunks;
}

type ProfileSectionKind =
  | 'appearance'
  | 'personality'
  | 'speech'
  | 'background'
  | 'relation'
  | 'general';

function classifyProfileHeading(heading: string): ProfileSectionKind {
  if (/외형|외모|복장|의상|인상|appearance|visual/i.test(heading)) return 'appearance';
  if (/말투|화법|습관|버릇|대사|호칭|speech|dialogue|manner/i.test(heading)) return 'speech';
  if (/성격|내면|가치관|동기|약점|감정|personality|temperament/i.test(heading)) return 'personality';
  if (/관계|세계관|세력|접점|인물|relation|world|faction/i.test(heading)) return 'relation';
  if (/배경|스토리|과거|목표|출신|사건|backstory|goal|history/i.test(heading)) return 'background';
  return 'general';
}

function splitProfileSections(
  description: string
): Array<{ heading: string; kind: ProfileSectionKind; body: string }> {
  const clean = (description || '').trim();
  if (!clean) return [];

  const lines = clean.split(/\r?\n/);
  const headingLineRe =
    /^(?:#{1,4}\s*(.+?)\s*|\[([^\]\n]{2,40})\]\s*:?|\*\*([^*]{2,40})\*\*\s*:?)$/;

  const sections: Array<{ heading: string; kind: ProfileSectionKind; body: string }> = [];
  let currentHeading = '상세 설정';
  let currentKind: ProfileSectionKind = 'general';
  let buffer: string[] = [];

  const flush = () => {
    const body = buffer.join('\n').trim();
    if (body) {
      sections.push({ heading: currentHeading, kind: currentKind, body });
    }
    buffer = [];
  };

  for (const line of lines) {
    const trimmed = line.trim();
    const m = headingLineRe.exec(trimmed);
    if (m) {
      const candidate = (m[1] || m[2] || m[3] || '').trim();
      const detected = classifyProfileHeading(candidate);
      if (detected !== 'general' || candidate.length <= 28) {
        flush();
        currentHeading = candidate || '상세 설정';
        currentKind = detected;
        continue;
      }
    }
    buffer.push(line);
  }
  flush();

  return sections.length > 0
    ? sections
    : [{ heading: '상세 설정', kind: 'general', body: clean }];
}

export function inferLoreCategory(entry: LorebookEntry): LorebookCategory {
  if (entry.category) return entry.category;
  const probe = `${entry.folder || ''} ${entry.name || ''}`.toLowerCase();
  if (/인물|캐릭터|npc|character|person/i.test(probe)) return 'character';
  if (/장소|지역|도시|건물|공간|location|place|area/i.test(probe)) return 'location';
  if (/세력|집단|조직|길드|국가|가문|faction|org|guild/i.test(probe)) return 'faction';
  if (/사건|역사|연대기|전쟁|전설|event|history|lore/i.test(probe)) return 'event';
  if (/규칙|설정|시스템|법칙|능력|마법|기술|rule|system|magic/i.test(probe)) return 'rule';
  return 'general';
}

function doesKeyMatch(
  haystack: string,
  haystackLower: string,
  rawKey: string,
  opts: { caseSensitive?: boolean; useRegex?: boolean; fullWordMatching?: boolean }
): boolean {
  const key = rawKey.trim();
  if (!key) return false;

  if (opts.useRegex || (key.startsWith('/') && key.lastIndexOf('/') > 0)) {
    try {
      let pattern = key;
      let flags = opts.caseSensitive ? '' : 'i';
      if (key.startsWith('/') && key.lastIndexOf('/') > 0) {
        const lastSlash = key.lastIndexOf('/');
        pattern = key.slice(1, lastSlash);
        flags = key.slice(lastSlash + 1) || flags;
      }
      return new RegExp(pattern, flags).test(haystack);
    } catch {
      return false;
    }
  }

  if (opts.fullWordMatching) {
    try {
      const re = new RegExp(
        `(^|[^\\p{L}\\p{N}_])${escapeRegExp(key)}(?=$|[^\\p{L}\\p{N}_])`,
        opts.caseSensitive ? 'u' : 'iu'
      );
      return re.test(haystack);
    } catch {
      // Fallback below
    }
  }

  if (opts.caseSensitive) {
    return haystack.includes(key);
  }
  return haystackLower.includes(key.toLowerCase());
}

function clamp(n: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, n));
}

export function resolveLoreChunkMaxChars(
  settings?: EngineSettings,
  explicitMaxChars?: number
): number {
  if (
    typeof explicitMaxChars === 'number' &&
    Number.isFinite(explicitMaxChars) &&
    explicitMaxChars >= 240
  ) {
    return clamp(Math.round(explicitMaxChars), 240, 2000);
  }
  if (!settings) return 720;
  const ctx = getEffectiveContextSizeForRuntime(settings);
  if (settings.activeLlmRuntime === 'aicore') return 420;
  if (settings.activeLlmRuntime === 'litert_native') {
    return ctx <= 4096 ? 420 : 680;
  }
  if (settings.activeLlmRuntime === 'llama_native') {
    return ctx <= 4096 ? 520 : 720;
  }
  return clamp(Math.round(ctx / 20), 640, 1000);
}

export function computeAdaptiveRagBudget(
  settings?: EngineSettings,
  loreSettings?: LorebookSettings,
  override?: number
): { runtimeProfile: UnifiedRagRuntimeProfile; tokenBudget: number } {
  const runtimeProfile: UnifiedRagRuntimeProfile =
    settings?.activeLlmRuntime === 'aicore'
      ? 'aicore'
      : settings?.activeLlmRuntime === 'litert_native'
        ? 'litert'
        : settings?.activeLlmRuntime === 'llama_native'
          ? 'llama'
          : 'api';

  if (typeof override === 'number' && Number.isFinite(override) && override > 0) {
    return { runtimeProfile, tokenBudget: Math.max(256, Math.round(override)) };
  }

  const ctx = settings
    ? getEffectiveContextSizeForRuntime(settings)
    : runtimeProfile === 'aicore'
      ? 3584
      : runtimeProfile === 'litert'
        ? 4096
        : runtimeProfile === 'llama'
          ? 8192
          : 16384;

  let computed =
    runtimeProfile === 'aicore'
      ? clamp(Math.floor(ctx * 0.14), 280, 520)
      : runtimeProfile === 'litert'
        ? ctx <= 4096
          ? clamp(Math.floor(ctx * 0.14), 320, 560)
          : clamp(Math.floor(ctx * 0.24), 1000, 3200)
        : runtimeProfile === 'llama'
          ? ctx <= 4096
            ? clamp(Math.floor(ctx * 0.22), 450, 960)
            : clamp(Math.floor(ctx * 0.25), 700, 2800)
          : clamp(Math.floor(ctx * 0.28), 1200, 16384);

  if (loreSettings?.tokenBudget && loreSettings.tokenBudget > 0) {
    const capFloor =
      runtimeProfile === 'aicore'
        ? 280
        : runtimeProfile === 'litert' && ctx <= 4096
          ? 320
          : runtimeProfile === 'litert' && ctx > 4096
            ? 1000
            : 420;
    const budgetPad =
      runtimeProfile === 'aicore' || (runtimeProfile === 'litert' && ctx <= 4096) ? 300 : 600;
    const baseCap = Math.max(capFloor, loreSettings.tokenBudget + budgetPad);
    // API 대용량 컨텍스트(16K~64K+)에서는 카드 기본값(1500~2048) 때문에 예산이 과도하게 눌리지 않도록 확장하되,
    // 명시적으로 작은 제한(< 1500)은 그대로 존중합니다.
    const effectiveCap =
      runtimeProfile === 'api' && ctx > 8192 && loreSettings.tokenBudget >= 1500
        ? Math.max(baseCap, Math.min(12288, Math.floor(ctx * 0.22)))
        : baseCap;
    computed = Math.min(computed, effectiveCap);
  }

  return { runtimeProfile, tokenBudget: computed };
}

function computeCharSignature(c: CharacterCard, loreChunkMaxChars: number): string {
  const loreSig = (c.lorebook || [])
    .map(
      (l) =>
        `${l.id}:${l.enabled ? 1 : 0}:${l.alwaysActive || l.constant ? 1 : 0}:${l.insertionOrder}:${l.category || ''}:${(l.aliases || []).join(',')}:${l.keys.join(',')}:${l.name}:${fnv1aHash(l.content || '')}`
    )
    .join(';');
  return [
    `chunk:${loreChunkMaxChars}`,
    c.name,
    c.nickname || '',
    c.subtitle || '',
    c.worldviewId || '',
    (c.tags || []).join(','),
    fnv1aHash(c.description || ''),
    fnv1aHash(c.personality || ''),
    fnv1aHash(c.scenario || ''),
    fnv1aHash(c.mesExample || ''),
    fnv1aHash(c.additionalText || ''),
    loreSig,
  ].join('|');
}

function computeWorldSignature(w: GroupWorldview, loreChunkMaxChars: number): string {
  const loreSig = (w.lorebook || [])
    .map(
      (l) =>
        `${l.id}:${l.enabled ? 1 : 0}:${l.alwaysActive || l.constant ? 1 : 0}:${l.insertionOrder}:${l.category || ''}:${(l.aliases || []).join(',')}:${l.keys.join(',')}:${l.name}:${fnv1aHash(l.content || '')}`
    )
    .join(';');
  return [
    `chunk:${loreChunkMaxChars}`,
    w.name,
    w.updatedAt || '',
    fnv1aHash(w.description || ''),
    fnv1aHash(w.scenario || ''),
    loreSig,
  ].join('|');
}

function computeLtmSignature(m: LtmMemoryNode): string {
  return [
    m.id,
    m.scope,
    m.sessionId,
    m.primaryCharId || '',
    m.category || '',
    m.pinned ? 1 : 0,
    m.importance,
    m.turnRange.join('-'),
    fnv1aHash(`${m.title}|${m.summary}|${m.keywords.join(',')}|${m.interactions.map((i) => i.label).join(',')}`),
  ].join('|');
}

const MAX_TRACE_ENTRIES = 40;
const unifiedTraceBuffer: UnifiedRagTraceEntry[] = [];

export function getUnifiedRagLogs(): UnifiedRagTraceEntry[] {
  return [...unifiedTraceBuffer];
}

export function clearUnifiedRagLogs(): void {
  unifiedTraceBuffer.length = 0;
}

function recordUnifiedTrace(trace: UnifiedRagTraceEntry): void {
  unifiedTraceBuffer.unshift(trace);
  if (unifiedTraceBuffer.length > MAX_TRACE_ENTRIES) {
    unifiedTraceBuffer.length = MAX_TRACE_ENTRIES;
  }
}

export class UnifiedRagIndex {
  private chunksById = new Map<string, UnifiedRagChunk>();
  private entitySignatures = new Map<string, string>();
  private entityChunkIds = new Map<string, string[]>();
  private invertedIndex = new Map<string, Set<string>>();
  private keywordIndex = new Map<string, Set<string>>();
  private totalDocLength = 0;
  private version = 0;
  private queryMemo = new Map<string, UnifiedRagResult>();

  public getStats(): {
    totalChunks: number;
    charChunks: number;
    loreChunks: number;
    worldChunks: number;
    ltmChunks: number;
    knowledgeDocChunks: number;
    version: number;
  } {
    let charChunks = 0;
    let loreChunks = 0;
    let worldChunks = 0;
    let ltmChunks = 0;
    let knowledgeDocChunks = 0;
    for (const c of this.chunksById.values()) {
      if (c.sourceType === 'char_profile') charChunks++;
      else if (c.sourceType === 'char_lore') loreChunks++;
      else if (c.sourceType === 'world_overview' || c.sourceType === 'world_lore') worldChunks++;
      else if (c.sourceType === 'ltm') ltmChunks++;
      else if (c.sourceType === 'knowledge_doc') knowledgeDocChunks++;
    }
    return {
      totalChunks: this.chunksById.size,
      charChunks,
      loreChunks,
      worldChunks,
      ltmChunks,
      knowledgeDocChunks,
      version: this.version,
    };
  }

  public upsertKnowledgeDocuments(docs: KnowledgeDocumentInput[]): boolean {
    let changed = false;
    for (const doc of docs || []) {
      const docId = (doc?.docId || '').trim();
      if (!docId) continue;
      const entityKey = `kdoc:${docId}`;
      const cleanTitle = (doc.docTitle || '지식 문서').normalize('NFC').trim();
      const targetId = doc.targetId ? doc.targetId.trim() : undefined;
      const chunksList = Array.isArray(doc.chunks) ? doc.chunks : [];
      const sigParts = [
        docId,
        cleanTitle,
        doc.scope,
        targetId || '',
        String(doc.updatedAt ?? ''),
        ...chunksList.map((c, idx) =>
          `${c.index ?? idx}:${(c.title || '').normalize('NFC')}:${c.pageStart ?? 0}-${c.pageEnd ?? 0}:${fnv1aHash((c.content || '').normalize('NFC'))}`
        ),
      ];
      const sig = sigParts.join('|');
      if (this.entitySignatures.get(entityKey) === sig) continue;

      this.removeEntity(entityKey);
      const builtChunks: UnifiedRagChunk[] = [];
      for (let i = 0; i < chunksList.length; i++) {
        const rawChunk = chunksList[i];
        const content = (rawChunk?.content || '').normalize('NFC').trim();
        if (!content) continue;
        const idx = typeof rawChunk.index === 'number' ? rawChunk.index : i;
        const secTitle = (rawChunk.title || '').normalize('NFC').trim();
        const pageSuffix =
          typeof rawChunk.pageStart === 'number' && rawChunk.pageStart > 0
            ? rawChunk.pageEnd && rawChunk.pageEnd !== rawChunk.pageStart
              ? ` p.${rawChunk.pageStart}-${rawChunk.pageEnd}`
              : ` p.${rawChunk.pageStart}`
            : '';
        const chunkTitle =
          secTitle && secTitle !== cleanTitle
            ? `${cleanTitle} · ${secTitle}${pageSuffix}`
            : chunksList.length > 1
              ? `${cleanTitle} #${idx + 1}${pageSuffix}`
              : `${cleanTitle}${pageSuffix}`;

        builtChunks.push(
          this.makeChunk({
            id: `kdoc:${docId}:${idx}`,
            entityKey,
            sourceType: 'knowledge_doc',
            scope: 'knowledge_doc',
            characterId: doc.scope === 'character' ? targetId : undefined,
            worldviewId: doc.scope === 'worldview' ? targetId : undefined,
            knowledgeDocId: docId,
            knowledgeDocTitle: cleanTitle,
            knowledgeDocScope: doc.scope,
            knowledgeDocTargetId: targetId,
            knowledgeDocPageStart: rawChunk.pageStart,
            knowledgeDocPageEnd: rawChunk.pageEnd,
            title: chunkTitle,
            content,
            keywords: Array.from(
              new Set([cleanTitle, secTitle, ...(rawChunk.keywords || [])].map((s) => s.normalize('NFC').trim()).filter(Boolean))
            ),
            aliases: [],
            alwaysInclude: false,
            insertionOrder: 150 + idx,
            priorityWeight: 1.15,
          })
        );
      }

      if (builtChunks.length > 0) {
        this.addEntityChunks(entityKey, sig, builtChunks);
      }
      changed = true;
    }

    if (changed) {
      this.version += 1;
      this.queryMemo.clear();
    }
    return changed;
  }

  public removeKnowledgeDocument(docId: string): boolean {
    const entityKey = `kdoc:${(docId || '').trim()}`;
    if (!this.entitySignatures.has(entityKey) && !this.entityChunkIds.has(entityKey)) {
      return false;
    }
    this.removeEntity(entityKey);
    this.version += 1;
    this.queryMemo.clear();
    return true;
  }

  public clearKnowledgeDocuments(): void {
    let removed = false;
    for (const key of Array.from(this.entitySignatures.keys())) {
      if (key.startsWith('kdoc:')) {
        this.removeEntity(key);
        removed = true;
      }
    }
    if (removed) {
      this.version += 1;
      this.queryMemo.clear();
    }
  }

  public sync(
    characters: CharacterCard[],
    worldviews: GroupWorldview[],
    ltmMemories: LtmMemoryNode[] = [],
    options?: UnifiedRagSyncOptions
  ): boolean {
    const loreChunkMaxChars = resolveLoreChunkMaxChars(
      options?.settings,
      options?.loreChunkMaxChars
    );
    const incoming = new Map<string, { sig: string; build: () => UnifiedRagChunk[] }>();

    for (const c of characters) {
      const entityKey = `char:${c.id}`;
      incoming.set(entityKey, {
        sig: computeCharSignature(c, loreChunkMaxChars),
        build: () => this.buildCharacterChunks(entityKey, c, loreChunkMaxChars),
      });
    }

    for (const w of worldviews) {
      const entityKey = `world:${w.id}`;
      incoming.set(entityKey, {
        sig: computeWorldSignature(w, loreChunkMaxChars),
        build: () => this.buildWorldviewChunks(entityKey, w, loreChunkMaxChars),
      });
    }

    for (const m of ltmMemories) {
      const entityKey = `ltm:${m.id}`;
      incoming.set(entityKey, {
        sig: computeLtmSignature(m),
        build: () => [this.buildLtmChunk(entityKey, m)],
      });
    }

    let changed = false;

    for (const existingKey of Array.from(this.entitySignatures.keys())) {
      if (existingKey.startsWith('kdoc:')) continue;
      if (!incoming.has(existingKey)) {
        this.removeEntity(existingKey);
        changed = true;
      }
    }

    for (const [entityKey, item] of incoming.entries()) {
      const prevSig = this.entitySignatures.get(entityKey);
      if (prevSig === item.sig) continue;
      this.removeEntity(entityKey);
      const nextChunks = item.build();
      this.addEntityChunks(entityKey, item.sig, nextChunks);
      changed = true;
    }

    if (changed) {
      this.version += 1;
      this.queryMemo.clear();
    }
    return changed;
  }

  private removeEntity(entityKey: string): void {
    const ids = this.entityChunkIds.get(entityKey);
    if (ids) {
      for (const id of ids) {
        const chunk = this.chunksById.get(id);
        if (!chunk) continue;
        this.totalDocLength = Math.max(0, this.totalDocLength - chunk.docLength);
        for (const tok of chunk.tokens) {
          const set = this.invertedIndex.get(tok);
          if (set) {
            set.delete(id);
            if (set.size === 0) this.invertedIndex.delete(tok);
          }
        }
        for (const kw of [...chunk.keywords, ...chunk.aliases]) {
          const kLower = kw.trim().toLowerCase();
          if (!kLower) continue;
          const set = this.keywordIndex.get(kLower);
          if (set) {
            set.delete(id);
            if (set.size === 0) this.keywordIndex.delete(kLower);
          }
        }
        this.chunksById.delete(id);
      }
      this.entityChunkIds.delete(entityKey);
    }
    this.entitySignatures.delete(entityKey);
  }

  private addEntityChunks(
    entityKey: string,
    sig: string,
    chunks: UnifiedRagChunk[]
  ): void {
    const ids: string[] = [];
    for (const chunk of chunks) {
      this.chunksById.set(chunk.id, chunk);
      ids.push(chunk.id);
      this.totalDocLength += chunk.docLength;

      for (const tok of chunk.tokens) {
        let set = this.invertedIndex.get(tok);
        if (!set) {
          set = new Set<string>();
          this.invertedIndex.set(tok, set);
        }
        set.add(chunk.id);
      }

      for (const kw of [...chunk.keywords, ...chunk.aliases]) {
        const kLower = kw.trim().toLowerCase();
        if (!kLower) continue;
        let set = this.keywordIndex.get(kLower);
        if (!set) {
          set = new Set<string>();
          this.keywordIndex.set(kLower, set);
        }
        set.add(chunk.id);
      }
    }
    this.entityChunkIds.set(entityKey, ids);
    this.entitySignatures.set(entityKey, sig);
  }

  private makeChunk(
    partial: Omit<
      UnifiedRagChunk,
      'tokens' | 'termFreqs' | 'docLength' | 'tokenCost' | 'contentHash'
    >
  ): UnifiedRagChunk {
    const indexText = [
      partial.title,
      partial.keywords.join(' '),
      partial.aliases.join(' '),
      (partial.secondaryKeys || []).join(' '),
      partial.content,
    ]
      .filter(Boolean)
      .join(' ');
    const tok = tokenizeUnified(indexText);
    let docLength = 0;
    for (const freq of tok.termFreqs.values()) {
      docLength += freq;
    }
    return {
      ...partial,
      tokens: tok.allTokens,
      termFreqs: tok.termFreqs,
      docLength: Math.max(1, docLength),
      tokenCost: Math.max(8, estimateTextTokens(`${partial.title}: ${partial.content}`)),
      contentHash: fnv1aHash(partial.content.trim().toLowerCase()),
    };
  }

  private buildCharacterChunks(
    entityKey: string,
    card: CharacterCard,
    loreChunkMaxChars = 720
  ): UnifiedRagChunk[] {
    const chunks: UnifiedRagChunk[] = [];
    const baseKeywords = Array.from(
      new Set([card.name, card.nickname || '', ...(card.tags || [])].map((s) => s.trim()).filter(Boolean))
    );

    // Core identity skeleton chunk for Tier 1 (never includes visualAppearance / visualOutfits)
    const coreParts = [
      card.subtitle?.trim() ? `소개: ${card.subtitle.trim()}` : '',
      card.personality?.trim()
        ? `성격·말투: ${card.personality.trim().slice(0, 180)}`
        : '',
      !card.personality?.trim() && card.description?.trim()
        ? `개요: ${card.description.trim().slice(0, 180)}`
        : '',
    ].filter(Boolean);

    if (coreParts.length > 0) {
      chunks.push(
        this.makeChunk({
          id: `char:${card.id}:core`,
          entityKey,
          sourceType: 'char_profile',
          scope: 'character',
          characterId: card.id,
          characterName: card.name,
          worldviewId: card.worldviewId,
          title: `${card.name} 핵심 정체성`,
          content: coreParts.join(' / '),
          keywords: baseKeywords,
          aliases: card.nickname?.trim() ? [card.nickname.trim()] : [],
          alwaysInclude: false,
          isCoreIdentity: true,
          insertionOrder: 5,
          priorityWeight: 1.25,
        })
      );
    }

    if (card.description?.trim()) {
      const sections = splitProfileSections(card.description);
      let seq = 0;
      for (const sec of sections) {
        const parts = chunkText(sec.body, 320);
        for (const [idx, part] of parts.entries()) {
          const weight =
            sec.kind === 'background' || sec.kind === 'relation'
              ? 1.15
              : sec.kind === 'personality' || sec.kind === 'speech'
                ? 1.1
                : 1.0;
          chunks.push(
            this.makeChunk({
              id: `char:${card.id}:desc:${seq}`,
              entityKey,
              sourceType: 'char_profile',
              scope: 'character',
              characterId: card.id,
              characterName: card.name,
              worldviewId: card.worldviewId,
              title: parts.length > 1 ? `${sec.heading} (${idx + 1})` : sec.heading,
              content: part,
              keywords: baseKeywords,
              aliases: [],
              alwaysInclude: false,
              insertionOrder: 15 + seq,
              priorityWeight: weight,
            })
          );
          seq++;
        }
      }
    }

    if (card.personality?.trim()) {
      for (const [idx, part] of chunkText(card.personality, 320).entries()) {
        chunks.push(
          this.makeChunk({
            id: `char:${card.id}:pers:${idx}`,
            entityKey,
            sourceType: 'char_profile',
            scope: 'character',
            characterId: card.id,
            characterName: card.name,
            worldviewId: card.worldviewId,
            title: idx > 0 ? `성격 · 말투 (${idx + 1})` : '성격 · 말투',
            content: part,
            keywords: baseKeywords,
            aliases: [],
            alwaysInclude: false,
            insertionOrder: 30 + idx,
            priorityWeight: 1.05,
          })
        );
      }
    }

    if (card.scenario?.trim()) {
      for (const [idx, part] of chunkText(card.scenario, 320).entries()) {
        chunks.push(
          this.makeChunk({
            id: `char:${card.id}:scen:${idx}`,
            entityKey,
            sourceType: 'char_profile',
            scope: 'character',
            characterId: card.id,
            characterName: card.name,
            worldviewId: card.worldviewId,
            title: idx > 0 ? `기본 시나리오 (${idx + 1})` : '기본 시나리오',
            content: part,
            keywords: baseKeywords,
            aliases: [],
            alwaysInclude: false,
            insertionOrder: 40 + idx,
            priorityWeight: 1.0,
          })
        );
      }
    }

    if (card.additionalText?.trim()) {
      for (const [idx, part] of chunkText(card.additionalText, 320).entries()) {
        chunks.push(
          this.makeChunk({
            id: `char:${card.id}:add:${idx}`,
            entityKey,
            sourceType: 'char_profile',
            scope: 'character',
            characterId: card.id,
            characterName: card.name,
            worldviewId: card.worldviewId,
            title: idx > 0 ? `추가 설정 (${idx + 1})` : '추가 설정',
            content: part,
            keywords: baseKeywords,
            aliases: [],
            alwaysInclude: false,
            insertionOrder: 50 + idx,
            priorityWeight: 1.0,
          })
        );
      }
    }

    for (const entry of card.lorebook || []) {
      if (!entry.enabled || !entry.content?.trim()) continue;
      const category = inferLoreCategory(entry);
      const isAlwaysInclude = Boolean(entry.alwaysActive || entry.constant);
      const parts = isAlwaysInclude
        ? [entry.content.trim()]
        : chunkText(entry.content, loreChunkMaxChars);
      for (const [idx, part] of parts.entries()) {
        chunks.push(
          this.makeChunk({
            id: `char:${card.id}:lore:${entry.id}:${idx}`,
            entityKey,
            sourceType: 'char_lore',
            scope: 'character',
            characterId: card.id,
            characterName: card.name,
            worldviewId: card.worldviewId,
            loreCategory: category,
            title: parts.length > 1 ? `${entry.name} (${idx + 1})` : entry.name,
            content: part,
            keywords: [...(entry.keys || []), entry.name].filter(Boolean),
            aliases: [...(entry.aliases || [])].filter(Boolean),
            secondaryKeys: entry.secondaryKeys,
            selective: entry.selective,
            caseSensitive: entry.caseSensitive,
            useRegex: entry.useRegex,
            activationPercent: entry.activationPercent,
            alwaysInclude: isAlwaysInclude,
            insertionOrder: entry.insertionOrder ?? 100,
            priorityWeight: 1.15,
          })
        );
      }
    }

    return chunks;
  }

  private buildWorldviewChunks(
    entityKey: string,
    world: GroupWorldview,
    loreChunkMaxChars = 720
  ): UnifiedRagChunk[] {
    const chunks: UnifiedRagChunk[] = [];
    const worldKeys = [world.name].filter(Boolean);

    const overviewParts = [
      world.description?.trim() ? world.description.trim().slice(0, 260) : '',
      world.scenario?.trim() ? `기본 상황: ${world.scenario.trim().slice(0, 160)}` : '',
    ].filter(Boolean);

    if (overviewParts.length > 0) {
      chunks.push(
        this.makeChunk({
          id: `world:${world.id}:core`,
          entityKey,
          sourceType: 'world_overview',
          scope: 'worldview',
          worldviewId: world.id,
          worldviewName: world.name,
          title: `세계관 요약: ${world.name}`,
          content: overviewParts.join(' / '),
          keywords: worldKeys,
          aliases: [],
          alwaysInclude: true,
          isCoreIdentity: true,
          insertionOrder: 8,
          priorityWeight: 1.2,
        })
      );
    }

    if (world.description && world.description.trim().length > 260) {
      for (const [idx, part] of chunkText(world.description, 340).entries()) {
        chunks.push(
          this.makeChunk({
            id: `world:${world.id}:desc:${idx}`,
            entityKey,
            sourceType: 'world_overview',
            scope: 'worldview',
            worldviewId: world.id,
            worldviewName: world.name,
            title: `세계관 설정 (${idx + 1}): ${world.name}`,
            content: part,
            keywords: worldKeys,
            aliases: [],
            alwaysInclude: false,
            insertionOrder: 20 + idx,
            priorityWeight: 1.05,
          })
        );
      }
    }

    for (const entry of world.lorebook || []) {
      if (!entry.enabled || !entry.content?.trim()) continue;
      const category = inferLoreCategory(entry);
      const isAlwaysInclude = Boolean(entry.alwaysActive || entry.constant);
      const parts = isAlwaysInclude
        ? [entry.content.trim()]
        : chunkText(entry.content, loreChunkMaxChars);
      for (const [idx, part] of parts.entries()) {
        chunks.push(
          this.makeChunk({
            id: `world:${world.id}:lore:${entry.id}:${idx}`,
            entityKey,
            sourceType: 'world_lore',
            scope: 'worldview',
            worldviewId: world.id,
            worldviewName: world.name,
            loreCategory: category,
            title:
              parts.length > 1
                ? `${entry.name} (${idx + 1})`
                : entry.name,
            content: part,
            keywords: [...(entry.keys || []), entry.name].filter(Boolean),
            aliases: [...(entry.aliases || [])].filter(Boolean),
            secondaryKeys: entry.secondaryKeys,
            selective: entry.selective,
            caseSensitive: entry.caseSensitive,
            useRegex: entry.useRegex,
            activationPercent: entry.activationPercent,
            alwaysInclude: isAlwaysInclude,
            insertionOrder: entry.insertionOrder ?? 110,
            priorityWeight: 1.15,
          })
        );
      }
    }

    return chunks;
  }

  private buildLtmChunk(entityKey: string, m: LtmMemoryNode): UnifiedRagChunk {
    const participantIds = m.participants
      .filter((p) => p.kind === 'char')
      .map((p) => p.id);
    const participantNames = m.participants
      .filter((p) => p.kind === 'char')
      .map((p) => p.name);
    const catLabel = LTM_CATEGORY_META[inferLtmCategory(m)].label;
    const rels = m.interactions
      .slice(0, 3)
      .map((l) => `${l.fromName}↔${l.toName}: ${l.label}`)
      .join(' / ');
    const content = rels ? `[${catLabel}] ${m.summary} | 관계: ${rels}` : `[${catLabel}] ${m.summary}`;

    const ontoMeta = resolveLtmOntologyMeta(m);
    const turnRangeText = Array.isArray(m.turnRange) ? `${m.turnRange[0]}-${m.turnRange[1]}` : undefined;
    const sourceMeta: LtmOntologySource = {
      sessionId: m.source?.sessionId ?? m.sessionId,
      ...(m.source?.turnRange || turnRangeText ? { turnRange: m.source?.turnRange ?? turnRangeText } : {}),
      ...(typeof m.source?.confidence === 'number' ? { confidence: m.source.confidence } : {}),
    };

    return this.makeChunk({
      id: `ltm:${m.id}`,
      entityKey,
      sourceType: 'ltm',
      scope: 'ltm',
      ltmNodeId: m.id,
      ltmScope: m.scope,
      ltmSessionId: m.sessionId,
      ltmPrimaryCharId: m.primaryCharId,
      ltmParticipantCharIds: participantIds,
      ltmPinned: Boolean(m.pinned),
      ltmImportance: m.importance,
      ltmTurnRange: m.turnRange,
      tier: ontoMeta.tier,
      status: ontoMeta.status,
      domain: ontoMeta.domain,
      source: sourceMeta,
      title: m.title,
      content,
      keywords: [...(m.keywords || []), catLabel, ...participantNames].filter(Boolean),
      aliases: [],
      alwaysInclude: Boolean(m.pinned),
      insertionOrder: 200,
      priorityWeight: 1.0 + m.importance * 0.05,
    });
  }

  private isChunkInScope(
    chunk: UnifiedRagChunk,
    opts: UnifiedRagSearchOptions
  ): boolean {
    if (opts.onlyKnowledgeDocs && chunk.sourceType !== 'knowledge_doc') {
      return false;
    }
    if (chunk.scope === 'knowledge_doc') {
      if (opts.includeKnowledgeDocs === false) return false;
      if (opts.includeLore === false && opts.includeKnowledgeDocs !== true && !opts.onlyKnowledgeDocs) {
        return false;
      }
      if (chunk.knowledgeDocScope === 'global') return true;
      if (chunk.knowledgeDocScope === 'worldview') {
        return Boolean(opts.worldviewId && chunk.knowledgeDocTargetId === opts.worldviewId);
      }
      if (chunk.knowledgeDocScope === 'character') {
        if (opts.mode === 'solo') {
          return Boolean(opts.activeCharacterId && chunk.knowledgeDocTargetId === opts.activeCharacterId);
        }
        if (opts.mode === 'group') {
          const members = new Set(opts.participantCharacterIds || []);
          if (opts.activeCharacterId) members.add(opts.activeCharacterId);
          return Boolean(chunk.knowledgeDocTargetId && members.has(chunk.knowledgeDocTargetId));
        }
        const allowedChars = new Set<string>(opts.participantCharacterIds || []);
        if (opts.activeCharacterId) allowedChars.add(opts.activeCharacterId);
        for (const lid of opts.linkedCharacterIds || []) allowedChars.add(lid);
        if (allowedChars.size === 0) return true;
        return Boolean(chunk.knowledgeDocTargetId && allowedChars.has(chunk.knowledgeDocTargetId));
      }
      return false;
    }

    if (chunk.scope === 'ltm' && (opts.includeLtm === false || opts.ltmEnabled === false)) {
      return false;
    }
    if (chunk.scope !== 'ltm' && opts.includeLore === false) {
      return false;
    }

    if (opts.mode === 'solo') {
      if (chunk.scope === 'character') {
        return Boolean(opts.activeCharacterId && chunk.characterId === opts.activeCharacterId);
      }
      if (chunk.scope === 'worldview') {
        return Boolean(opts.worldviewId && chunk.worldviewId === opts.worldviewId);
      }
      if (chunk.scope === 'ltm') {
        if (opts.sessionId && chunk.ltmSessionId === opts.sessionId) return true;
        if (!opts.activeCharacterId) return false;
        const involvesChar =
          chunk.ltmPrimaryCharId === opts.activeCharacterId ||
          Boolean(chunk.ltmParticipantCharIds?.includes(opts.activeCharacterId));
        if (!involvesChar) return false;
        if (chunk.ltmScope === 'group') {
          return Boolean(opts.includeCharToCharInSolo ?? true);
        }
        if (
          opts.sessionId &&
          chunk.ltmSessionId !== opts.sessionId &&
          chunk.ltmSessionId !== 'manual-solo' &&
          chunk.ltmSessionId !== 'imported' &&
          !chunk.ltmPinned
        ) {
          return false;
        }
        return true;
      }
    }

    if (opts.mode === 'group') {
      const members = new Set(opts.participantCharacterIds || []);
      if (opts.activeCharacterId) members.add(opts.activeCharacterId);

      if (chunk.scope === 'character') {
        return Boolean(chunk.characterId && members.has(chunk.characterId));
      }
      if (chunk.scope === 'worldview') {
        return Boolean(opts.worldviewId && chunk.worldviewId === opts.worldviewId);
      }
      if (chunk.scope === 'ltm') {
        if (opts.sessionId && chunk.ltmSessionId === opts.sessionId) return true;
        if (chunk.ltmPrimaryCharId && members.has(chunk.ltmPrimaryCharId)) return true;
        return Boolean(
          chunk.ltmParticipantCharIds?.some((id) => members.has(id))
        );
      }
    }

    // Workshop mode
    const allowedChars = new Set<string>(opts.participantCharacterIds || []);
    if (opts.activeCharacterId) allowedChars.add(opts.activeCharacterId);
    for (const lid of opts.linkedCharacterIds || []) allowedChars.add(lid);

    if (chunk.scope === 'character') {
      if (allowedChars.size === 0) return true;
      return Boolean(chunk.characterId && allowedChars.has(chunk.characterId));
    }
    if (chunk.scope === 'worldview') {
      if (!opts.worldviewId) return false;
      return chunk.worldviewId === opts.worldviewId;
    }
    if (chunk.scope === 'ltm') {
      if (allowedChars.size === 0) return false;
      if (chunk.ltmPrimaryCharId && allowedChars.has(chunk.ltmPrimaryCharId)) return true;
      return Boolean(
        chunk.ltmParticipantCharIds?.some((id) => allowedChars.has(id))
      );
    }

    return false;
  }

  private passesActivationGate(
    chunk: UnifiedRagChunk,
    turnCount: number
  ): boolean {
    const pct = chunk.activationPercent ?? 100;
    if (pct >= 100) return true;
    if (pct <= 0) return false;
    return deterministicPercent(`${chunk.id}:${turnCount}`) < pct;
  }

  private checkLoreKeyMatch(
    chunk: UnifiedRagChunk,
    corpus: string,
    corpusLower: string,
    fullWordMatching: boolean
  ): { primaryScore: number; matched: string[] } {
    const opts = {
      caseSensitive: chunk.caseSensitive,
      useRegex: chunk.useRegex,
      fullWordMatching,
    };
    const matched: string[] = [];
    let primaryScore = 0;

    for (const kw of chunk.keywords) {
      if (doesKeyMatch(corpus, corpusLower, kw, opts)) {
        primaryScore = Math.max(primaryScore, 90);
        matched.push(kw);
      }
    }
    for (const al of chunk.aliases) {
      if (doesKeyMatch(corpus, corpusLower, al, opts)) {
        primaryScore = Math.max(primaryScore, 78);
        matched.push(al);
      }
    }

    if (primaryScore > 0 && chunk.selective && chunk.secondaryKeys?.length) {
      const ok = chunk.secondaryKeys.some((sk) =>
        doesKeyMatch(corpus, corpusLower, sk, opts)
      );
      if (!ok) return { primaryScore: 0, matched: [] };
    }

    return { primaryScore, matched };
  }

  public async warmEmbeddings(opts: UnifiedRagSearchOptions): Promise<{
    queryReady: boolean;
    embeddedChunks: number;
    provider?: string;
  }> {
    if (opts.enabled === false || !isSemanticEmbeddingUsable(opts.settings)) {
      return { queryReady: false, embeddedChunks: 0 };
    }
    const scanDepth = Math.max(1, opts.loreSettings?.scanDepth ?? 6);
    const recentSlice = (opts.recentTurns || []).slice(-scanDepth);
    const cleanQuery = (opts.query || '').normalize('NFC').trim();
    const scanCorpus = [cleanQuery, ...recentSlice, ...(opts.keywords || [])]
      .filter(Boolean)
      .join('\n');
    const scopedChunks: UnifiedRagChunk[] = [];
    for (const chunk of this.chunksById.values()) {
      if (!this.isChunkInScope(chunk, opts)) continue;
      if (
        opts.excludeSelfProfileCharId &&
        chunk.sourceType === 'char_profile' &&
        chunk.characterId === opts.excludeSelfProfileCharId
      ) {
        continue;
      }
      scopedChunks.push(chunk);
    }
    return warmSemanticEmbeddingsBatch(
      cleanQuery || scanCorpus,
      scopedChunks,
      opts.settings,
      opts.signal,
      64
    );
  }

  public async searchAsync(opts: UnifiedRagSearchOptions): Promise<UnifiedRagResult> {
    if (opts.enabled !== false && isSemanticEmbeddingUsable(opts.settings)) {
      try {
        await this.warmEmbeddings(opts);
      } catch {
        /* 임베딩 워밍 실패 시 어휘 검색으로 안전 폴백 */
      }
    }
    return this.search(opts);
  }

  public search(opts: UnifiedRagSearchOptions): UnifiedRagResult {
    const start =
      typeof performance !== 'undefined' ? performance.now() : Date.now();
    const { runtimeProfile, tokenBudget } = computeAdaptiveRagBudget(
      opts.settings,
      opts.loreSettings,
      opts.tokenBudgetOverride
    );
    const cleanQuery = (opts.query || '').trim();
    const querySummary = (cleanQuery || '(컨텍스트 자동 검색)').slice(0, 72);

    if (opts.enabled === false) {
      const trace: UnifiedRagTraceEntry = {
        id: `ur-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
        timestamp: new Date().toLocaleTimeString(),
        caller: opts.caller,
        mode: opts.mode,
        called: false,
        querySummary,
        hitCount: 0,
        tierCounts: { tier1: 0, tier2: 0, tier3: 0 },
        totalIndexed: this.chunksById.size,
        scopedCandidates: 0,
        totalTokensUsed: 0,
        tokenBudget,
        runtimeProfile,
        durationMs: 0,
        hitTitles: [],
        hopLinks: [],
        omittedAlwaysOnCount: 0,
        omittedAlwaysOnTitles: [],
        warnings: [],
      };
      if (!opts.silentPreview) recordUnifiedTrace(trace);
      return {
        hits: [],
        loreHits: [],
        ltmHits: [],
        tierCounts: { tier1: 0, tier2: 0, tier3: 0 },
        totalTokensUsed: 0,
        tokenBudget,
        runtimeProfile,
        promptBlock: '',
        omittedAlwaysOnCount: 0,
        omittedAlwaysOnTitles: [],
        warnings: [],
        trace,
        totalIndexedCount: this.chunksById.size,
        scopedCandidateCount: 0,
        emptyReason: 'disabled',
        retrievalMode: 'subword_lexical',
      };
    }

    const scanDepth = Math.max(1, opts.loreSettings?.scanDepth ?? 6);
    const recentSlice = (opts.recentTurns || []).slice(-scanDepth);
    const semanticRerankEnabled = isSemanticEmbeddingUsable(opts.settings);
    const memoKey = [
      this.version,
      semanticRerankEnabled ? semanticCacheVersion : 0,
      opts.mode,
      opts.activeCharacterId || '',
      (opts.participantCharacterIds || []).join(','),
      opts.worldviewId || '',
      opts.sessionId || '',
      opts.excludeSelfProfileCharId || '',
      opts.ltmEnabled === false ? 0 : 1,
      opts.includeLore === false ? 0 : 1,
      opts.includeKnowledgeDocs === false ? 0 : 1,
      opts.onlyKnowledgeDocs ? 1 : 0,
      opts.maxLtmHits ?? 6,
      tokenBudget,
      cleanQuery.normalize('NFC').slice(0, 160),
      fnv1aHash(recentSlice.join('\n')),
      (opts.keywords || []).join(','),
    ].join('|');

    const cached = this.queryMemo.get(memoKey);
    if (cached) {
      if (!opts.silentPreview) {
        const clonedTrace: UnifiedRagTraceEntry = {
          ...cached.trace,
          id: `ur-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
          timestamp: new Date().toLocaleTimeString(),
          caller: opts.caller,
        };
        recordUnifiedTrace(clonedTrace);
        return { ...cached, trace: clonedTrace };
      }
      return cached;
    }

    const scopedChunks: UnifiedRagChunk[] = [];
    let eligibleScopedCount = 0;
    for (const chunk of this.chunksById.values()) {
      if (this.isChunkInScope(chunk, opts)) {
        scopedChunks.push(chunk);
        const isExcludedSelfProfile = Boolean(
          opts.excludeSelfProfileCharId &&
            chunk.sourceType === 'char_profile' &&
            chunk.characterId === opts.excludeSelfProfileCharId
        );
        if (!isExcludedSelfProfile) {
          eligibleScopedCount += 1;
        }
      }
    }

    const fullWordMatching = Boolean(opts.loreSettings?.fullWordMatching);
    const activeTurnCount = opts.activeTurnCount ?? recentSlice.length;
    const maxLtmHits = Math.max(0, opts.maxLtmHits ?? 6);
    const maxTotalChars = tokenBudget * 4;

    const selectedIds = new Set<string>();
    const seenHashes = new Set<string>();
    const hits: UnifiedRagHit[] = [];
    let usedTokens = 0;
    let ltmCount = 0;

    const tryAddHit = (hit: UnifiedRagHit, tierLimitTokens: number): boolean => {
      if (selectedIds.has(hit.chunk.id)) return false;
      if (seenHashes.has(hit.chunk.contentHash)) return false;
      if (hit.chunk.sourceType === 'ltm' && ltmCount >= maxLtmHits) return false;
      if (usedTokens + hit.chunk.tokenCost > tierLimitTokens && hits.length > 0) {
        return false;
      }
      if ((usedTokens + hit.chunk.tokenCost) * 4 > maxTotalChars && hits.length > 0) {
        return false;
      }
      selectedIds.add(hit.chunk.id);
      seenHashes.add(hit.chunk.contentHash);
      usedTokens += hit.chunk.tokenCost;
      if (hit.chunk.sourceType === 'ltm') ltmCount++;
      hits.push(hit);
      return true;
    };

    // =========================================================================
    // TIER 1: Always-On Lorebook First (dedicated guaranteed budget) + Core/Pinned LTM
    // =========================================================================
    const alwaysOnLoreBudget = Math.min(tokenBudget, Math.max(220, Math.floor(tokenBudget * 0.55)));
    const tier1OtherBudget = Math.min(
      tokenBudget,
      Math.max(alwaysOnLoreBudget, Math.floor(tokenBudget * 0.6))
    );
    const alwaysOnLoreCandidates: UnifiedRagChunk[] = [];
    const otherTier1Candidates: UnifiedRagChunk[] = [];

    for (const chunk of scopedChunks) {
      if (!this.passesActivationGate(chunk, activeTurnCount)) continue;
      if (
        opts.excludeSelfProfileCharId &&
        chunk.sourceType === 'char_profile' &&
        chunk.characterId === opts.excludeSelfProfileCharId
      ) {
        continue;
      }
      const isAlwaysOnLore =
        chunk.alwaysInclude &&
        (chunk.sourceType === 'char_lore' || chunk.sourceType === 'world_lore');
      if (isAlwaysOnLore) {
        alwaysOnLoreCandidates.push(chunk);
      } else if (chunk.alwaysInclude || chunk.isCoreIdentity || chunk.ltmPinned) {
        otherTier1Candidates.push(chunk);
      }
    }

    alwaysOnLoreCandidates.sort((a, b) => {
      if (a.insertionOrder !== b.insertionOrder) return a.insertionOrder - b.insertionOrder;
      return b.priorityWeight - a.priorityWeight;
    });

    for (const chunk of alwaysOnLoreCandidates) {
      tryAddHit(
        {
          chunk,
          tier: 1,
          score: 140,
          matchedTerms: ['항상포함'],
        },
        alwaysOnLoreBudget
      );
    }

    otherTier1Candidates.sort((a, b) => {
      const aPin = a.isCoreIdentity ? 0 : a.ltmPinned ? 1 : 2;
      const bPin = b.isCoreIdentity ? 0 : b.ltmPinned ? 1 : 2;
      if (aPin !== bPin) return aPin - bPin;
      if (a.insertionOrder !== b.insertionOrder) return a.insertionOrder - b.insertionOrder;
      return b.priorityWeight - a.priorityWeight;
    });

    for (const chunk of otherTier1Candidates) {
      if (usedTokens >= tier1OtherBudget) break;
      tryAddHit(
        {
          chunk,
          tier: 1,
          score: chunk.isCoreIdentity ? 120 : chunk.ltmPinned ? 115 : 105,
          matchedTerms: [chunk.isCoreIdentity ? '핵심정체성' : chunk.ltmPinned ? '고정기억' : '항상포함'],
        },
        tier1OtherBudget
      );
    }

    // =========================================================================
    // TIER 2: Direct Relevant Chunk Search (BM25 + Exact Keyword/Alias)
    // =========================================================================
    const tier2Limit = Math.min(tokenBudget, Math.max(Math.floor(tokenBudget * 0.8), usedTokens));
    const scanCorpus = [cleanQuery, ...recentSlice, ...(opts.keywords || [])]
      .filter(Boolean)
      .join('\n');
    const scanCorpusLower = scanCorpus.toLowerCase();
    const qTok = tokenizeUnified(scanCorpus);
    const totalN = Math.max(1, this.chunksById.size);
    const avgDl = Math.max(1, this.totalDocLength / totalN);

    // Narrow candidate pool via inverted & keyword indexes while keeping regex/selective lorebooks reachable
    const scopedIdSet = new Set(scopedChunks.map((c) => c.id));
    const candidateIds = new Set<string>();

    for (const qt of qTok.allTokens) {
      const posting = this.invertedIndex.get(qt);
      if (!posting) continue;
      for (const cid of posting) {
        if (scopedIdSet.has(cid)) candidateIds.add(cid);
      }
    }
    for (const [kwLower, posting] of this.keywordIndex.entries()) {
      if (kwLower.length >= 2 && scanCorpusLower.includes(kwLower)) {
        for (const cid of posting) {
          if (scopedIdSet.has(cid)) candidateIds.add(cid);
        }
      }
    }
    for (const chunk of scopedChunks) {
      if (chunk.useRegex || chunk.sourceType === 'ltm') {
        candidateIds.add(chunk.id);
      }
    }

    const normalizedQueryForEmbed = (cleanQuery || scanCorpus).normalize('NFC').trim().slice(0, 500);
    const queryEmbedKey = fnv1aHash(normalizedQueryForEmbed);
    const queryVec = semanticRerankEnabled ? queryEmbeddingCache.get(queryEmbedKey) : undefined;
    const subwordFallbackEnabled =
      opts.settings?.mlKitGenAi?.enableSemanticRagRerank !== false || semanticRerankEnabled;
    const subwordQuerySource = (cleanQuery || recentSlice.slice(-2).join('\n')).normalize('NFC');
    const subwordQueryTok = subwordFallbackEnabled ? tokenizeUnified(subwordQuerySource) : null;

    let cachedChunkVecCount = 0;
    if (semanticRerankEnabled) {
      if (queryVec) {
        for (const chunk of scopedChunks) {
          if (
            opts.excludeSelfProfileCharId &&
            chunk.sourceType === 'char_profile' &&
            chunk.characterId === opts.excludeSelfProfileCharId
          ) {
            continue;
          }
          if (chunkEmbeddingCache.has(chunk.contentHash)) {
            candidateIds.add(chunk.id);
            cachedChunkVecCount += 1;
          }
        }
      }
      if (!opts.silentPreview) {
        scheduleUnifiedRagEmbeddingWarm(normalizedQueryForEmbed, scopedChunks, opts.settings);
      }
    } else if (subwordFallbackEnabled && scopedChunks.length <= 300) {
      for (const chunk of scopedChunks) {
        if (
          opts.excludeSelfProfileCharId &&
          chunk.sourceType === 'char_profile' &&
          chunk.characterId === opts.excludeSelfProfileCharId
        ) {
          continue;
        }
        candidateIds.add(chunk.id);
      }
    }

    const droppedUpToTurn =
      opts.activeTurnCount && opts.sentHistoryWindow && opts.sentHistoryWindow > 0
        ? Math.max(0, opts.activeTurnCount - opts.sentHistoryWindow)
        : 0;
    let maxTurnEnd = 1;
    for (const c of scopedChunks) {
      if (c.ltmTurnRange && c.ltmTurnRange[1] > maxTurnEnd) {
        maxTurnEnd = c.ltmTurnRange[1];
      }
    }

    const k1 = 1.5;
    const b = 0.75;
    const MIN_DENSE_COSINE = 0.25;
    const useHybridRrf = Boolean(semanticRerankEnabled && queryVec && cachedChunkVecCount > 0);
    const tier2Scored: UnifiedRagHit[] = [];

    interface CandidateEval {
      chunk: UnifiedRagChunk;
      lexScore: number;
      keyPrimaryScore: number;
      ltmAndOntoBonus: number;
      denseCos: number;
      matched: string[];
    }
    const evaluated: CandidateEval[] = [];

    for (const cid of candidateIds) {
      if (selectedIds.has(cid)) continue;
      const chunk = this.chunksById.get(cid);
      if (!chunk || !this.passesActivationGate(chunk, activeTurnCount)) continue;
      if (
        opts.excludeSelfProfileCharId &&
        chunk.sourceType === 'char_profile' &&
        chunk.characterId === opts.excludeSelfProfileCharId
      ) {
        continue;
      }

      let lexScore = 0;
      const matched: string[] = [];

      // 1. Exact keyword & alias match
      const keyHit = this.checkLoreKeyMatch(chunk, scanCorpus, scanCorpusLower, fullWordMatching);
      if (keyHit.primaryScore > 0) {
        lexScore += keyHit.primaryScore;
        matched.push(...keyHit.matched);
      }

      // 2. Title match
      const titleLower = chunk.title.toLowerCase();
      for (const wt of qTok.wordTokens) {
        if (wt.length >= 2 && titleLower.includes(wt)) {
          lexScore += 22;
          matched.push(wt);
          break;
        }
      }

      // 3. BM25 similarity (word tokens weight 1.0, 2-gram/3-gram weight 0.35)
      let bm25 = 0;
      for (const wt of qTok.wordTokens) {
        const tf = chunk.termFreqs.get(wt) || 0;
        if (tf === 0) continue;
        const df = this.invertedIndex.get(wt)?.size || 0;
        const idf = Math.log(1 + (totalN - df + 0.5) / (df + 0.5));
        bm25 += (idf * (tf * (k1 + 1))) / (tf + k1 * (1 - b + b * (chunk.docLength / avgDl)));
        matched.push(wt);
      }
      for (const bg of qTok.bigramTokens) {
        const tf = chunk.termFreqs.get(bg) || 0;
        if (tf === 0) continue;
        const df = this.invertedIndex.get(bg)?.size || 0;
        const idf = Math.log(1 + (totalN - df + 0.5) / (df + 0.5));
        bm25 += 0.35 * ((idf * (tf * (k1 + 1))) / (tf + k1 * (1 - b + b * (chunk.docLength / avgDl))));
      }
      lexScore += Math.round(bm25 * 14);

      // 4. Lightweight Korean subword/stem cosine boost
      if (subwordFallbackEnabled && subwordQueryTok && subwordQueryTok.termFreqs.size > 0) {
        const subwordCos = computeLexicalSubwordSimilarity(subwordQueryTok.termFreqs, chunk.termFreqs);
        if (subwordCos >= 0.18) {
          lexScore += Math.min(26, Math.round((subwordCos - 0.14) * 52));
          matched.push('유사어근');
        }
      }

      // 5. Dense cosine similarity (when query & chunk vectors are cached)
      let denseCos = -1;
      if (queryVec) {
        const chunkVec = chunkEmbeddingCache.get(chunk.contentHash);
        if (chunkVec && chunkVec.length === queryVec.length && queryVec.length > 0) {
          denseCos = cosineSimilarity(queryVec, chunkVec);
        }
      }

      // 6. LTM importance, session affinity, seam bridging & Gold/Bronze ontology authority
      let ltmAndOntoBonus = 0;
      if (chunk.sourceType === 'ltm') {
        ltmAndOntoBonus += (chunk.ltmImportance ?? 3) * 6;
        if (opts.sessionId && chunk.ltmSessionId === opts.sessionId) ltmAndOntoBonus += 18;
        if (chunk.ltmTurnRange) {
          ltmAndOntoBonus += (chunk.ltmTurnRange[1] / Math.max(1, maxTurnEnd)) * 10;
          if (droppedUpToTurn > 0 && opts.sessionId && chunk.ltmSessionId === opts.sessionId) {
            if (chunk.ltmTurnRange[0] <= droppedUpToTurn) ltmAndOntoBonus += 12;
            else ltmAndOntoBonus -= 16;
          }
        }
      }
      if (chunk.tier || chunk.status) {
        ltmAndOntoBonus += getOntologyAuthorityScore(chunk.tier, chunk.status).bonus;
      }

      evaluated.push({
        chunk,
        lexScore,
        keyPrimaryScore: keyHit.primaryScore,
        ltmAndOntoBonus,
        denseCos,
        matched,
      });
    }

    if (useHybridRrf) {
      // Reciprocal Rank Fusion (RRF): score_rrf = 1 / (60 + rank_lexical) + 1.15 / (60 + rank_dense)
      const lexRanked = evaluated
        .filter((e) => e.lexScore >= 14 || e.keyPrimaryScore > 0)
        .sort((a, b) => b.lexScore - a.lexScore);
      const lexRankMap = new Map<string, number>();
      lexRanked.forEach((e, idx) => lexRankMap.set(e.chunk.id, idx + 1));

      const denseRanked = evaluated
        .filter((e) => e.denseCos >= MIN_DENSE_COSINE)
        .sort((a, b) => b.denseCos - a.denseCos);
      const denseRankMap = new Map<string, number>();
      denseRanked.forEach((e, idx) => denseRankMap.set(e.chunk.id, idx + 1));

      for (const e of evaluated) {
        const rankLex = lexRankMap.get(e.chunk.id);
        const rankDense = denseRankMap.get(e.chunk.id);
        if (rankLex === undefined && rankDense === undefined) continue;

        const rrfScore =
          (rankLex !== undefined ? 1 / (60 + rankLex) : 0) +
          (rankDense !== undefined ? 1.15 / (60 + rankDense) : 0);

        const matchedTerms = [...e.matched];
        if (rankDense !== undefined) {
          matchedTerms.push('시맨틱');
        }

        let combined = Math.round(rrfScore * 3200);
        if (e.keyPrimaryScore > 0) {
          combined += 22;
        }
        combined += Math.round(e.ltmAndOntoBonus * 0.6);
        const finalScore = Math.round(combined * e.chunk.priorityWeight);
        if (finalScore >= 14) {
          tier2Scored.push({
            chunk: e.chunk,
            tier: 2,
            score: finalScore,
            matchedTerms: Array.from(new Set(matchedTerms)).slice(0, 6),
            rrfScore,
            ...(e.denseCos >= 0 ? { denseScore: e.denseCos } : {}),
          });
        }
      }
    } else {
      for (const e of evaluated) {
        const score = e.lexScore + e.ltmAndOntoBonus;
        const finalScore = Math.round(score * e.chunk.priorityWeight);
        if (finalScore >= 14) {
          tier2Scored.push({
            chunk: e.chunk,
            tier: 2,
            score: finalScore,
            matchedTerms: Array.from(new Set(e.matched)).slice(0, 6),
          });
        }
      }
    }

    // Ensure at least one recent same-session LTM node retains candidate score when session LTM exists
    if (
      opts.sessionId &&
      opts.ltmEnabled !== false &&
      opts.includeLtm !== false &&
      ltmCount === 0 &&
      maxLtmHits > 0 &&
      !tier2Scored.some((h) => h.chunk.sourceType === 'ltm')
    ) {
      const sessionLtmCandidates = scopedChunks
        .filter(
          (chunk) =>
            chunk.sourceType === 'ltm' &&
            chunk.ltmSessionId === opts.sessionId &&
            !selectedIds.has(chunk.id) &&
            this.passesActivationGate(chunk, activeTurnCount)
        )
        .sort((a, b) => {
          const aTurn = a.ltmTurnRange?.[1] ?? 0;
          const bTurn = b.ltmTurnRange?.[1] ?? 0;
          if (bTurn !== aTurn) return bTurn - aTurn;
          return (b.ltmImportance ?? 3) - (a.ltmImportance ?? 3);
        });
      const fallbackLtm = sessionLtmCandidates[0];
      if (fallbackLtm) {
        tier2Scored.push({
          chunk: fallbackLtm,
          tier: 2,
          score: 16,
          matchedTerms: ['세션기억'],
        });
      }
    }

    tier2Scored.sort((a, b) => {
      if (b.score !== a.score) return b.score - a.score;
      const aAuth = getOntologyAuthorityScore(a.chunk.tier, a.chunk.status).rank;
      const bAuth = getOntologyAuthorityScore(b.chunk.tier, b.chunk.status).rank;
      if (bAuth !== aAuth) return bAuth - aAuth;
      return a.chunk.insertionOrder - b.chunk.insertionOrder;
    });

    const tier2Hits: UnifiedRagHit[] = [];
    for (const hit of tier2Scored) {
      if (usedTokens >= tier2Limit) break;
      if (tryAddHit(hit, tier2Limit)) {
        tier2Hits.push(hit);
      }
    }

    // =========================================================================
    // TIER 3: 1-Hop Chain Link Expansion (remaining budget, max 4 chunks)
    // =========================================================================
    const recursiveEnabled = opts.loreSettings?.recursiveScanning !== false;
    const hopLinks: string[] = [];

    if (recursiveEnabled && tier2Hits.length > 0 && tokenBudget - usedTokens >= 60) {
      const hopSources = tier2Hits.slice(0, 5);
      const tier3Scored: UnifiedRagHit[] = [];

      for (const chunk of scopedChunks) {
        if (selectedIds.has(chunk.id) || seenHashes.has(chunk.contentHash)) continue;
        if (!this.passesActivationGate(chunk, activeTurnCount)) continue;
        if (
          opts.excludeSelfProfileCharId &&
          chunk.sourceType === 'char_profile' &&
          chunk.characterId === opts.excludeSelfProfileCharId
        ) {
          continue;
        }

        let bestHopScore = 0;
        let hopFromTitle = '';
        const matched: string[] = [];

        for (const src of hopSources) {
          if (src.chunk.id === chunk.id) continue;
          const srcText = `${src.chunk.title}\n${src.chunk.content}`;
          const srcLower = srcText.toLowerCase();

          const keyHit = this.checkLoreKeyMatch(chunk, srcText, srcLower, fullWordMatching);
          let localScore = keyHit.primaryScore > 0 ? 72 : 0;
          if (keyHit.matched.length > 0) matched.push(...keyHit.matched);

          const cleanTitle = chunk.title.replace(/\s*\(\d+\)$/, '').trim();
          if (
            localScore === 0 &&
            cleanTitle.length >= 2 &&
            !cleanTitle.includes('핵심 정체성') &&
            srcLower.includes(cleanTitle.toLowerCase())
          ) {
            localScore = 58;
            matched.push(cleanTitle);
          }

          if (localScore > bestHopScore) {
            bestHopScore = localScore;
            hopFromTitle = src.chunk.title;
          }
        }

        if (bestHopScore > 0) {
          tier3Scored.push({
            chunk,
            tier: 3,
            score: Math.round(bestHopScore * chunk.priorityWeight),
            matchedTerms: Array.from(new Set(matched)).slice(0, 4),
            hopFromTitle,
          });
        }
      }

      tier3Scored.sort((a, b) => b.score - a.score);
      const tier3Limit = Math.min(tokenBudget, usedTokens + Math.floor(tokenBudget * 0.25));
      let addedTier3 = 0;
      for (const hit of tier3Scored) {
        if (addedTier3 >= 4) break;
        if (tryAddHit(hit, tier3Limit)) {
          addedTier3++;
          if (hit.hopFromTitle) {
            hopLinks.push(`${hit.hopFromTitle} → ${hit.chunk.title}`);
          }
        }
      }
    }

    const loreHits = hits.filter((h) => h.chunk.sourceType !== 'ltm');
    const ltmHits = hits.filter((h) => h.chunk.sourceType === 'ltm');
    const knowledgeDocHits = hits.filter((h) => h.chunk.sourceType === 'knowledge_doc');

    const tierCounts = {
      tier1: hits.filter((h) => h.tier === 1).length,
      tier2: hits.filter((h) => h.tier === 2).length,
      tier3: hits.filter((h) => h.tier === 3).length,
    };

    const promptBlock = formatUnifiedRagPromptBlock(hits);

    const durationMs = Math.max(
      0,
      Math.round(
        ((typeof performance !== 'undefined' ? performance.now() : Date.now()) - start) * 10
      ) / 10
    );

    const omittedAlwaysOnTitles = alwaysOnLoreCandidates
      .filter((chunk) => !selectedIds.has(chunk.id) && !seenHashes.has(chunk.contentHash))
      .map((chunk) => chunk.title);
    const warnings: string[] = [];
    if (omittedAlwaysOnTitles.length > 0) {
      const warnMsg = `항상 포함 로어북 ${omittedAlwaysOnTitles.length}개 항목이 토큰 예산(${alwaysOnLoreBudget}/${tokenBudget}) 초과로 제외됨: ${omittedAlwaysOnTitles.join(', ')}`;
      warnings.push(warnMsg);
      if (!opts.silentPreview && typeof console !== 'undefined' && typeof console.warn === 'function') {
        console.warn(`[UnifiedRagEngine] ${warnMsg}`);
      }
    }

    const totalIndexedCount = this.chunksById.size;
    const scopedCandidateCount = eligibleScopedCount;
    const retrievalMode: UnifiedRagRetrievalMode = useHybridRrf
      ? 'hybrid_rrf'
      : semanticRerankEnabled
        ? 'hybrid_embedding'
        : 'subword_lexical';
    const emptyReason: UnifiedRagEmptyReason | undefined =
      hits.length > 0
        ? undefined
        : totalIndexedCount === 0
          ? 'no_indexed_data'
          : scopedCandidateCount === 0
            ? 'no_scoped_data'
            : 'no_query_match';

    const trace: UnifiedRagTraceEntry = {
      id: `ur-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      timestamp: new Date().toLocaleTimeString(),
      caller: opts.caller,
      mode: opts.mode,
      called: true,
      querySummary,
      hitCount: hits.length,
      tierCounts,
      totalIndexed: totalIndexedCount,
      scopedCandidates: scopedCandidateCount,
      totalTokensUsed: usedTokens,
      tokenBudget,
      runtimeProfile,
      durationMs,
      hitTitles: hits.map((h) => h.chunk.title),
      hopLinks,
      omittedAlwaysOnCount: omittedAlwaysOnTitles.length,
      omittedAlwaysOnTitles,
      warnings,
    };

    const result: UnifiedRagResult = {
      hits,
      loreHits,
      ltmHits,
      knowledgeDocHits,
      tierCounts,
      totalTokensUsed: usedTokens,
      tokenBudget,
      runtimeProfile,
      promptBlock,
      omittedAlwaysOnCount: omittedAlwaysOnTitles.length,
      omittedAlwaysOnTitles,
      warnings,
      trace,
      totalIndexedCount,
      scopedCandidateCount,
      emptyReason,
      retrievalMode,
    };

    if (this.queryMemo.size >= 24) {
      const oldestKey = this.queryMemo.keys().next().value;
      if (oldestKey) this.queryMemo.delete(oldestKey);
    }
    this.queryMemo.set(memoKey, result);

    if (!opts.silentPreview) {
      recordUnifiedTrace(trace);
    }

    return result;
  }
}

const singletonUnifiedRagEngine = new UnifiedRagIndex();

export { UnifiedRagIndex as UnifiedRagEngine };

export function getUnifiedRagEngine(): UnifiedRagIndex {
  return singletonUnifiedRagEngine;
}

export function syncUnifiedRagIndex(
  characters: CharacterCard[],
  worldviews: GroupWorldview[],
  ltmMemories: LtmMemoryNode[] = [],
  options?: UnifiedRagSyncOptions
): boolean {
  return singletonUnifiedRagEngine.sync(characters, worldviews, ltmMemories, options);
}

export function upsertKnowledgeDocuments(docs: KnowledgeDocumentInput[]): boolean {
  return singletonUnifiedRagEngine.upsertKnowledgeDocuments(docs);
}

export function removeKnowledgeDocument(docId: string): boolean {
  return singletonUnifiedRagEngine.removeKnowledgeDocument(docId);
}

export function clearKnowledgeDocuments(): void {
  singletonUnifiedRagEngine.clearKnowledgeDocuments();
}

export interface SearchKnowledgeDocsToolOptions {
  caller?: string;
  mode?: UnifiedRagMode;
  activeCharacterId?: string;
  participantCharacterIds?: string[];
  linkedCharacterIds?: string[];
  worldviewId?: string;
  settings?: EngineSettings;
  tokenBudgetOverride?: number;
  silentPreview?: boolean;
  signal?: AbortSignal;
}

export async function searchKnowledgeDocsForTool(
  query: string,
  scopeOpts: SearchKnowledgeDocsToolOptions = {}
): Promise<UnifiedRagResult> {
  return singletonUnifiedRagEngine.searchAsync({
    caller: scopeOpts.caller || 'autonomous-knowledge-docs',
    mode: scopeOpts.mode || 'solo',
    query,
    activeCharacterId: scopeOpts.activeCharacterId,
    participantCharacterIds: scopeOpts.participantCharacterIds,
    linkedCharacterIds: scopeOpts.linkedCharacterIds,
    worldviewId: scopeOpts.worldviewId,
    includeLore: false,
    includeLtm: false,
    ltmEnabled: false,
    includeKnowledgeDocs: true,
    onlyKnowledgeDocs: true,
    settings: scopeOpts.settings,
    tokenBudgetOverride: scopeOpts.tokenBudgetOverride,
    silentPreview: scopeOpts.silentPreview,
    signal: scopeOpts.signal,
  });
}

export function mergeAutonomousToolRagResults(
  base: UnifiedRagResult | null | undefined,
  extraResults: UnifiedRagResult[]
): UnifiedRagResult | null {
  const validExtras = (extraResults || []).filter((r): r is UnifiedRagResult => Boolean(r));
  if (!base && validExtras.length === 0) return null;
  if (validExtras.length === 0) return base ?? null;

  const anchor = base ?? validExtras[0];
  const mergedHits: UnifiedRagHit[] = [];
  const seenChunkIds = new Set<string>();

  const pushHit = (hit: UnifiedRagHit) => {
    const cid = hit?.chunk?.id;
    if (!cid || seenChunkIds.has(cid)) return;
    seenChunkIds.add(cid);
    mergedHits.push(hit);
  };

  if (base) {
    for (const h of base.hits) pushHit(h);
  }
  let addedFromExtras = 0;
  for (const extra of validExtras) {
    for (const h of extra.hits) {
      const before = mergedHits.length;
      pushHit(h);
      if (mergedHits.length > before) addedFromExtras += 1;
    }
  }

  const loreHits = mergedHits.filter((h) => h.chunk.sourceType !== 'ltm');
  const ltmHits = mergedHits.filter((h) => h.chunk.sourceType === 'ltm');
  const knowledgeDocHits = mergedHits.filter((h) => h.chunk.sourceType === 'knowledge_doc');
  const tierCounts = {
    tier1: mergedHits.filter((h) => h.tier === 1).length,
    tier2: mergedHits.filter((h) => h.tier === 2).length,
    tier3: mergedHits.filter((h) => h.tier === 3).length,
  };
  const totalTokensUsed = mergedHits.reduce((sum, h) => sum + (h.chunk.tokenCost || 0), 0);
  const totalIndexedCount = Math.max(
    base?.totalIndexedCount ?? base?.trace?.totalIndexed ?? 0,
    ...validExtras.map((r) => r.totalIndexedCount ?? r.trace?.totalIndexed ?? 0)
  );
  const scopedCandidateCount = Math.max(
    base?.scopedCandidateCount ?? base?.trace?.scopedCandidates ?? 0,
    ...validExtras.map((r) => r.scopedCandidateCount ?? r.trace?.scopedCandidates ?? 0)
  );
  const emptyReason: UnifiedRagEmptyReason | undefined =
    mergedHits.length > 0
      ? undefined
      : base?.emptyReason ?? validExtras[validExtras.length - 1]?.emptyReason;

  const retrievalMode: UnifiedRagRetrievalMode =
    addedFromExtras > 0 || validExtras.some((r) => r.hits.length > 0)
      ? 'autonomous_tool'
      : base?.retrievalMode ?? validExtras[0]?.retrievalMode ?? 'autonomous_tool';

  const mergedWarnings = Array.from(
    new Set([...(base?.warnings || []), ...validExtras.flatMap((r) => r.warnings || [])])
  );

  const mergedTrace: UnifiedRagTraceEntry = {
    ...anchor.trace,
    hitCount: mergedHits.length,
    tierCounts,
    totalIndexed: totalIndexedCount,
    scopedCandidates: scopedCandidateCount,
    totalTokensUsed,
    hitTitles: mergedHits.map((h) => h.chunk.title),
    warnings: mergedWarnings,
  };

  return {
    hits: mergedHits,
    loreHits,
    ltmHits,
    knowledgeDocHits,
    tierCounts,
    totalTokensUsed,
    tokenBudget: anchor.tokenBudget,
    runtimeProfile: anchor.runtimeProfile,
    promptBlock: formatUnifiedRagPromptBlock(mergedHits),
    omittedAlwaysOnCount: anchor.omittedAlwaysOnCount,
    omittedAlwaysOnTitles: anchor.omittedAlwaysOnTitles,
    warnings: mergedWarnings,
    trace: mergedTrace,
    totalIndexedCount,
    scopedCandidateCount,
    emptyReason,
    retrievalMode,
  };
}
