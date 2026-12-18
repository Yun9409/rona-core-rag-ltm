import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
  getUnifiedRagEngine,
  normalizeImportedLtmNode,
  retrieveRelevantLtmNodes,
  resolveLtmOntologyMeta,
  syncUnifiedRagIndex,
} from '../dist/index.js';

describe('rona-core-rag-ltm 경량 온톨로지 Gold/Bronze 확장', () => {
  it('신규 온톨로지 필드가 없는 기존 LTM 데이터를 에러 없이 로드하고 기본값으로 처리', () => {
    const legacyRaw = {
      id: 'ltm-legacy-1',
      scope: 'solo',
      sessionId: 'sess-1',
      sessionName: '예전 대화',
      primaryCharId: 'char-1',
      turnRange: [1, 4],
      title: '별빛 라운지 첫 만남',
      summary: '비 오는 날 라운지에서 처음 만나 대화를 나누었다.',
      detail: '창가 자리에서 따뜻한 차를 마시며 소개했다.',
      keywords: ['라운지', '첫만남'],
      emotion: '따뜻함',
      importance: 3,
      participants: [{ id: 'char-1', name: '아로나', kind: 'char' }],
      interactions: [],
      sourceExcerpt: '비 오는 라운지에서 인사했다.',
      createdAt: '2026-01-01',
    };

    const normalized = normalizeImportedLtmNode(legacyRaw);
    assert.ok(normalized);
    assert.equal(normalized.tier, undefined);
    assert.equal(normalized.status, undefined);
    assert.equal(normalized.domain, undefined);
    assert.equal(normalized.source, undefined);

    const resolved = resolveLtmOntologyMeta(normalized);
    assert.equal(resolved.tier, 'snippet');
    assert.equal(resolved.status, 'draft');
    assert.equal(resolved.domain, 'rag-memory');

    const picked = retrieveRelevantLtmNodes({
      memories: [normalized],
      query: '라운지 첫만남',
      sessionId: 'sess-1',
      participantCharIds: ['char-1'],
      maxHits: 3,
      scope: 'solo',
    });
    assert.equal(picked.length, 1);
    assert.equal(picked[0].id, 'ltm-legacy-1');
  });

  it('동일 조건에서 published page가 draft snippet보다 우선 선택·정렬된다', async () => {
    const baseNode = {
      scope: 'solo',
      sessionId: 'sess-2',
      sessionName: '세계관 세션',
      primaryCharId: 'char-1',
      turnRange: [1, 4],
      category: 'fact',
      title: '별빛 라운지 출입 규칙',
      summary: '별빛 라운지는 비 오는 밤에만 열린다.',
      detail: '별빛 라운지는 비 오는 밤에만 열린다.',
      keywords: ['별빛', '라운지', '규칙'],
      emotion: '담담함',
      importance: 3,
      participants: [{ id: 'char-1', name: '아로나', kind: 'char' }],
      interactions: [],
      sourceExcerpt: '규칙 안내',
      pinned: false,
      createdAt: '2026-12-18',
    };

    const draftSnippet = normalizeImportedLtmNode({
      ...baseNode,
      id: 'ltm-draft-snippet',
      tier: 'snippet',
      status: 'draft',
      domain: 'world-starlight',
      source: { sessionId: 'sess-2', turnRange: '1-4', confidence: 0.6 },
    });
    const publishedPage = normalizeImportedLtmNode({
      ...baseNode,
      id: 'ltm-published-page',
      summary: '별빛 라운지는 비 오는 밤에만 열리며 초대장이 필요하다.',
      tier: 'page',
      status: 'published',
      domain: 'world-starlight',
      source: { sessionId: 'sess-2', turnRange: '1-4', confidence: 0.98 },
    });
    assert.ok(draftSnippet && publishedPage);

    // 1) retrieveRelevantLtmNodes: maxHits=1일 때 draft snippet이 배열 앞에 있어도 published page가 선택됨
    const top1 = retrieveRelevantLtmNodes({
      memories: [draftSnippet, publishedPage],
      query: '별빛 라운지 규칙',
      sessionId: 'sess-2',
      participantCharIds: ['char-1'],
      maxHits: 1,
      scope: 'solo',
    });
    assert.equal(top1.length, 1);
    assert.equal(top1[0].id, 'ltm-published-page');

    // 2) unifiedRagEngine.search: Tier 2 정렬에서 published page가 draft snippet보다 상위 순위
    syncUnifiedRagIndex([], [], [draftSnippet, publishedPage]);
    const ragRes = await getUnifiedRagEngine().search({
      caller: 'ontology-test',
      mode: 'solo',
      query: '별빛 라운지 규칙',
      activeCharacterId: 'char-1',
      sessionId: 'sess-2',
      includeLtm: true,
      includeLore: false,
      maxLtmHits: 4,
    });
    assert.ok(ragRes.ltmHits.length >= 2);
    assert.equal(ragRes.ltmHits[0].chunk.ltmNodeId, 'ltm-published-page');
    assert.equal(ragRes.ltmHits[0].chunk.tier, 'page');
    assert.equal(ragRes.ltmHits[0].chunk.status, 'published');
    assert.equal(ragRes.ltmHits[0].chunk.domain, 'world-starlight');
    assert.equal(ragRes.ltmHits[0].chunk.source?.confidence, 0.98);
    assert.equal(ragRes.ltmHits[1].chunk.ltmNodeId, 'ltm-draft-snippet');
    assert.ok(ragRes.ltmHits[0].score > ragRes.ltmHits[1].score);
  });
});
