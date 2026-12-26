import assert from 'node:assert/strict';
import { afterEach, describe, it } from 'node:test';
import {
  clearKnowledgeDocuments,
  clearUnifiedRagEmbeddingCache,
  configureRagLtmAdapters,
  getUnifiedRagEngine,
  removeKnowledgeDocument,
  searchKnowledgeDocsForTool,
  syncUnifiedRagIndex,
  upsertKnowledgeDocuments,
} from '../dist/index.js';

function makeChar(id, name, worldviewId) {
  return {
    id,
    spec: 'charx',
    name,
    subtitle: '테스트 캐릭터',
    creator: 'test',
    version: '1.0',
    avatar: '',
    description: `${name} 캐릭터 프로필`,
    personality: '차분함',
    scenario: '일상',
    firstMessage: '안녕',
    alternateGreetings: [],
    mesExample: '',
    systemPrompt: '',
    postHistoryInstructions: '',
    tags: [],
    lorebook: [],
    regexScripts: [],
    assets: [],
    worldviewId,
    responseLang: '한국어',
  };
}

function makeConceptVector(text) {
  const s = String(text || '').normalize('NFC');
  // 축 0: 원격근무 / 재택 / 출근 / 집에서 일하기 (의역 패러프레이즈 그룹)
  const remoteWork = /재택|원격|집에서\s*일|홈오피스|화상\s*근무|출근\s*없이/.test(s) ? 1 : 0;
  // 축 1: 보안 / 반출 / USB / 기밀
  const security = /보안|반출|기밀|외부\s*저장장치|USB/.test(s) ? 1 : 0;
  // 축 2: 마법 / 하늘 성채 / 에테리아
  const magic = /에테리아|하늘\s*성채|마법|시간\s*역행/.test(s) ? 1 : 0;
  // 축 3: 요리 / 레시피 / 라면
  const cooking = /요리|레시피|라면|국물/.test(s) ? 1 : 0;
  const vec = [remoteWork, security, magic, cooking, 0.05];
  const norm = Math.hypot(...vec) || 1;
  return vec.map((v) => v / norm);
}

describe('Stage 2: ML Kit 독립형 하이브리드 RRF 임베딩 및 knowledge_doc 스코프 격리', () => {
  afterEach(() => {
    clearKnowledgeDocuments();
    clearUnifiedRagEmbeddingCache();
    configureRagLtmAdapters({
      embedding: {
        isMlKitFeatureUsable: () => false,
        isSemanticEmbeddingUsable: undefined,
        embedTexts: undefined,
      },
    });
  });

  it('1) ML Kit 완전 OFF 상태에서도 커스텀 배치 임베딩 어댑터로 한국어 패러프레이즈 및 고유명사를 hybrid_rrf로 검색한다', async () => {
    const batchCalls = [];
    configureRagLtmAdapters({
      embedding: {
        isMlKitFeatureUsable: () => false,
        isSemanticEmbeddingUsable: () => true,
        embedTexts: async (texts, opts) => {
          batchCalls.push({ count: texts.length, role: opts?.role });
          return {
            vectors: texts.map((t) => makeConceptVector(t)),
            provider: 'pc_bge_m3_mock',
          };
        },
      },
    });

    const charA = makeChar('char-rrf-1', '지아', 'world-alpha');
    syncUnifiedRagIndex([charA], [], []);

    upsertKnowledgeDocuments([
      {
        docId: 'doc-hr-policy',
        docTitle: '사내 근무 규정집',
        scope: 'global',
        chunks: [
          {
            index: 0,
            title: '유연근무',
            content: '원격 근무 신청은 전날 오후 5시까지 팀장 승인을 받아야 합니다.',
            pageStart: 1,
            pageEnd: 1,
          },
          {
            index: 1,
            title: '보안 수칙',
            content: '외부 저장장치 USB로 기밀 파일을 반출하는 행위는 엄격히 금지됩니다.',
            pageStart: 2,
            pageEnd: 2,
          },
          {
            index: 2,
            title: '구내식당 안내',
            content: '구내식당 점심 라면 레시피는 특제 육수 국물을 사용합니다.',
            pageStart: 3,
            pageEnd: 3,
          },
        ],
      },
    ]);

    // syncUnifiedRagIndex 재호출 시 기존 knowledge_doc 인덱스가 유지되는지 검증
    syncUnifiedRagIndex([charA], [], []);
    assert.equal(getUnifiedRagEngine().getStats().knowledgeDocChunks, 3);

    const mlKitOffSettings = {
      activeLlmRuntime: 'api',
      pcServerEnabled: true,
      pcServerLlmActive: true,
      mlKitGenAi: {
        enabled: false,
        enableSemanticRagRerank: false,
      },
    };

    // 1-a) 어휘 겹침이 거의 없는 한국어 패러프레이즈 질의: "집에서 일하려면 어떻게 해?" -> "원격 근무 신청..."
    const paraphraseRes = await getUnifiedRagEngine().searchAsync({
      caller: 'test:hybrid-rrf-paraphrase',
      mode: 'solo',
      query: '집에서 일하려면 어떻게 해?',
      activeCharacterId: charA.id,
      worldviewId: 'world-alpha',
      excludeSelfProfileCharId: charA.id,
      settings: mlKitOffSettings,
      silentPreview: true,
    });

    assert.equal(paraphraseRes.retrievalMode, 'hybrid_rrf');
    assert.ok(paraphraseRes.hits.length >= 1);
    assert.equal(paraphraseRes.hits[0].chunk.sourceType, 'knowledge_doc');
    assert.ok(
      paraphraseRes.hits[0].chunk.content.includes('원격 근무 신청'),
      `패러프레이즈 1순위 문서가 유연근무 청크여야 함: ${paraphraseRes.hits[0].chunk.content}`
    );
    assert.ok(paraphraseRes.hits[0].matchedTerms.includes('시맨틱'));
    assert.ok((paraphraseRes.hits[0].rrfScore ?? 0) > 0);
    // 문서 청크 3건이 1회 배치 호출로 임베딩되었는지 검증
    assert.ok(
      batchCalls.some((c) => c.role === 'document' && c.count === 3),
      `문서 배치 임베딩(3건)이 호출되어야 함: ${JSON.stringify(batchCalls)}`
    );
    assert.ok(batchCalls.some((c) => c.role === 'query' && c.count === 1));

    // 1-b) 고유명사/정확 키워드 질의: "USB 반출" -> 보안 수칙 청크가 1순위로 매칭
    const exactRes = await getUnifiedRagEngine().searchAsync({
      caller: 'test:hybrid-rrf-exact',
      mode: 'solo',
      query: 'USB 반출 규정',
      activeCharacterId: charA.id,
      worldviewId: 'world-alpha',
      excludeSelfProfileCharId: charA.id,
      settings: mlKitOffSettings,
      silentPreview: true,
    });

    assert.equal(exactRes.retrievalMode, 'hybrid_rrf');
    assert.ok(exactRes.hits.length >= 1);
    assert.ok(exactRes.hits[0].chunk.content.includes('외부 저장장치 USB'));
  });

  it('2) 캐릭터/세계관/전역 knowledge_doc 스코프 격리와 searchKnowledgeDocsForTool이 정확히 동작한다', async () => {
    const charA = makeChar('char-a', '세리나', 'world-1');
    const charB = makeChar('char-b', '카엘', 'world-2');
    syncUnifiedRagIndex([charA, charB], [], []);

    upsertKnowledgeDocuments([
      {
        docId: 'doc-global',
        docTitle: '전역 공용 핸드북',
        scope: 'global',
        chunks: [{ index: 0, title: '공통', content: '전역 비밀 코드 알파벳은 오메가입니다.' }],
      },
      {
        docId: 'doc-world-1',
        docTitle: '에테리아 연대기',
        scope: 'worldview',
        targetId: 'world-1',
        chunks: [{ index: 0, title: '수도', content: '에테리아 하늘 성채에는 시간 역행 금지 조항이 있습니다.' }],
      },
      {
        docId: 'doc-world-2',
        docTitle: '심연 제국 기록',
        scope: 'worldview',
        targetId: 'world-2',
        chunks: [{ index: 0, title: '수도', content: '심연 제국 황궁은 흑요석으로 지어졌습니다.' }],
      },
      {
        docId: 'doc-char-a',
        docTitle: '세리나의 일기장',
        scope: 'character',
        targetId: 'char-a',
        chunks: [{ index: 0, title: '서약', content: '세리나는 푸른 목걸이를 서재 금고에 보관했습니다.' }],
      },
      {
        docId: 'doc-char-b',
        docTitle: '카엘의 비밀 메모',
        scope: 'character',
        targetId: 'char-b',
        chunks: [{ index: 0, title: '서약', content: '카엘은 붉은 반지를 탑 아래에 숨겼습니다.' }],
      },
    ]);

    // char-a / world-1 스코프에서는 doc-global, doc-world-1, doc-char-a만 보여야 함
    const resCharA = await searchKnowledgeDocsForTool('세리나 푸른 목걸이 금고', {
      mode: 'solo',
      activeCharacterId: 'char-a',
      worldviewId: 'world-1',
      silentPreview: true,
    });
    assert.ok(resCharA.hits.some((h) => h.chunk.knowledgeDocId === 'doc-char-a'));
    assert.ok(!resCharA.hits.some((h) => h.chunk.knowledgeDocId === 'doc-char-b'));
    assert.ok(!resCharA.hits.some((h) => h.chunk.knowledgeDocId === 'doc-world-2'));

    // char-a가 char-b 전용 문서 내용을 검색해도 노출되면 안 됨
    const leakedCharB = await searchKnowledgeDocsForTool('카엘 붉은 반지', {
      mode: 'solo',
      activeCharacterId: 'char-a',
      worldviewId: 'world-1',
      silentPreview: true,
    });
    assert.ok(!leakedCharB.hits.some((h) => h.chunk.knowledgeDocId === 'doc-char-b'));

    // char-a가 world-2 문서를 검색해도 노출되면 안 됨
    const leakedWorld2 = await searchKnowledgeDocsForTool('심연 제국 흑요석 황궁', {
      mode: 'solo',
      activeCharacterId: 'char-a',
      worldviewId: 'world-1',
      silentPreview: true,
    });
    assert.ok(!leakedWorld2.hits.some((h) => h.chunk.knowledgeDocId === 'doc-world-2'));

    // 전역 문서는 모든 캐릭터에서 조회 가능
    const globalHit = await searchKnowledgeDocsForTool('전역 비밀 코드 오메가', {
      mode: 'solo',
      activeCharacterId: 'char-b',
      worldviewId: 'world-2',
      silentPreview: true,
    });
    assert.ok(globalHit.hits.some((h) => h.chunk.knowledgeDocId === 'doc-global'));

    // 문서 삭제 검증
    assert.equal(removeKnowledgeDocument('doc-char-a'), true);
    assert.equal(removeKnowledgeDocument('doc-char-a'), false);
    const afterRemove = await searchKnowledgeDocsForTool('세리나 푸른 목걸이 금고', {
      mode: 'solo',
      activeCharacterId: 'char-a',
      worldviewId: 'world-1',
      silentPreview: true,
    });
    assert.ok(!afterRemove.hits.some((h) => h.chunk.knowledgeDocId === 'doc-char-a'));
  });
});
