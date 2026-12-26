import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
  getUnifiedRagEngine,
  mergeAutonomousToolRagResults,
  syncUnifiedRagIndex,
  tokenizeUnified,
} from '../dist/index.js';

function makeBaseCharacter(id, name, lorebook = []) {
  return {
    id,
    spec: 'charx',
    name,
    subtitle: '테스트 캐릭터',
    creator: 'test',
    version: '1.0',
    avatar: '',
    description: `${name}의 기본 캐릭터 설명입니다.`,
    personality: '차분하고 사려 깊음',
    scenario: '평범한 오후',
    firstMessage: '안녕하세요.',
    alternateGreetings: [],
    mesExample: '',
    systemPrompt: '',
    postHistoryInstructions: '',
    tags: ['테스트'],
    lorebook,
    regexScripts: [],
    assets: [],
    responseLang: '한국어',
  };
}

describe('Stage 2: 보조모델 OFF 한국어 어간·N-gram RAG 폴백 및 진단/자율 병합', () => {
  it('1) ML Kit 임베딩이 비활성(보조모델 ALL OFF) 상태에서 한국어 어미 변형 질문으로 로어북과 LTM 기억이 정상 검색된다', () => {
    const tokens = tokenizeUnified('지난번 도서관에서 약속했던 비밀 기억나?');
    assert.ok(tokens.wordTokens.includes('도서관'), '도서관에서 -> 도서관 어간 추출');
    assert.ok(tokens.wordTokens.includes('약속'), '약속했던 -> 약속 어간 추출');
    assert.ok(tokens.bigramTokens.includes('3g:도서관'), '3글자 이상 한글 어간 3-gram 생성');

    const card = makeBaseCharacter('char-aux-off-1', '세리나', [
      {
        id: 'lore-secret-library',
        name: '도서관 지하 서고의 비밀 약속',
        keys: ['지하서고'],
        content: '두 사람은 도서관 지하 서고에서 푸른 열쇠를 지키기로 비밀 약속을 나누었다.',
        enabled: true,
        alwaysActive: false,
        constant: false,
        insertionOrder: 10,
      },
    ]);

    const ltmNode = {
      id: 'ltm-secret-promise',
      scope: 'solo',
      sessionId: 'sess-aux-off-1',
      sessionName: '도서관 밤',
      primaryCharId: card.id,
      turnRange: [1, 6],
      title: '서고 열쇠 보관 기억',
      summary: '세리나와 도서관 지하 서고에서 비밀 약속을 하고 푸른 열쇠를 숨겨두었다.',
      detail: '다음 보름달에 다시 도서관에서 만나기로 했다.',
      keywords: ['열쇠', '서고'],
      emotion: '진지함',
      importance: 3,
      participants: [{ id: card.id, name: '세리나', kind: 'char' }],
      interactions: [],
      sourceExcerpt: '열쇠를 서고 뒤에 숨겼다.',
      pinned: false,
      createdAt: '2026-12-20',
    };

    syncUnifiedRagIndex([card], [], [ltmNode]);

    // PC 서버 / 보조모델 ALL OFF 시뮬레이션 (mlKitGenAi.enabled === false)
    const auxOffSettings = {
      activeLlmRuntime: 'api',
      pcServerEnabled: true,
      pcServerLlmActive: true,
      mlKitGenAi: {
        enabled: false,
        enableSemanticRagRerank: true,
      },
    };

    const res = getUnifiedRagEngine().search({
      caller: 'test:aux-off-korean-inflection',
      mode: 'solo',
      query: '지난번 도서관에서 약속했던 비밀 기억나?',
      activeCharacterId: card.id,
      sessionId: 'sess-aux-off-1',
      excludeSelfProfileCharId: card.id,
      ltmEnabled: true,
      includeLtm: true,
      includeLore: true,
      settings: auxOffSettings,
      silentPreview: true,
    });

    assert.equal(res.retrievalMode, 'subword_lexical');
    assert.equal(res.emptyReason, undefined);
    assert.ok(res.loreHits.length >= 1, '로어북이 0건이 아니라 정상 검색되어야 함');
    assert.ok(
      res.loreHits.some((h) => h.chunk.title.includes('도서관 지하 서고의 비밀 약속')),
      '도서관 지하 서고의 비밀 약속 로어북이 포함되어야 함'
    );
    assert.ok(res.ltmHits.length >= 1, 'LTM 기억 노드가 정상 검색되어야 함');
    assert.ok(
      res.hits.some((h) => h.matchedTerms.includes('유사어근')),
      '경량 유사어근 매칭 마커가 기록되어야 함'
    );
  });

  it('2) 캐릭터 기본 프로필만 있고 로어북·세계관·LTM이 0개인 1:1 채팅에서는 emptyReason === no_scoped_data를 반환한다', () => {
    const bareCard = makeBaseCharacter('char-bare-profile-only', '아리아', []);
    syncUnifiedRagIndex([bareCard], [], []);

    const res = getUnifiedRagEngine().search({
      caller: 'test:no-scoped-data',
      mode: 'solo',
      query: '오늘 날씨 어때?',
      activeCharacterId: bareCard.id,
      sessionId: 'sess-bare-1',
      excludeSelfProfileCharId: bareCard.id,
      ltmEnabled: true,
      includeLtm: true,
      includeLore: true,
      settings: {
        activeLlmRuntime: 'api',
        mlKitGenAi: { enabled: false },
      },
      silentPreview: true,
    });

    assert.equal(res.hits.length, 0);
    assert.ok((res.totalIndexedCount ?? 0) >= 1, '프로필 청크 자체는 인덱스에 존재해야 함');
    assert.equal(res.scopedCandidateCount, 0, '자기 프로필 제외 후 검색 가능한 scoped 후보는 0개여야 함');
    assert.equal(res.emptyReason, 'no_scoped_data');
  });

  it('3) mergeAutonomousToolRagResults가 초기 0건 결과와 자율 도구 검색 결과를 중복 없이 합산해 hitCount와 tierCounts를 갱신한다', () => {
    const card = makeBaseCharacter('char-merge-1', '루나', [
      {
        id: 'lore-tower',
        name: '별빛 탑의 암호',
        keys: ['별빛탑'],
        content: '별빛 탑 꼭대기 문은 은빛 회중시계로만 열린다.',
        enabled: true,
        alwaysActive: false,
        constant: false,
        insertionOrder: 10,
      },
    ]);
    const ltmNode = {
      id: 'ltm-watch',
      scope: 'solo',
      sessionId: 'sess-merge-1',
      sessionName: '탑 탐험',
      primaryCharId: card.id,
      turnRange: [1, 2],
      title: '은빛 회중시계 획득',
      summary: '시장 골목에서 루나에게 은빛 회중시계를 선물했다.',
      detail: '루나가 소중히 간직하고 있다.',
      keywords: ['회중시계', '선물'],
      emotion: '기쁨',
      importance: 4,
      participants: [{ id: card.id, name: '루나', kind: 'char' }],
      interactions: [],
      sourceExcerpt: '회중시계를 건넸다.',
      pinned: false,
      createdAt: '2026-12-21',
    };

    syncUnifiedRagIndex([card], [], [ltmNode]);

    // 초기 턴에서는 아무것도 매칭되지 않아 0건 (no_query_match)
    const initialEmpty = getUnifiedRagEngine().search({
      caller: 'test:initial-empty',
      mode: 'solo',
      query: 'zzzzz',
      activeCharacterId: card.id,
      sessionId: 'sess-other',
      excludeSelfProfileCharId: card.id,
      ltmEnabled: false,
      includeLtm: false,
      includeLore: true,
      silentPreview: true,
    });
    assert.equal(initialEmpty.hits.length, 0);
    assert.equal(initialEmpty.emptyReason, 'no_query_match');

    // 자율 도구가 별빛탑 로어북과 회중시계 LTM을 각각 검색 (중복 결과 포함)
    const loreToolRes = getUnifiedRagEngine().search({
      caller: 'autonomous-lore',
      mode: 'solo',
      query: '별빛탑 암호',
      activeCharacterId: card.id,
      sessionId: 'sess-merge-1',
      excludeSelfProfileCharId: card.id,
      includeLore: true,
      includeLtm: false,
      silentPreview: true,
    });
    const ltmToolRes = getUnifiedRagEngine().search({
      caller: 'autonomous-ltm',
      mode: 'solo',
      query: '은빛 회중시계',
      activeCharacterId: card.id,
      sessionId: 'sess-merge-1',
      excludeSelfProfileCharId: card.id,
      ltmEnabled: true,
      includeLore: false,
      includeLtm: true,
      silentPreview: true,
    });

    const merged = mergeAutonomousToolRagResults(initialEmpty, [loreToolRes, ltmToolRes, loreToolRes]);
    assert.ok(merged);
    assert.equal(merged.retrievalMode, 'autonomous_tool');
    assert.equal(merged.emptyReason, undefined);
    assert.equal(merged.loreHits.length, loreToolRes.loreHits.length, '중복 lore hit는 1회만 반영되어야 함');
    assert.equal(merged.ltmHits.length, ltmToolRes.ltmHits.length);
    assert.equal(merged.hits.length, merged.loreHits.length + merged.ltmHits.length);
    assert.equal(merged.trace.hitCount, merged.hits.length);
    assert.equal(
      merged.tierCounts.tier1 + merged.tierCounts.tier2 + merged.tierCounts.tier3,
      merged.hits.length
    );
    assert.ok(merged.totalTokensUsed > 0);
  });
});
