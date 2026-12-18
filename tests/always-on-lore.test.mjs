import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
  computeAdaptiveRagBudget,
  getUnifiedRagEngine,
  resolveLoreChunkMaxChars,
  syncUnifiedRagIndex,
} from '../dist/index.js';

function makeLongText(prefix, repeatCount) {
  return `${prefix} ` + Array.from({ length: repeatCount }, (_, i) => `세부세계관규칙문장${i + 1}입니다.`).join(' ');
}

describe('unifiedRagEngine always-on 로어북 보호 및 대용량 ctx 예산', () => {
  it('340자를 넘는 긴 always-on 로어북이 분할 없이 원문 통째로 고정 LTM보다 우선 채택되고 예산 초과 시 경고를 반환한다', () => {
    const longAlwaysOn1 = makeLongText('핵심법칙1:', 45); // > 650 chars
    const longAlwaysOn2 = makeLongText('핵심법칙2:', 45); // > 650 chars
    const longAlwaysOn3 = makeLongText('핵심법칙3:', 45); // > 650 chars
    assert.ok(longAlwaysOn1.length > 500, '테스트용 always-on 로어북은 500자 이상이어야 함');

    const card = {
      id: 'char-always-on-test',
      spec: 'charx',
      name: '세라',
      subtitle: '테스트 캐릭터',
      creator: 'test',
      version: '1.0',
      avatar: '',
      description: '설명',
      personality: '차분함',
      scenario: '도서관',
      firstMessage: '안녕',
      alternateGreetings: [],
      mesExample: '',
      systemPrompt: '',
      postHistoryInstructions: '',
      tags: ['테스트'],
      lorebook: [
        {
          id: 'lore-ao-1',
          name: '절대 규칙 1',
          keys: [],
          content: longAlwaysOn1,
          enabled: true,
          alwaysActive: true,
          constant: true,
          insertionOrder: 10,
        },
        {
          id: 'lore-ao-2',
          name: '절대 규칙 2',
          keys: [],
          content: longAlwaysOn2,
          enabled: true,
          alwaysActive: true,
          constant: true,
          insertionOrder: 20,
        },
        {
          id: 'lore-ao-3',
          name: '절대 규칙 3',
          keys: [],
          content: longAlwaysOn3,
          enabled: true,
          alwaysActive: true,
          constant: true,
          insertionOrder: 30,
        },
      ],
      regexScripts: [],
      assets: [],
      responseLang: '한국어',
    };

    const pinnedLtm = {
      id: 'ltm-pinned-1',
      scope: 'solo',
      sessionId: 'sess-ao-1',
      sessionName: '세션',
      primaryCharId: 'char-always-on-test',
      turnRange: [1, 4],
      title: '고정 기억',
      summary: makeLongText('고정장기기억:', 35),
      detail: '상세',
      keywords: ['기억'],
      emotion: '평온',
      importance: 5,
      participants: [{ id: 'char-always-on-test', name: '세라', kind: 'char' }],
      interactions: [],
      sourceExcerpt: '발췌',
      pinned: true,
      createdAt: '2026-12-19',
    };

    syncUnifiedRagIndex([card], [], [pinnedLtm]);

    // 1) 충분한 예산에서는 긴 always-on 항목이 340자 분할 없이 원문 통째로 포함됨
    const fullRes = getUnifiedRagEngine().search({
      caller: 'test:always-on-full',
      mode: 'solo',
      query: '아무 말이나 입력',
      activeCharacterId: card.id,
      sessionId: 'sess-ao-1',
      excludeSelfProfileCharId: card.id,
      ltmEnabled: true,
      includeLtm: true,
      includeLore: true,
      tokenBudgetOverride: 6000,
      silentPreview: true,
    });

    const ao1Hits = fullRes.loreHits.filter((h) => h.chunk.id.includes('lore-ao-1'));
    assert.equal(ao1Hits.length, 1, 'always-on 항목은 청크 분할 없이 단일 항목이어야 함');
    assert.equal(ao1Hits[0].chunk.title, '절대 규칙 1', '제목에 (1)/(2) 분할 접미사가 붙지 않아야 함');
    assert.equal(ao1Hits[0].chunk.content, longAlwaysOn1, '원문 전체가 보존되어야 함');
    assert.equal(fullRes.omittedAlwaysOnCount, 0);
    assert.deepEqual(fullRes.omittedAlwaysOnTitles, []);

    // 2) 빠듯한 예산에서는 always-on 로어북이 고정 LTM보다 먼저 채택되고, 초과된 always-on은 경고 메타로 보고됨
    const tightRes = getUnifiedRagEngine().search({
      caller: 'test:always-on-tight',
      mode: 'solo',
      query: '아무 말이나 입력',
      activeCharacterId: card.id,
      sessionId: 'sess-ao-1',
      excludeSelfProfileCharId: card.id,
      ltmEnabled: true,
      includeLtm: true,
      includeLore: true,
      tokenBudgetOverride: 950,
      silentPreview: true,
    });

    assert.ok(
      tightRes.loreHits.some((h) => h.chunk.title === '절대 규칙 1' && h.chunk.content === longAlwaysOn1),
      '최우선 always-on 로어북이 고정 LTM에 밀리지 않고 원문 그대로 채택되어야 함'
    );
    assert.ok(tightRes.omittedAlwaysOnCount >= 1, '예산 초과로 빠진 always-on 항목 수가 기록되어야 함');
    assert.ok(
      tightRes.omittedAlwaysOnTitles.includes('절대 규칙 3'),
      '제외된 always-on 항목 이름이 메타에 포함되어야 함'
    );
    assert.ok(tightRes.warnings.length >= 1, '경고 메시지가 반환되어야 함');
  });

  it('API 대용량 ctx_size(32K/64K)에서 tokenBudget 상한이 4800을 넘어 확장되고 일반 청크 크기도 상향된다', () => {
    const budget32k = computeAdaptiveRagBudget(
      { activeLlmRuntime: 'api', contextSize: 32768 },
      { scanDepth: 6, tokenBudget: 2048, recursiveScanning: true, fullWordMatching: false }
    );
    const budget64k = computeAdaptiveRagBudget(
      { activeLlmRuntime: 'api', contextSize: 65536 },
      { scanDepth: 6, tokenBudget: 2048, recursiveScanning: true, fullWordMatching: false }
    );
    assert.ok(budget32k.tokenBudget > 4800, `32K API 예산은 4800 초과여야 함 (실제: ${budget32k.tokenBudget})`);
    assert.ok(budget64k.tokenBudget > budget32k.tokenBudget, '64K 예산이 32K보다 커야 함');

    assert.ok(resolveLoreChunkMaxChars({ activeLlmRuntime: 'api', contextSize: 16384 }) >= 800);
    assert.ok(resolveLoreChunkMaxChars({ activeLlmRuntime: 'litert_native', contextSize: 4096, liteRtContextSize: 4096 }) <= 450);
  });
});
