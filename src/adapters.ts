export interface RagLtmAdapters {
  tokens: {
    estimateTextTokens: (text: string) => number;
    getEffectiveContextSizeForRuntime: (...a: any[]) => number;
  };
  embedding: {
    isMlKitFeatureUsable: (...a: any[]) => boolean;
    embedWithMlKit: (...a: any[]) => Promise<{ vector: number[]; [k: string]: any }>;
    cosineSimilarity?: (a: number[], b: number[]) => number;
    isSemanticEmbeddingUsable?: (settings?: any) => boolean;
    embedTexts?: (
      texts: string[],
      opts?: { role?: 'query' | 'document'; settings?: any; signal?: AbortSignal }
    ) => Promise<{ vectors: number[][]; provider?: string }>;
  };
  llm: {
    sendLocalLlmChat: (...a: any[]) => Promise<any>;
    runWithAuxiliaryRouting: <T = any>(params: {
      baseSettings: any;
      models: any;
      taskKind: any;
      signal?: AbortSignal;
      onStatus?: (msg: string) => void;
      activityLabel?: string;
      task: (routedSettings: any, auxSignal: AbortSignal | undefined, meta: { usedAuxModel: boolean; [k: string]: any }) => Promise<T>;
    }) => Promise<T>;
    summarizeWithMlKit: (...a: any[]) => Promise<string>;
  };
  codecs: {
    applyPresetSampling: (...a: any[]) => any;
    extractJsonFromLlm: <T = any>(raw: string, opts?: any) => T | null;
  };
}

export function defaultCosineSimilarity(a: number[], b: number[]): number {
  const len = Math.min(a.length, b.length);
  if (len === 0) return 0;
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < len; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return denom > 0 ? dot / denom : 0;
}

let currentAdapters: RagLtmAdapters = {
  tokens: {
    estimateTextTokens: (text: string) => Math.ceil((text || '').length / 3.2),
    getEffectiveContextSizeForRuntime: (s?: { activeLlmRuntime?: string; contextSize?: number; liteRtContextSize?: number }) => {
      if (s?.activeLlmRuntime === 'aicore') return 3584;
      if (s?.activeLlmRuntime === 'litert_native') {
        return Math.max(1024, Math.round(s.liteRtContextSize || 4096));
      }
      return Math.max(1024, Math.round(s?.contextSize || 8192));
    },
  },
  embedding: {
    isMlKitFeatureUsable: () => false,
    embedWithMlKit: async () => ({ vector: [] }),
    cosineSimilarity: defaultCosineSimilarity,
  },
  llm: {
    sendLocalLlmChat: async () => { throw new Error('sendLocalLlmChat adapter not configured'); },
    runWithAuxiliaryRouting: async (params: any) => params.task(params.baseSettings, params.signal, { usedAuxModel: false }),
    summarizeWithMlKit: async () => '',
  },
  codecs: {
    applyPresetSampling: (p: any) => p,
    extractJsonFromLlm: <T = any>(raw: string, _opts?: any): T | null => { try { return JSON.parse(raw) as T; } catch { return null; } },
  },
};

export function configureRagLtmAdapters(partial: {
  tokens?: Partial<RagLtmAdapters['tokens']>;
  embedding?: Partial<RagLtmAdapters['embedding']>;
  llm?: Partial<RagLtmAdapters['llm']>;
  codecs?: Partial<RagLtmAdapters['codecs']>;
}): void {
  currentAdapters = {
    tokens: { ...currentAdapters.tokens, ...(partial.tokens || {}) },
    embedding: { ...currentAdapters.embedding, ...(partial.embedding || {}) },
    llm: { ...currentAdapters.llm, ...(partial.llm || {}) },
    codecs: { ...currentAdapters.codecs, ...(partial.codecs || {}) },
  };
}

export function getRagLtmAdapters(): RagLtmAdapters {
  return currentAdapters;
}
