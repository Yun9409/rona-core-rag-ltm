import { defaultCosineSimilarity, getRagLtmAdapters } from './adapters';

export const cosineSimilarity = (a: number[], b: number[]) =>
  (getRagLtmAdapters().embedding.cosineSimilarity || defaultCosineSimilarity)(a, b);
export const embedWithMlKit = (...a: any[]) => getRagLtmAdapters().embedding.embedWithMlKit(...a);
export const isMlKitFeatureUsable = (...a: any[]) => getRagLtmAdapters().embedding.isMlKitFeatureUsable(...a);
export const summarizeWithMlKit = (...a: any[]) => getRagLtmAdapters().llm.summarizeWithMlKit(...a);

export function isSemanticEmbeddingUsable(settings?: any): boolean {
  const embeddingAdapter = getRagLtmAdapters().embedding;
  if (typeof embeddingAdapter.isSemanticEmbeddingUsable === 'function') {
    return Boolean(embeddingAdapter.isSemanticEmbeddingUsable(settings));
  }
  return Boolean(
    settings &&
      settings.mlKitGenAi?.enableSemanticRagRerank !== false &&
      embeddingAdapter.isMlKitFeatureUsable('embedding', settings)
  );
}

export async function embedTextsWithAdapter(
  texts: string[],
  opts?: { role?: 'query' | 'document'; settings?: any; signal?: AbortSignal }
): Promise<{ vectors: number[][]; provider?: string }> {
  const cleanTexts = (texts || []).map((t) => String(t ?? '').normalize('NFC'));
  if (cleanTexts.length === 0) return { vectors: [] };
  const embeddingAdapter = getRagLtmAdapters().embedding;
  if (typeof embeddingAdapter.embedTexts === 'function') {
    return embeddingAdapter.embedTexts(cleanTexts, opts);
  }
  const taskType = opts?.role === 'query' ? 'retrieval_query' : 'retrieval_document';
  const vectors: number[][] = [];
  for (const text of cleanTexts) {
    if (opts?.signal?.aborted) break;
    const res = await embeddingAdapter.embedWithMlKit({
      text,
      taskType,
      settings: opts?.settings,
      isBackground: true,
    });
    vectors.push(Array.isArray(res?.vector) ? res.vector : []);
  }
  return { vectors, provider: 'mlkit_embedding' };
}
