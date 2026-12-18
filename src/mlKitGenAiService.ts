import { defaultCosineSimilarity, getRagLtmAdapters } from './adapters';
export const cosineSimilarity = (a: number[], b: number[]) => (getRagLtmAdapters().embedding.cosineSimilarity || defaultCosineSimilarity)(a, b);
export const embedWithMlKit = (...a: any[]) => getRagLtmAdapters().embedding.embedWithMlKit(...a);
export const isMlKitFeatureUsable = (...a: any[]) => getRagLtmAdapters().embedding.isMlKitFeatureUsable(...a);
export const summarizeWithMlKit = (...a: any[]) => getRagLtmAdapters().llm.summarizeWithMlKit(...a);
