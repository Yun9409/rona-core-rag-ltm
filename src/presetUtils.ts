import { getRagLtmAdapters } from './adapters';
export const applyPresetSampling = (...a: any[]) => getRagLtmAdapters().codecs.applyPresetSampling(...a);
export const extractJsonFromLlm = <T = any>(raw: string, opts?: any): T | null => getRagLtmAdapters().codecs.extractJsonFromLlm<T>(raw, opts);
