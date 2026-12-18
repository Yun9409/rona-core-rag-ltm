import { getRagLtmAdapters } from './adapters';
export const getEffectiveContextSizeForRuntime = (...a: any[]) => getRagLtmAdapters().tokens.getEffectiveContextSizeForRuntime(...a);
export const runWithAuxiliaryRouting = <T = any>(params: {
  baseSettings: any;
  models: any;
  taskKind: any;
  signal?: AbortSignal;
  onStatus?: (msg: string) => void;
  activityLabel?: string;
  task: (routedSettings: any, auxSignal: AbortSignal | undefined, meta: { usedAuxModel: boolean; [k: string]: any }) => Promise<T>;
}): Promise<T> => getRagLtmAdapters().llm.runWithAuxiliaryRouting(params);
