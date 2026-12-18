import { getRagLtmAdapters } from './adapters';
export const estimateTextTokens = (text: string) => getRagLtmAdapters().tokens.estimateTextTokens(text);
export const sendLocalLlmChat = (...a: any[]) => getRagLtmAdapters().llm.sendLocalLlmChat(...a);
