import type { VisibleHand } from './hands';
import { HOLISTIC_SCHEMA, type Landmark } from './holistic';
import { HAND_SCHEMA } from './academy-state';
import type { CapturedClip } from './timed-capture';

export const TRANSLATION_SCOPES = ['all', 'words', 'new-words', 'letters'] as const;
export type TranslationScope = typeof TRANSLATION_SCOPES[number];
export interface ScopeCapabilities { labels: string[]; letters: boolean; dynamic: boolean; auto: boolean }
export type TranslationCapabilities = Record<TranslationScope, ScopeCapabilities>;

export interface EventInput {
  dynamic?: CapturedClip<Landmark[]>;
  letters?: { width: number; height: number; frames: VisibleHand[][] };
}

export interface TranslationResult {
  status: 'recognized' | 'review' | 'retry';
  label: string | null;
  choices: string[];
}

export async function loadTranslationCapabilities(signal: AbortSignal): Promise<TranslationCapabilities> {
  const response = await fetch('/api/v1/translator/capabilities', { signal, cache: 'no-store' });
  if (!response.ok) throw new Error('Model unavailable');
  const data = await response.json();
  if (!TRANSLATION_SCOPES.every(scope => Array.isArray(data.scopes?.[scope]?.labels))) {
    throw new Error('Unexpected translator capabilities');
  }
  return data.scopes;
}

export async function translateEvent(scope: TranslationScope, clip: EventInput,
                                     capabilities: ScopeCapabilities, signal: AbortSignal): Promise<TranslationResult> {
  const response = await fetch('/api/v1/translator/event', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, signal,
    body: JSON.stringify({ scope, dynamic: clip.dynamic && { schema: HOLISTIC_SCHEMA, ...clip.dynamic },
      letters: clip.letters && { schema: HAND_SCHEMA, ...clip.letters } }),
  });
  if (!response.ok) throw new Error('Model unavailable');
  const result = await response.json();
  if (!['recognized', 'review', 'retry'].includes(result.status) || !Array.isArray(result.choices) ||
      !result.choices.every((label: string) => capabilities.labels.includes(label)) ||
      (result.status === 'recognized' ? !capabilities.labels.includes(result.label) : result.label !== null)) {
    throw new Error('Unexpected translator result');
  }
  return result;
}
