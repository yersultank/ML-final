import type { Landmark } from './holistic';

export const LANDMARK_SCHEMA = 'mediapipe_holistic_unmirrored_v1';

export interface ModelCapabilities {
  model_version: string;
  labels: string[];
}

export interface ClipFrame {
  time_s: number;
  landmarks: Landmark[];
}

export interface TimedClip {
  width: number;
  height: number;
  frames: ClipFrame[];
}

type Rejection = 'unknown' | 'no_hand' | 'uncertain' | 'bad_recording';

export type ClipResult =
  | { status: 'recognized'; label: string; score: number }
  | { status: Rejection };

export async function loadCapabilities(signal: AbortSignal): Promise<ModelCapabilities> {
  const response = await fetch('/api/v1/capabilities', { signal, cache: 'no-store' });
  if (!response.ok) throw new Error('Inference service unavailable');
  const capabilities = await response.json();
  if (capabilities.status !== 'available' || capabilities.mode !== 'timed_clip' ||
      capabilities.landmark_schema !== LANDMARK_SCHEMA || typeof capabilities.model_version !== 'string' ||
      !Array.isArray(capabilities.labels) || !capabilities.labels.length ||
      !capabilities.labels.every((label: unknown) => typeof label === 'string' && /^[A-Z_]+$/.test(label))) {
    throw new Error('Model unavailable');
  }
  return { model_version: capabilities.model_version, labels: capabilities.labels };
}

export async function recognizeClip(
  clip: TimedClip, capabilities: ModelCapabilities, signal: AbortSignal,
): Promise<ClipResult> {
  const response = await fetch('/api/v1/dynamic/clip', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ schema: LANDMARK_SCHEMA, ...clip }), signal,
  });
  if (!response.ok) throw new Error('The local model could not score the clip.');
  const result = await response.json();
  if (result.model_version !== capabilities.model_version) throw new Error('The local model changed.');
  if (['unknown', 'no_hand', 'uncertain', 'bad_recording'].includes(result.status) && result.label === null) {
    return { status: result.status };
  }
  if (result.status !== 'recognized' || !capabilities.labels.includes(result.label) ||
      !Array.isArray(result.candidates)) throw new Error('Invalid model result.');
  const top = result.candidates[0];
  if (top?.label !== result.label || !Number.isFinite(top.score) || top.score < 0 || top.score > 1) {
    throw new Error('Invalid model score.');
  }
  return { status: 'recognized', label: result.label, score: top.score };
}
