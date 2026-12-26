import { Injectable, signal } from '@angular/core';
import type { Lesson } from './academy-lessons';
import type { VisibleHand } from './hands';
import { HOLISTIC_SCHEMA, type Landmark } from './holistic';
import type { CapturedClip } from './timed-capture';

export const HAND_SCHEMA = 'mediapipe_hands_unmirrored_v1';
const STORAGE_KEY = 'signbridge-academy-v1';

type ModelKey = 'letters' | 'motion-letters' | 'core' | 'new-words' | 'full-vocabulary';

export interface AcademyModel {
  key: ModelKey;
  model_version: string;
  labels: string[];
  landmark_schema: typeof HAND_SCHEMA | typeof HOLISTIC_SCHEMA;
}

const outcomes = ['match', 'different', 'uncertain', 'unknown', 'no_hand', 'one_hand', 'bad_recording', 'shoulders_missing'] as const;
export type PracticeStatus = typeof outcomes[number];
export type PracticeResult = { status: PracticeStatus; label: string | null };

@Injectable({ providedIn: 'root' })
export class AcademyModels {
  readonly models = signal<AcademyModel[]>([]);
  readonly state = signal<'loading' | 'ready' | 'offline'>('loading');

  constructor() {
    void this.refresh();
  }

  async refresh() {
    this.state.set('loading');
    try {
      const response = await fetch('/api/v1/academy/capabilities', { signal: AbortSignal.timeout(5000), cache: 'no-store' });
      if (!response.ok) throw new Error();
      const payload = await response.json();
      if (!Array.isArray(payload.models)) throw new Error();
      const models = payload.models.filter((model: AcademyModel) =>
        ['letters', 'motion-letters', 'core', 'new-words', 'full-vocabulary'].includes(model?.key) &&
        model.landmark_schema === (model.key === 'letters' ? HAND_SCHEMA : HOLISTIC_SCHEMA) &&
        typeof model.model_version === 'string' && Array.isArray(model.labels) &&
        model.labels.every((label: unknown) => typeof label === 'string' && /^[A-Z_]+$/.test(label)));
      this.models.set(models);
      this.state.set('ready');
    } catch {
      this.models.set([]);
      this.state.set('offline');
    }
  }

  forLesson(lesson: Lesson) {
    const order: ModelKey[] = lesson.group === 'Letters' ? ['letters', 'motion-letters'] : ['core', 'new-words', 'full-vocabulary'];
    for (const key of order) {
      const model = this.models().find(model => model.key === key && model.labels.includes(lesson.label));
      if (model) return model;
    }
    return undefined;
  }
}

export async function checkLesson<T extends VisibleHand[] | Landmark[]>(
  model: AcademyModel, target: string, clip: CapturedClip<T>, signal: AbortSignal,
): Promise<PracticeResult> {
  const frames = model.landmark_schema === HAND_SCHEMA ? clip.frames.map(frame => frame.landmarks) : clip.frames;
  const response = await fetch(`/api/v1/academy/${model.key}/check`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, signal,
    body: JSON.stringify({ schema: model.landmark_schema, target, width: clip.width, height: clip.height, frames }),
  });
  if (!response.ok) throw new Error('Practice model unavailable');
  const result = await response.json();
  const named = result.status === 'match' || result.status === 'different';
  if (result.model_version !== model.model_version || !outcomes.includes(result.status) ||
      (named && (!model.labels.includes(result.label) || (result.status === 'match') !== (result.label === target))) ||
      (!named && result.label !== null)) throw new Error('Unexpected practice response');
  return { status: result.status, label: result.label };
}

export interface LessonProgress { attempts: number; matches: number }
type Progress = Record<string, LessonProgress>;

@Injectable({ providedIn: 'root' })
export class AcademyProgress {
  readonly records = signal<Progress>({});
  readonly sessionOnly = signal(false);
  readonly guide = signal(true);

  constructor() {
    try {
      const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) ?? 'null');
      if (saved?.version === 1 && saved.records && typeof saved.records === 'object') {
        const records = Object.entries<LessonProgress>(saved.records).filter(([id, row]) =>
          /^[a-z][a-z-]*$/.test(id) && row && Number.isInteger(row.attempts) && Number.isInteger(row.matches) &&
          row.attempts > 0 && row.matches >= 0 && row.matches <= row.attempts);
        this.records.set(Object.fromEntries(records));
      }
    } catch {
      this.sessionOnly.set(true);
    }
  }

  record(lesson: Lesson, result: PracticeResult) {
    this.records.update(records => {
      const previous = records[lesson.id] ?? { attempts: 0, matches: 0 };
      return { ...records, [lesson.id]: { attempts: previous.attempts + 1,
        matches: previous.matches + Number(result.status === 'match') } };
    });
    this.save();
  }

  reset() {
    this.records.set({});
    this.save();
  }

  private save() {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify({ version: 1, records: this.records() }));
      this.sessionOnly.set(false);
    } catch {
      this.sessionOnly.set(true);
    }
  }
}
