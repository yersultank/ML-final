export type Task = 'static' | 'dynamic';

export interface Scores {
  accuracy: number;
  precision_macro: number;
  recall_macro: number;
  f1_macro: number;
}

export interface ModelScores extends Scores {
  model: string;
  epoch?: number;
}

export interface ClipEvaluation extends Scores {
  title: string;
  train?: number;
  samples: number;
  correct: number;
  matrix: number[][];
  foldScores?: ModelScores[];
  source: string;
}

export interface DynamicExperiment {
  protocol: 'lopo' | 'clip_holdout';
  participants: number;
  clips: number;
  classes: string[];
  featureSchema: string;
  epochs: number;
  seed: number;
  train?: number;
  validation?: number;
  test?: number;
  ranking: ModelScores[];
  winner: string;
  evaluations: ClipEvaluation[];
  sources: string[];
}

export interface TrainingHistory {
  model: string;
  points: { epoch: number; f1: number }[];
  selectedEpoch: number;
  source: string;
}

interface PilotArm extends ModelScores {
  schema: string;
  copies: number;
}

export interface Pilot {
  sizes: { train: number; val: number; test: number };
  rows: PilotArm[];
  selected: PilotArm & { correct: number };
  sources: string[];
}

interface WebcamOutcomes {
  attempts: number;
  accepted: number;
  outcomes: Partial<Record<'correct' | 'rejected_known' | 'wrong_or_extra_word' | 'false_accept', number>>;
}

export interface WebcamRun {
  signerScope: 'outside-training' | 'seen-in-training';
  duration: number;
  confidence: number;
  margin: number;
  completed: number;
  model: string;
  known: WebcamOutcomes;
  motion: WebcamOutcomes;
  idle: WebcamOutcomes;
  labels: { label: string; attempts: number; correct: number; rejected: number; wrong: number }[];
  misses: { prompt: string; decision: string; count: number }[];
  checkpoint: string;
  sources: string[];
}

export const RESEARCH_REPORT = 'research-data/dynamic-experiments.json';

export interface ResearchManifest {
  version: 2;
  experiments: Record<string, DynamicExperiment>;
  pilots: Record<Task, Pilot>;
  webcam: Record<string, WebcamRun>;
  histories: TrainingHistory[];
}
