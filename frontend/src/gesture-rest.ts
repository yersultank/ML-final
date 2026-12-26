import type { Landmark } from './holistic';

export interface PoseFrame { time_s: number; landmarks: Landmark[] }

const REST_SECONDS = .35;
const EXIT_REST_SECONDS = .65;
const LOST_REST_SECONDS = .95;
const MAX_FRAME_GAP = 1.2;
const MAX_SECONDS = 5;
const MAX_FRAMES = 160;

export class GestureRest {
  state: 'rest' | 'ready' | 'signing' = 'rest';
  private last?: number;
  private downSince?: number;
  private frames: PoseFrame[] = [];
  private lastRaised = 0;
  private activeSides = 0;
  private downEvidence = 0;
  private line?: number;

  reset() {
    this.state = 'rest';
    this.last = undefined;
    this.downSince = undefined;
    this.frames = [];
    this.lastRaised = 0;
    this.activeSides = 0;
    this.downEvidence = 0;
    this.line = undefined;
  }

  update(frame: PoseFrame, width: number, height: number) {
    const stamp = frame.time_s;
    const gap = this.last !== undefined && (stamp <= this.last || stamp - this.last > MAX_FRAME_GAP);
    if (gap) this.reset();
    this.last = stamp;
    const [left, right] = [frame.landmarks[11], frame.landmarks[12]];
    const span = left && right ? Math.hypot((left[0] - right[0]) * width / height, left[1] - right[1]) : 0;
    let raised = 0;
    let lowered = 0;
    let nearBottom = 0;
    const hasPose = !!(left && right && left[3] >= .5 && right[3] >= .5 && span > .02);
    if (hasPose && left && right) {
      const target = Math.min((left[1] + right[1]) / 2 + 1.1 * span, .82);
      this.line = this.line === undefined ? target : .9 * this.line + .1 * target;
      for (const [i, j, side] of [[33, 15, 1], [54, 16, 2]]) {
        const wrist = frame.landmarks[i] ?? frame.landmarks[j];
        if (!wrist || wrist[3] < .5) continue;
        if (wrist[1] < this.line) {
          raised |= side;
          if (wrist[1] >= this.line - Math.min(.12, .35 * span)) nearBottom |= side;
        } else lowered |= side;
      }
    } else {
      this.line = undefined;
    }

    if (this.state === 'rest') {
      if (!hasPose || raised) this.downSince = undefined;
      else if (this.downSince === undefined) this.downSince = stamp;
      else if (stamp - this.downSince >= REST_SECONDS) this.state = 'ready';
      return { sample: false, discarded: gap, clip: undefined, hasPose, notice: '', reviewOnly: false };
    }
    if (this.state === 'ready' && !raised) {
      this.frames = [];
      this.lastRaised = 0;
      this.activeSides = 0;
      this.downEvidence = 0;
      if (!hasPose) this.reset();
      return { sample: false, discarded: true, clip: undefined, hasPose, notice: '', reviewOnly: false };
    }
    this.frames.push(frame);
    if (raised) {
      this.lastRaised = this.frames.length;
      this.activeSides |= raised;
    }
    // Use the most recent observation of each wrist. A disappearance high in frame
    // is not a delimiter, but a wrist seen near the rest line can leave the frame.
    this.downEvidence = (this.downEvidence & ~raised) | nearBottom | lowered;
    if (this.state === 'ready' && this.frames.length >= 3) {
      this.state = 'signing';
      this.downSince = undefined;
    }
    if (stamp - this.frames[0].time_s > MAX_SECONDS || this.frames.length > MAX_FRAMES) {
      this.reset();
      return { sample: false, discarded: true, clip: undefined, hasPose,
        notice: 'Gesture timed out. Lower both hands and try again.', reviewOnly: false };
    }
    const observedRest = (lowered & this.activeSides) === this.activeSides;
    const supportedExit = (this.downEvidence & this.activeSides) === this.activeSides;
    if (this.state === 'signing' && hasPose && !raised) {
      this.downSince ??= stamp;
      const restTime = observedRest ? REST_SECONDS : supportedExit ? EXIT_REST_SECONDS : LOST_REST_SECONDS;
      if (stamp - this.downSince >= restTime) {
        const clip = this.frames.slice(0, this.lastRaised);
        this.reset();
        this.state = 'ready';
        this.last = stamp;
        const complete = clip.length >= 4 && clip.at(-1)!.time_s - clip[0].time_s >= .4;
        return { sample: false, discarded: !complete, clip: complete ? clip : undefined, hasPose,
          notice: complete ? '' : 'The gesture was too short. Hold it a little longer and retry.',
          reviewOnly: !supportedExit };
      }
    } else if (this.state === 'signing') {
      this.downSince = undefined;
    }
    return { sample: !!raised, discarded: gap, clip: undefined, hasPose, notice: '', reviewOnly: false };
  }
}
