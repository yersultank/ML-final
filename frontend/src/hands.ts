import type { Hands, Results } from '@mediapipe/hands';
import { detectorConstructor, detectorFile } from './detector-script';

export interface VisibleHand {
  handedness: 'Left' | 'Right';
  landmarks: [number, number, number][];
}

export class HandsDetector {
  private result?: VisibleHand[];
  private pending?: Promise<VisibleHand[]>;

  private constructor(private readonly hands: Hands) {
    hands.onResults((result: Results) => {
      this.result = (result.multiHandLandmarks ?? []).flatMap((points, index): VisibleHand[] => {
        const label = result.multiHandedness?.[index]?.label;
        if ((label !== 'Left' && label !== 'Right') || points.length !== 21 ||
            points.some(point => ![point.x, point.y, point.z].every(Number.isFinite))) return [];
        return [{ handedness: label, landmarks: points.map(({ x, y, z }) => [x, y, z]) }];
      });
    });
  }

  static async create(): Promise<HandsDetector> {
    const Hands = await detectorConstructor<typeof import('@mediapipe/hands').Hands>('hands', 'Hands');
    const hands = new Hands({ locateFile: file => detectorFile('hands', file) });
    hands.setOptions({ selfieMode: false, maxNumHands: 2, modelComplexity: 1,
      minDetectionConfidence: .5, minTrackingConfidence: .5 });
    try {
      await hands.initialize();
      return new HandsDetector(hands);
    } catch (error) {
      await hands.close().catch(() => undefined);
      throw error;
    }
  }

  reset() {
    this.hands.reset();
  }

  detect(image: HTMLCanvasElement): Promise<VisibleHand[]> {
    this.result = undefined;
    const pending = this.hands.send({ image }).then(() => {
      if (!this.result) throw new Error('No hand detector result received.');
      return this.result;
    });
    this.pending = pending;
    return pending;
  }

  async close() {
    await this.pending?.catch(() => undefined);
    await this.hands.close();
  }
}
