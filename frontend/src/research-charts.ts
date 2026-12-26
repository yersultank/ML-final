import { PercentPipe } from '@angular/common';
import { Component, computed, input, signal } from '@angular/core';
import type { ModelScores, TrainingHistory } from './research-data';

@Component({
  selector: 'app-research-ranking',
  imports: [PercentPipe],
  template: `
    <h3>{{ title() }}</h3>
    <div class="research-chart" aria-hidden="true">
      <div class="research-chart-scale"><span>0%</span><span>50%</span><span>100%</span></div>
      @for (row of rows(); track row.model) {
        <div class="research-bar-row">
          <strong>{{ row.model }}</strong>
          <span class="research-bar-track"><span [style.width.%]="row.f1_macro * 100"></span></span>
          <span class="research-chart-value">{{ row.f1_macro | percent:'1.2-2' }}</span>
        </div>
      }
    </div>
    <div class="research-table-scroll" tabindex="0" role="region" [attr.aria-label]="title()">
      <table>
        <thead><tr><th scope="col">Model</th><th scope="col">Accuracy</th><th scope="col">Macro F1</th>
          @if (showEpoch()) { <th scope="col">Selected epoch</th> }
        </tr></thead>
        <tbody>
          @for (row of rows(); track row.model) {
            <tr><th scope="row">{{ row.model }}</th><td>{{ row.accuracy | percent:'1.2-2' }}</td>
              <td>{{ row.f1_macro | percent:'1.2-2' }}</td>
              @if (showEpoch()) { <td>{{ row.epoch ?? '—' }}</td> }
            </tr>
          }
        </tbody>
      </table>
    </div>
  `,
})
export class ResearchRanking {
  readonly title = input.required<string>();
  readonly rows = input.required<Pick<ModelScores, 'model' | 'accuracy' | 'f1_macro' | 'epoch'>[]>();
  readonly showEpoch = computed(() => this.rows().some(row => row.epoch !== undefined));
}

@Component({
  selector: 'app-research-history',
  imports: [PercentPipe],
  template: `
    <h3>Validation macro F1 by epoch</h3>
    @if (current(); as history) {
      <div class="actions" role="group" aria-label="Training curve model">
        @for (item of histories(); track item.model) {
          <button type="button" [attr.aria-pressed]="history.model === item.model"
            (click)="selected.set(item.model)">{{ item.model }}</button>
        }
      </div>
      <figure class="research-history">
        <div class="research-history-axis" aria-hidden="true"><span>100%</span><span>50%</span><span>0%</span></div>
        <div>
          <svg viewBox="0 0 600 220" preserveAspectRatio="none" role="img"
            [attr.aria-label]="history.model + ' validation macro F1 over ' + history.points.length + ' epochs'">
            <path d="M0 10H600 M0 110H600 M0 210H600" class="research-history-grid" />
            <polyline [attr.points]="line()" class="research-history-line" />
            <line [attr.x1]="selectedX()" y1="10" [attr.x2]="selectedX()" y2="210" class="research-history-marker" />
          </svg>
          <div class="research-history-ticks" aria-hidden="true"><span>Epoch 1</span><span>{{ history.points.length }}</span></div>
        </div>
        <figcaption>Selected epoch {{ history.selectedEpoch }} ·
          {{ history.points[history.selectedEpoch - 1].f1 | percent:'1.2-2' }} validation macro F1
        </figcaption>
      </figure>
      <details>
        <summary>Epoch values</summary>
        <div class="research-table-scroll" tabindex="0" role="region" aria-label="Epoch values">
          <table>
            <thead><tr><th scope="col">Epoch</th><th scope="col">Validation macro F1</th></tr></thead>
            <tbody>
              @for (point of history.points; track point.epoch) {
                <tr><th scope="row">{{ point.epoch }}</th><td>{{ point.f1 | percent:'1.2-2' }}</td></tr>
              }
            </tbody>
          </table>
        </div>
        <p class="provenance"><code>{{ history.source }}</code></p>
      </details>
    } @else {
      <p>Saved history source unavailable.</p>
    }
  `,
})
export class ResearchHistory {
  readonly histories = input.required<TrainingHistory[]>();
  readonly selected = signal('');
  readonly current = computed(() => this.histories().find(item => item.model === this.selected()) ?? this.histories()[0]);
  readonly line = computed(() => {
    const history = this.current();
    return history?.points.map(point => `${this.x(point.epoch, history.points.length)},${210 - point.f1 * 200}`).join(' ');
  });
  readonly selectedX = computed(() => {
    const history = this.current();
    return history ? this.x(history.selectedEpoch, history.points.length) : 0;
  });

  private x(epoch: number, total: number) {
    return 3 + 594 * (epoch - 1) / Math.max(1, total - 1);
  }
}
