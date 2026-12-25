import { PercentPipe } from '@angular/common';
import { Component, computed, input, OnDestroy, signal } from '@angular/core';

export const DYNAMIC_EXPERIMENTS = {
  'lopo-9': 'Leave-one-signer-out · 8 signs + UNKNOWN',
  'lopo-25': 'Leave-one-signer-out · 24 signs + UNKNOWN',
  shared: 'Clip holdout · 24 signs + UNKNOWN',
  full: 'Clip holdout · 30 words and phrases + UNKNOWN',
  baseline: 'Single-signer pilot · 8 signs + UNKNOWN',
} as const;

export type DynamicExperimentId = keyof typeof DYNAMIC_EXPERIMENTS;

interface Scores {
  accuracy: number;
  precision_macro: number;
  recall_macro: number;
  f1_macro: number;
}

interface ModelScores extends Scores {
  model: string;
}

interface Evaluation extends Scores {
  title: string;
  train?: number;
  samples: number;
  correct: number;
  matrix: number[][];
  foldScores?: ModelScores[];
  source: string;
}

interface Experiment {
  protocol: 'lopo' | 'clip_holdout';
  participants: number;
  clips: number;
  classes: string[];
  train?: number;
  validation?: number;
  test?: number;
  ranking: ModelScores[];
  winner: string;
  evaluations: Evaluation[];
  sources: string[];
}

type Reports = Partial<Record<DynamicExperimentId, Experiment>>;
const REPORT_URL = 'research-data/dynamic-experiments.json';

@Component({
  selector: 'app-dynamic-research',
  imports: [PercentPipe],
  template: `
    @if (report(); as result) {
      <section class="section" aria-labelledby="dynamic-experiment-title">
        <h2 id="dynamic-experiment-title">{{ title() }}</h2>
        @if (result.protocol === 'lopo') {
          <p>Each fold trained on one signer and evaluated clips from the other signer. Each signer has equal weight in the mean. Model selection used these development folds.</p>
          <p>Training size differs by fold. These scores describe the fold models. The demo checkpoint was refit on both signers.</p>
        } @else {
          <p>Clips were split by signer and class, with both signers represented in training, validation and test. The test measures new clips from signers seen during training.</p>
          @if (experiment() === 'full') {
            <p>Each of the five phrase classes has three test clips from one signer. The test measures isolated words and phrases.</p>
          }
        }
        <dl class="metrics">
          <div><dt>Signers</dt><dd>{{ result.participants }}</dd></div>
          <div><dt>Clips</dt><dd>{{ result.clips }}</dd></div>
          <div><dt>Classes</dt><dd>{{ result.classes.length }}</dd></div>
          @if (result.protocol === 'lopo') {
            <div><dt>Folds</dt><dd>{{ result.evaluations.length }}</dd></div>
          } @else {
            <div><dt>Train</dt><dd>{{ result.train }}</dd></div>
            <div><dt>Validation</dt><dd>{{ result.validation }}</dd></div>
            <div><dt>Test</dt><dd>{{ result.test }}</dd></div>
          }
        </dl>
        <h3>{{ result.protocol === 'lopo' ? 'Mean across held-out signers' : 'Validation ranking' }}</h3>
        <table>
          <thead><tr><th scope="col">Model</th><th scope="col">Accuracy</th><th scope="col">Macro F1</th></tr></thead>
          <tbody>
            @for (row of result.ranking; track row.model) {
              <tr><th scope="row">{{ row.model }}</th><td>{{ row.accuracy | percent:'1.2-2' }}</td><td>{{ row.f1_macro | percent:'1.2-2' }}</td></tr>
            }
          </tbody>
        </table>
        @if (result.protocol === 'lopo') {
          <h3>Development folds</h3>
          <table>
            <thead><tr><th scope="col">Fold</th><th scope="col">Train</th><th scope="col">Held out</th><th scope="col">Macro F1 by model</th></tr></thead>
            <tbody>
              @for (fold of result.evaluations; track fold.title) {
                <tr>
                  <th scope="row">{{ fold.title }}</th><td>{{ fold.train }}</td><td>{{ fold.samples }}</td>
                  <td>@for (row of fold.foldScores ?? []; track row.model) {
                    <div>{{ row.model }} {{ row.f1_macro | percent:'1.2-2' }}</div>
                  }</td>
                </tr>
              }
            </tbody>
          </table>
          <h3>{{ result.winner }} fold reports</h3>
        }
        @for (evaluation of result.evaluations; track evaluation.title) {
          @if (result.protocol === 'clip_holdout') {
            <h3>Held-out clip test · {{ result.winner }}</h3>
            <dl class="metrics">
              <div><dt>Correct clips</dt><dd>{{ evaluation.correct }} / {{ evaluation.samples }}</dd></div>
              <div><dt>Accuracy</dt><dd>{{ evaluation.accuracy | percent:'1.2-2' }}</dd></div>
              <div><dt>Macro F1</dt><dd>{{ evaluation.f1_macro | percent:'1.2-2' }}</dd></div>
              <div><dt>Macro precision</dt><dd>{{ evaluation.precision_macro | percent:'1.2-2' }}</dd></div>
              <div><dt>Macro recall</dt><dd>{{ evaluation.recall_macro | percent:'1.2-2' }}</dd></div>
            </dl>
          }
          <details>
            <summary>{{ evaluation.title }} · Per-class results and confusion matrix</summary>
            <p>{{ evaluation.correct }} of {{ evaluation.samples }} held-out clips correctly classified by {{ result.winner }}.</p>
            <div class="research-table-scroll" tabindex="0" role="region" [attr.aria-label]="evaluation.title + ' per-class results'">
              <table>
                <thead><tr><th scope="col">Class</th><th scope="col">Correct</th><th scope="col">Support</th></tr></thead>
                <tbody>
                  @for (row of evaluation.matrix; track $index; let i = $index) {
                    <tr><th scope="row">{{ result.classes[i] }}</th><td>{{ row[i] }}</td><td>{{ support(row) }}</td></tr>
                  }
                </tbody>
              </table>
            </div>
            <h4>Confusion matrix</h4>
            <p>Actual classes are rows. Predicted classes are columns.</p>
            <div class="research-table-scroll" tabindex="0" role="region" [attr.aria-label]="evaluation.title + ' confusion matrix'">
              <table class="research-confusion">
                <thead><tr><th scope="col">Actual class</th>@for (label of result.classes; track label) {<th scope="col">{{ label }}</th>}</tr></thead>
                <tbody>
                  @for (row of evaluation.matrix; track $index; let i = $index) {
                    <tr><th scope="row">{{ result.classes[i] }}</th>
                      @for (count of row; track $index; let j = $index) {<td [class.diagonal]="i === j">{{ count }}</td>}
                    </tr>
                  }
                </tbody>
              </table>
            </div>
            <p class="provenance"><code>{{ evaluation.source }}</code></p>
          </details>
        }
        <details>
          <summary>Result sources</summary>
          <ul class="provenance">@for (path of result.sources; track path) { <li><code>{{ path }}</code></li> }</ul>
          <a href="research-data/dynamic-experiments.json" download>Download aggregate results (JSON)</a>
        </details>
      </section>
    } @else {
      <p role="status" class="notice">{{ message() }}</p>
    }
  `,
})
export class DynamicResearch implements OnDestroy {
  readonly experiment = input.required<DynamicExperimentId>();
  readonly title = computed(() => DYNAMIC_EXPERIMENTS[this.experiment()]);
  readonly report = computed(() => this.reports()?.[this.experiment()]);
  readonly message = signal('Loading saved dynamic experiments.');
  private readonly reports = signal<Reports | null>(null);
  private readonly request = new AbortController();

  constructor() {
    void this.load();
  }

  private async load() {
    try {
      const response = await fetch(REPORT_URL, { signal: this.request.signal });
      if (!response.ok) throw new Error('Report unavailable');
      const manifest = await response.json();
      if (manifest.version !== 1 || !manifest.experiments) throw new Error('Unexpected report format');
      if (this.request.signal.aborted) return;
      this.reports.set(manifest.experiments);
      this.message.set('Dynamic experiment report unavailable.');
    } catch {
      if (this.request.signal.aborted) return;
    }
    this.message.set('Dynamic experiment report unavailable.');
  }

  support(row: number[]) {
    return row.reduce((total, count) => total + count, 0);
  }

  ngOnDestroy() {
    this.request.abort();
  }
}
