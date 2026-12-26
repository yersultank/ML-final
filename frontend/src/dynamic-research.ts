import { PercentPipe } from '@angular/common';
import { Component, computed, input } from '@angular/core';
import { ResearchRanking } from './research-charts';
import { RESEARCH_REPORT, type DynamicExperiment } from './research-data';

export const DYNAMIC_EXPERIMENTS = {
  'lopo-new8': 'Leave-one-signer-out · 8 new words',
  'lopo-9': 'Leave-one-signer-out · 8 signs + UNKNOWN',
  'lopo-25': 'Leave-one-signer-out · 24 signs + UNKNOWN',
  shared: 'Clip holdout · 24 signs + UNKNOWN',
  full: 'Clip holdout · 30 words and phrases + UNKNOWN',
  baseline: 'Single-signer pilot · 8 signs + UNKNOWN',
} as const;

export type DynamicExperimentId = keyof typeof DYNAMIC_EXPERIMENTS;

@Component({
  selector: 'app-dynamic-research',
  imports: [PercentPipe, ResearchRanking],
  template: `
    @if (report(); as result) {
      <section class="section" aria-labelledby="dynamic-experiment-title">
        <h2 id="dynamic-experiment-title">{{ title() }}</h2>
        @if (result.protocol === 'lopo') {
          <p>Each fold trained on one signer and evaluated clips from the other signer. Each signer has equal weight in the mean. Model selection used these development folds.</p>
          <p>Training size differs by fold. These scores describe the fold models. The demo checkpoint was refit on both signers.</p>
          @if (experiment() === 'lopo-new8') {
            <p>The eight-word model was trained on target words only. Its refit was evaluated separately in Webcam tests.</p>
          }
        } @else {
          <p>Clips were split by signer and class, with both signers represented in training, validation and test. The test measures new clips from signers seen during training.</p>
          @if (experiment() === 'full') {
            <p>Each of the five additional phrase classes has three test clips from one signer. The test measures isolated words and phrases.</p>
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
        <p>Feature schema <code>{{ result.featureSchema }}</code> ·
          {{ result.epochs }} {{ result.protocol === 'lopo' ? 'fixed epochs per fold' : 'maximum epochs' }} ·
          {{ result.protocol === 'lopo' ? 'Base seed' : 'Seed' }} {{ result.seed }}</p>
        <app-research-ranking [rows]="result.ranking" [title]="result.protocol === 'lopo'
          ? 'Mean macro F1 across held-out signers' : 'Validation macro F1 by model'" />
        @if (result.protocol === 'lopo') {
          <h3>Development folds</h3>
          <div class="research-table-scroll" tabindex="0" role="region" aria-label="Development folds">
            <table>
              <thead><tr><th scope="col">Fold</th><th scope="col">Train</th><th scope="col">Held out</th>
                <th scope="col">{{ result.winner }} correct</th><th scope="col">Macro F1 by model</th></tr></thead>
              <tbody>
                @for (fold of result.evaluations; track fold.title) {
                  <tr>
                    <th scope="row">{{ fold.title }}</th><td>{{ fold.train }}</td><td>{{ fold.samples }}</td><td>{{ fold.correct }}</td>
                    <td>@for (row of fold.foldScores ?? []; track row.model) {
                      <div>{{ row.model }} {{ row.f1_macro | percent:'1.2-2' }}</div>
                    }</td>
                  </tr>
                }
              </tbody>
            </table>
          </div>
          <h3>{{ result.winner }} fold reports</h3>
        }
        @for (evaluation of result.evaluations; track evaluation.title; let foldIndex = $index) {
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
                <thead><tr><th scope="col">Class</th><th scope="col">Correct</th><th scope="col">Support</th>
                  <th scope="col">Precision</th><th scope="col">Recall</th><th scope="col">F1</th></tr></thead>
                <tbody>
                  @for (row of classReports()[foldIndex]; track $index; let i = $index) {
                    <tr><th scope="row">{{ result.classes[i] }}</th><td>{{ row.correct }}</td><td>{{ row.support }}</td>
                      <td>{{ row.precision | percent:'1.2-2' }}</td><td>{{ row.recall | percent:'1.2-2' }}</td>
                      <td>{{ row.f1 | percent:'1.2-2' }}</td></tr>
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
                      @for (count of row; track $index; let j = $index) {
                        <td [class.diagonal]="i === j" [class.confusion-error]="i !== j && count > 0">{{ count }}</td>
                      }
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
          <a [href]="manifestUrl" download>Download aggregate results (JSON)</a>
        </details>
      </section>
    } @else {
      <p role="status" class="notice">{{ status() }}</p>
    }
  `,
})
export class DynamicResearch {
  readonly experiment = input.required<DynamicExperimentId>();
  readonly report = input.required<DynamicExperiment | undefined>();
  readonly status = input.required<string>();
  readonly title = computed(() => DYNAMIC_EXPERIMENTS[this.experiment()]);
  readonly manifestUrl = RESEARCH_REPORT;
  readonly classReports = computed(() => this.report()?.evaluations.map(({ matrix }) =>
    matrix.map((row, i) => {
      const correct = row[i];
      const support = row.reduce((sum, count) => sum + count, 0);
      const predicted = matrix.reduce((sum, cells) => sum + cells[i], 0);
      return { correct, support, precision: predicted ? correct / predicted : 0,
        recall: support ? correct / support : 0, f1: support + predicted ? 2 * correct / (support + predicted) : 0 };
    })) ?? []);
}
