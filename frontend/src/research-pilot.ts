import { PercentPipe } from '@angular/common';
import { Component, computed, input } from '@angular/core';
import type { Pilot, Task } from './research-data';

const FEATURE_NAMES: Record<string, string> = {
  static_wrist_xy_42_v1: '42 · XY',
  static_wrist_xyz_63_v1: '63 · XYZ',
  v2_body_xy_98_v1: '98 per frame · XY',
  v2_body_mask_196: '196 per frame · XY and masks',
};

@Component({
  selector: 'app-research-pilot',
  imports: [PercentPipe],
  template: `
    <h3>Feature and augmentation pilot</h3>
    @if (pilot(); as report) {
      <p>{{ task() === 'static'
        ? 'The pilot reconstructed the image split using the baseline seed and split rule. Signer IDs were unavailable.'
        : 'The pilot reused the archived single-signer clip split.' }}
        Augmentation added one synthetic copy per training sample. Validation and test samples stayed original.</p>
      <p>The validation-selected {{ report.selected.model }} ({{ featureNames[report.selected.schema] }},
        {{ report.selected.copies ? 'one augmented copy' : 'no augmentation' }}) got
        <strong>{{ report.selected.correct }} / {{ report.sizes.test }}</strong> correct on the historical holdout.
        Accuracy {{ report.selected.accuracy | percent:'1.2-2' }} · Macro F1 {{ report.selected.f1_macro | percent:'1.2-2' }}.</p>
      <details>
        <summary>Validation results for all {{ report.rows.length }} configurations</summary>
        <div class="research-table-scroll" tabindex="0" role="region" aria-label="Feature and augmentation validation">
          <table>
            <thead><tr><th scope="col">Model</th><th scope="col">Features</th><th scope="col">Augmented copies</th>
              <th scope="col">Accuracy</th><th scope="col">Macro F1</th></tr></thead>
            <tbody>
              @for (row of ranking(); track row.model + row.schema + row.copies) {
                <tr><th scope="row">{{ row.model }}</th><td>{{ featureNames[row.schema] }}</td>
                  <td>{{ row.copies }}</td><td>{{ row.accuracy | percent:'1.2-2' }}</td><td>{{ row.f1_macro | percent:'1.2-2' }}</td></tr>
              }
            </tbody>
          </table>
        </div>
        <ul class="provenance">@for (path of report.sources; track path) { <li><code>{{ path }}</code></li> }</ul>
      </details>
    } @else {
      <p role="status">{{ status() }}</p>
    }
  `,
})
export class ResearchPilot {
  readonly pilot = input.required<Pilot | undefined>();
  readonly task = input.required<Task>();
  readonly status = input.required<string>();
  readonly featureNames = FEATURE_NAMES;
  readonly ranking = computed(() => [...(this.pilot()?.rows ?? [])].sort((a, b) => b.f1_macro - a.f1_macro));
}
