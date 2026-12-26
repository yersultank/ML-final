import { Component, input, OnDestroy, signal } from '@angular/core';

@Component({
  selector: 'app-listen',
  template: `
    <button type="button" class="listen-button" [disabled]="!available" (click)="speak()"
      [attr.aria-label]="'Listen to ' + text()" [attr.title]="available ? null : 'Speech is unavailable in this browser'">
      Listen
    </button>
    @if (failed()) { <small role="status">Speech could not play on this device.</small> }
  `,
})
export class ListenButton implements OnDestroy {
  readonly text = input.required<string>();
  readonly letter = input(false);
  readonly available = 'speechSynthesis' in window && 'SpeechSynthesisUtterance' in window;
  readonly failed = signal(false);
  private speaking?: SpeechSynthesisUtterance;

  speak() {
    if (!this.available) return;
    window.speechSynthesis.cancel();
    this.failed.set(false);
    const utterance = new SpeechSynthesisUtterance(this.letter() ? `Letter ${this.text()}` : this.text());
    utterance.lang = 'en-US';
    this.speaking = utterance;
    utterance.onend = () => { if (this.speaking === utterance) this.speaking = undefined; };
    utterance.onerror = event => {
      if (event.error !== 'canceled' && event.error !== 'interrupted') this.failed.set(true);
      if (this.speaking === utterance) this.speaking = undefined;
    };
    window.speechSynthesis.speak(utterance);
  }

  ngOnDestroy() {
    if (this.speaking) window.speechSynthesis.cancel();
  }
}
