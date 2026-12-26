import { Component } from '@angular/core';
import { RouterLink } from '@angular/router';

@Component({
  imports: [RouterLink],
  template: `
    <section class="hero">
      <div class="frame">
        <p class="eyebrow">American Sign Language · Machine learning research</p>
        <h1>Making space<br>for sign.</h1>
        <p class="intro">SignBridge AI brings ASL practice and sign recognition research into one browser-based demonstration.</p>
        <div class="actions">
          <a class="button primary" routerLink="/academy">Start learning</a>
          <a class="button" routerLink="/translator">Try the translator</a>
        </div>
      </div>
    </section>
    <section class="frame section split">
      <p class="eyebrow">Social impact</p>
      <div><h2>More ways to practice ASL</h2>
      <p>Learners need clear references and opportunities to repeat signs. Academy pairs examples with guided and self-directed webcam practice.</p></div>
    </section>
    <section class="surface">
      <div class="frame section two-col">
        <div><h2>Translator</h2><p>Record an isolated ASL sign and review the model’s suggestion before adding it to your transcript.</p><a routerLink="/translator">Open translator →</a></div>
        <div><h2>Academy</h2><p>Study letters, words and phrases with reference media and optional camera checks.</p><a routerLink="/academy">Explore Academy →</a></div>
      </div>
    </section>
    <section class="frame section split">
      <p class="eyebrow">Research</p>
      <div><h2>How the models were evaluated</h2><p>Review the saved image and clip experiments, their test splits, and the limits of each baseline.</p><a routerLink="/research">View model performance →</a></div>
    </section>
    <section class="surface">
      <div class="frame section split">
        <p class="eyebrow">About the project</p>
        <div><h2>Making ASL practice easier to start</h2><p>SignBridge is a free university demo built around self-paced practice, editable recognition and transparent research.</p><a routerLink="/about">Explore the project →</a></div>
      </div>
    </section>
  `,
})
export class Home {}

@Component({
  imports: [RouterLink],
  template: `
    <header class="surface">
      <div class="frame page">
        <p class="eyebrow">University machine learning project</p>
        <h1>About SignBridge AI</h1>
        <p class="intro">SignBridge AI is a free browser demo for practicing American Sign Language (ASL)
          and studying how machine learning recognizes individual signs.</p>
        <p>We built it around a practical goal. A learner with a webcam can watch an example,
          try the sign, and see what the model recognized. Researchers can inspect the data behind those results.</p>
      </div>
    </header>

    <section class="frame section split about-section" aria-labelledby="about-access">
      <h2 id="about-access">Why access to sign languages matters</h2>
      <div>
        <p>Sign languages are natural languages with their own grammar and histories. They are part of the
          cultural and linguistic identities of Deaf communities around the world. ASL is one of those languages.
          <a href="https://www.un.org/observances/sign-languages-day">United Nations · International Day of Sign Languages</a></p>
        <p>Access to sign languages makes it easier to learn, participate in public life, and communicate with
          family and friends. For someone beginning ASL, having examples they can replay at home can make
          regular practice easier to fit into their day.</p>
        <p>Technology for sign languages benefits from Deaf leadership in setting goals, designing tools,
          and evaluating them with the people who will use them.
          <a href="https://wfdeaf.org/resources/sign-language-rights/">World Federation of the Deaf · Sign Language Rights</a></p>
      </div>
    </section>

    <section class="surface" aria-labelledby="about-demo">
      <div class="frame section">
        <h2 id="about-demo">What you can do in the demo</h2>
        <div class="two-col about-demo">
          <section>
            <h3>Practice in Academy</h3>
            <p>Explore letters, words, and short phrases at your own pace. Use the reference media to
              study a sign, then try a quiz or an optional camera check. Learners can repeat an exercise
              as often as they need.</p>
            <a routerLink="/academy">Open Academy →</a>
          </section>
          <section>
            <h3>Build a transcript in Translator</h3>
            <p>Show one supported sign at a time. Review suggestions and edit the transcript directly.
              When the model is uncertain, it can suggest alternatives or ask you to retry.</p>
            <a routerLink="/translator">Open Translator →</a>
          </section>
        </div>
      </div>
    </section>

    <section class="frame section split about-section" aria-labelledby="about-research">
      <h2 id="about-research">How we research recognition</h2>
      <div>
        <p>The browser extracts landmark coordinates from the webcam feed. The local recognition service
          receives those coordinates. This lets us study hand shape for static letters and movement across
          frames for words, phrases, and motion letters.</p>
        <p>Images, recorded clips, and timed webcam prompts answer different questions about performance.
          For example, the timed pilot with one signer outside training covered eight words. The Research
          page shows the sample sizes, rejection outcomes, and how the recordings were split.</p>
        <a routerLink="/research">Explore the research results →</a>
      </div>
    </section>

    <section class="frame section split about-section about-scope" aria-labelledby="about-scope">
      <h2 id="about-scope">Where it fits</h2>
      <div>
        <p>Use SignBridge for practice and experimentation with a limited ASL vocabulary. A model match
          tells you what the system recognized. A Deaf educator can give feedback on signing in context,
          and a qualified interpreter is appropriate for situations that require interpretation.</p>
        <p>Camera use is optional. Live video stays in the browser, and Academy practice progress is
          kept in that browser.</p>
      </div>
    </section>
  `,
})
export class About {}

@Component({
  imports: [RouterLink],
  template: `<div class="frame page"><h1>Page unavailable</h1><a routerLink="/">Return home</a></div>`,
})
export class MissingPage {}
