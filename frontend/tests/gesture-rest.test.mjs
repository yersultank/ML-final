import assert from 'node:assert/strict';
import { test } from 'node:test';
import { GestureRest } from '../src/gesture-rest.ts';

function run() {
  const segmenter = new GestureRest();
  let stamp = 0;
  const clips = [];
  const reviews = [];
  return {
    segmenter, clips, reviews,
    advance(count, leftY, rightY, step = 0.1) {
      for (let i = 0; i < count; i++) {
        stamp += step;
        const landmarks = Array(75).fill(null);
        landmarks[11] = [.44, .28, 0, 1];
        landmarks[12] = [.56, .28, 0, 1];
        if (leftY !== null) landmarks[15] = [.42, leftY, 0, 1];
        if (rightY !== null) landmarks[16] = [.58, rightY, 0, 1];
        const { clip, reviewOnly } = segmenter.update({ time_s: stamp, landmarks }, 640, 480);
        if (clip) { clips.push(clip); reviews.push(reviewOnly); }
      }
    },
  };
}

test('each complete gesture emits once and observed rest rearms the next gesture', () => {
  const demo = run();
  demo.advance(7, .8, .8);
  assert.equal(demo.segmenter.state, 'ready');
  for (let i = 0; i < 2; i++) {
    demo.advance(14, .8, .33);
    assert.equal(demo.segmenter.state, 'signing');
    assert.equal(demo.clips.length, i);
    demo.advance(11, .8, .8);
    assert.equal(demo.clips.length, i + 1);
    assert.equal(demo.clips[i].length, 14);
  }
});

test('a lost hand does not count as an intentional end', () => {
  const demo = run();
  demo.advance(7, .8, .8);
  demo.advance(10, .30, .30);
  demo.advance(10, .8, null);
  assert.equal(demo.clips.length, 0);
  demo.advance(6, .8, .8);
  assert.equal(demo.clips.length, 1);
});

test('a capture gap discards the open event and requires rest again', () => {
  const demo = run();
  demo.advance(7, .8, .8);
  demo.advance(10, .8, .3);
  demo.advance(1, .8, .8, 1.4);
  demo.advance(8, .8, .8);
  assert.equal(demo.clips.length, 0);
  assert.equal(demo.segmenter.state, 'ready');
});

test('a resting hand can start and finish below a shoulder-level crop', () => {
  const demo = run();
  demo.advance(8, null, null);
  assert.equal(demo.segmenter.state, 'ready');
  demo.advance(9, null, .34);
  demo.advance(2, null, .43);
  demo.advance(9, null, null);
  assert.equal(demo.clips.length, 1);
  assert.deepEqual(demo.reviews, [false]);
  assert.equal(demo.segmenter.state, 'ready');
});

test('an abrupt sustained hand loss can suggest a word but cannot auto-add it', () => {
  const demo = run();
  demo.advance(7, null, null);
  demo.advance(9, null, .3);
  demo.advance(14, null, null);
  assert.equal(demo.clips.length, 1);
  assert.deepEqual(demo.reviews, [true]);
});
