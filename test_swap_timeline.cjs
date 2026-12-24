"use strict";

const { test } = require("node:test");
const assert = require("node:assert/strict");
const timeline = require("./docs/assets/swap-timeline.js");

// Independent discrete clock: consume one unit of A or load work per tick.
// At a boundary resolve A, then install eligible weights, then admit B.
function replay(oldLeft, prefetchLeft, loadLeft, delay, hot) {
  const arrival = prefetchLeft + delay;
  let start, end, finish, admit, last;
  let version = 7;
  const deadline = oldLeft + prefetchLeft + loadLeft + delay;
  for (let t = 0; t <= deadline; t++) {
    if (!oldLeft && finish === undefined) {
      finish = t;
      last = version;
    }
    if (!prefetchLeft && start === undefined && (hot || !oldLeft)) start = t;
    if (start !== undefined && !loadLeft && end === undefined) {
      end = t;
      version = 8;
    }
    if (t >= arrival && version === 8 && admit === undefined) admit = t;
    if (finish !== undefined && admit !== undefined) {
      return {start, end, finish, admit, wait: admit - arrival,
              oldVersions: [7, last], newVersions: [8, 8]};
    }
    if (prefetchLeft) prefetchLeft--;
    if (start !== undefined && loadLeft) loadLeft--;
    else if (oldLeft) oldLeft--;
  }
  throw new Error("clock failed to settle");
}

test("default example distinguishes A completion and B admission", () => {
  const {drain, swap, saved, penalty, arrival} = timeline(12, 4, 3, 1);
  assert.equal(arrival, 5);
  assert.deepEqual([drain.finish, drain.admit, drain.wait], [12, 15, 10]);
  assert.deepEqual([swap.finish, swap.admit, swap.wait], [15, 7, 2]);
  assert.deepEqual([saved, penalty], [8, 3]);
});

test("ties, late arrivals and zero-cost loads", () => {
  for (const r of [3, 4]) {
    const {drain, swap} = timeline(r, 4, 3, 0);
    assert.deepEqual(drain, swap);
  }
  assert.equal(timeline(12, 4, 3, 9).saved, 2);
  assert.equal(timeline(12, 4, 3, 11).saved, 0);
  assert.equal(timeline(12, 0, 0, 0).saved, 12);
  assert.deepEqual(timeline(12, 0, 0, 0).swap.oldVersions, [7, 8]);
});

test("all 132600 slider settings agree with an independent clock", () => {
  let cases = 0;
  for (let r = 1; r <= 24; r++)
    for (let p = 0; p <= 16; p++)
      for (let l = 0; l <= 12; l++)
        for (let d = 0; d <= 24; d++) {
          const result = timeline(r, p, l, d);
          assert.deepEqual(result.drain, replay(r, p, l, d, false));
          assert.deepEqual(result.swap, replay(r, p, l, d, true));
          assert.equal(result.arrival, p + d);
          assert.equal(result.penalty, r > p ? l : 0);
          assert.equal(result.saved, Math.max(0, r - p - Math.max(0, d - l)));
          cases++;
        }
  assert.equal(cases, 132600);
});

test("invalid work, time and overflow are rejected", () => {
  for (const bad of [NaN, Infinity, -1, 1.5, "3", Number.MAX_SAFE_INTEGER]) {
    assert.throws(() => timeline(1, 2, bad, 0), RangeError);
  }
  assert.throws(() => timeline(0, 2, 3, 1), RangeError);
});
