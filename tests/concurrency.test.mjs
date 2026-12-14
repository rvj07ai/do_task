import { test } from "node:test";
import assert from "node:assert/strict";
import { BatchCoordinator } from "../static/batch.js";
import { concurrent, reviewConcurrency } from "../static/concurrency.js";

const examples = Array.from({length:10}, (_, i) => ({id:String(i), prompt:"test"}));
const request = {model_ids:["A","B"], usecase_id:"general"};
const tick = () => new Promise(resolve => setImmediate(resolve));
function harness() {
  const releases = new Map(), cancellations = [];
  let active = 0, peak = 0;
  const coordinator = new BatchCoordinator({
    stream: async (url, body, event) => {
      active++; peak = Math.max(peak, active);
      event("comparison.started", {run_id:body.example_id});
      await new Promise(resolve => releases.set(body.example_id, resolve));
      for (const model of body.model_ids)
        event("invocation.completed", {invocation_id:body.example_id + model});
      active--;
    },
    fetcher: async (url, options) => {
      const id = url.split("/")[3];
      if (options?.method === "POST") {
        cancellations.push(id);
        releases.get(id)?.();
        return {ok:true};
      }
      return {ok:true, json:async () => ({status:"completed", invocations:[
        {id:id+"A", model_id:"A", status:"completed"},
        {id:id+"B", model_id:"B", status:"completed"},
      ]})};
    },
  });
  return {coordinator, releases, cancellations, peak:() => peak};
}
test("five samples overlap; out-of-order completion preserves example association", async () => {
  const h = harness();
  const running = h.coordinator.start(examples, request);
  assert.equal(h.releases.size, 5);
  assert.equal(h.peak(), 5);
  h.releases.get("4")();
  await tick();
  assert.ok(h.releases.has("5"));
  for (let i = 0; i < 10; i++) {
    h.releases.get(String(i))?.();
    await tick();
  }
  const batch = await running;
  assert.equal(h.peak(), 5);
  assert.equal(batch.terminal, 20);
  assert.equal(batch.status, "completed");
  assert.deepEqual(batch.children.map(c => c.run_id), examples.map(e => e.id));
  for (const child of batch.children)
    assert.equal(child.run.invocations[0].id, child.example.id + "A");
});
test("cancel reaches every active run and leaves queued samples unstarted", async () => {
  const h = harness();
  const running = h.coordinator.start(examples, request);
  await h.coordinator.cancel();
  const batch = await running;
  assert.deepEqual(h.cancellations.sort(), ["0","1","2","3","4"]);
  assert.equal(h.releases.size, 5);
  assert.equal(batch.status, "cancelled");
  assert.ok(batch.children.slice(5).every(c => c.status === "cancelled"));
});
test("review workers stay bounded and stop scheduling after stop request", async () => {
  let active = 0, peak = 0, stopped = false;
  const release = [];
  const running = concurrent(examples, reviewConcurrency, async () => {
    active++; peak = Math.max(peak, active);
    await new Promise(resolve => release.push(resolve));
    active--;
  }, () => stopped);
  assert.equal(release.length, 5);
  stopped = true;
  release.forEach(resolve => resolve());
  await running;
  assert.equal(peak, 5);
  assert.equal(release.length, 5);
});
test("cancel before run IDs arrive still cancels every subsequently identified run", async () => {
  const callbacks = [], cancelled = [];
  let release;
  const gate = new Promise(resolve => { release = resolve; });
  const coordinator = new BatchCoordinator({
    stream: async (url, body, event) => {
      callbacks.push(() => event("comparison.started", {run_id:body.example_id}));
      await gate;
    },
    fetcher: async (url, options) => {
      if (options?.method === "POST") cancelled.push(url.split("/")[3]);
      return {ok:true, json:async () => ({status:"cancelled", invocations:[]})};
    },
  });
  const running = coordinator.start(examples, request);
  await coordinator.cancel();
  callbacks.forEach(callback => callback());
  release();
  const batch = await running;
  assert.deepEqual([...new Set(cancelled)].sort(), ["0","1","2","3","4"]);
  assert.equal(callbacks.length, 5);
  assert.equal(batch.status, "cancelled");
});
test("transport uncertainty cancels peers and never schedules the remaining queue", async () => {
  const h = harness();
  const normal = h.coordinator.fetcher;
  h.coordinator.fetcher = async (url, options) =>
    url === "/api/runs/0" && !options ? {ok:false} : normal(url, options);
  const running = h.coordinator.start(examples, request);
  h.releases.get("0")();
  const batch = await running;
  assert.equal(batch.status, "cancelled");
  assert.equal(h.releases.size, 5);
  assert.ok(batch.children[0].error);
  assert.ok(batch.children.slice(5).every(c => c.status === "cancelled"));
});
