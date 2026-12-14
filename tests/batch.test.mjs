import { test } from "node:test";
import assert from "node:assert/strict";
import { BatchCoordinator, aggregate, decide } from "../static/batch.js";

const examples = [1,2,3].map(id => ({id: String(id), prompt: "invoice " + id, reference_answer: {amount: id}}));
const request = {model_ids: ["A","B"], usecase_id: "extract-json", dataset_id: "starter"};
test("all 1,024 two-model response patterns use the true five-sample intersection", () => {
  for (let maskA = 0; maskA < 32; maskA++) {
    for (let maskB = 0; maskB < 32; maskB++) {
      const children = Array.from({length: 5}, (_, index) => ({
        example: {id: String(index)}, run: {
          evaluator_id: "judge-v1", evaluator_version: "1",
          invocations: ["A","B"].map((model, m) => ({
            id: model + index, model_id: model,
            status: ((m ? maskB : maskA) & (1 << index)) ? "completed" : "failed",
            total_ms: m ? 200 : 100, cost_usd: m ? .01 : .02,
          })),
          evaluations: ["A","B"].map(model => ({
            invocation_id: model + index, scores: {quality: model === "A" ? 9 : 8},
          })),
        },
      }));
      const batch = {usecase_id:"general", model_ids:["A","B"],
        status:"partial", criteria:["quality"], children};
      const expected = [0,1,2,3,4].filter(i =>
        (maskA & (1 << i)) && (maskB & (1 << i))).length;
      const rows = aggregate(batch);
      assert.equal(rows[0].common_quality, expected, maskA + "/" + maskB);
      assert.equal(rows[1].common_quality, expected);
      assert.deepEqual(decide(batch, "quality").winners.map(row => row.model_id),
        expected >= 4 ? ["A"] : []);
      assert.deepEqual(decide(batch, "cost").winners.map(row => row.model_id),
        expected >= 4 ? ["B"] : []);
    }
  }
});
test("paired failures preserve comparison at 80 percent and abstain below it", () => {
  const batch = fixture();
  batch.children = Array.from({length: 10}, () => structuredClone(batch.children[1]));
  batch.children[0].run.invocations[1].status = "failed";
  let rows = aggregate(batch);
  assert.equal(rows[0].common_quality, 9);
  assert.equal(rows[1].schema_percent, 90);
  assert.equal(decide(batch, "cost").winners[0].model_id, "B");
  batch.children[1].run.invocations[1].status = "failed";
  assert.equal(aggregate(batch)[0].common_quality, 8);
  batch.children[2].run.invocations[1].status = "failed";
  assert.equal(decide(batch, "quality").winners.length, 0);
});

test("judge gap uses identical shared samples and total paired costs", () => {
  const batch = fixture();
  batch.usecase_id = "general";
  batch.criteria = ["quality"];
  batch.children = Array.from({length: 5}, () => structuredClone(batch.children[1]));
  for (const [index, child] of batch.children.entries()) {
    child.run.evaluator_id = "judge-v1";
    child.run.evaluator_version = "1";
    child.run.invocations[0].id = "A" + index;
    child.run.invocations[1].id = "B" + index;
    child.run.evaluations = [
      {invocation_id:"A" + index, scores:{quality:8}},
      {invocation_id:"B" + index, scores:{quality:9}},
    ];
  }
  batch.children[0].run.evaluations[0].scores.quality = 1;
  batch.children[0].run.evaluations[1] = {invocation_id:"B0", error:"Judge unavailable"};
  const rows = aggregate(batch);
  assert.equal(rows[0].comparable_advisory_mean, 8);
  assert.equal(rows[0].common_quality, 4);
  assert.equal(rows[1].comparable_cost, .05);
  assert.equal(decide(batch,"quality").winners[0].model_id,"B");
});
function fixture() {
  return { ...request, status: "completed", children: examples.map((example, index) => ({
    example, status: "completed", run: {
      invocations: request.model_ids.map(id => ({id, model_id: id, status: "completed", cost_usd: id === "A" ? .03 : .01, total_ms: 100, ttft_ms: 20})),
      evaluations: request.model_ids.map(id => ({invocation_id:id, scores: {json_parse:1, schema_valid: id === "B" && index === 0 ? 0 : 1, reference_fields_correct:1}})),
    },
  })) };
}
test("schema constraints precede cost, changes recompute without inference", () => {
  const batch = fixture();
  assert.equal(decide(batch,"cost").winners[0].model_id,"A");
  assert.equal(decide(batch,"cost",60,90).winners[0].model_id,"B");
  assert.equal(aggregate(batch)[1].schema,2);
});
test("unknown cost and quality exclude, cancellation prevents ranking, ties stay ties", () => {
  const batch = fixture();
  batch.children[0].run.invocations[0].cost_usd = null;
  assert.equal(decide(batch,"cost").winners.length,0);
  batch.children[0].run.evaluations = [];
  assert.equal(decide(batch,"quality",0,0).winners.length,0);
  const tied = fixture();
  assert.equal(decide(tied,"latency",0,0).winners[0].model_id,"B");
  tied.status = "cancelled";
  assert.equal(decide(tied,"cost",0,0).winners.length,0);
});
test("invalid JSON contributes unmatched expected fields; cancelled remains unknown", () => {
  const batch = fixture();
  batch.children[0].run.evaluations[0] = {invocation_id:"A", error:"Invalid JSON", scores:{}};
  let row = aggregate(batch)[0];
  assert.equal(row.matched,2); assert.equal(row.expected,3); assert.equal(row.evaluated,3);
  batch.children[0].run.invocations[0].status = "cancelled";
  row = aggregate(batch)[0];
  assert.equal(row.reference_coverage,2); assert.equal(row.cancelled,1);
});
test("three immediate streams preserve six planned invocations; partial failure continues", async () => {
  let calls = 0, inflight = 0;
  const coordinator = new BatchCoordinator({
    stream: async (url, body, event) => {
      assert.equal(inflight++,0); calls++;
      assert.equal(body.example_id, String(calls));
      event("comparison.started",{run_id:String(calls)});
      for (const id of body.model_ids) event("invocation.completed",{invocation_id:id});
      inflight--;
    },
    fetcher: async () => ({ok:true,json:async () => ({status:"partial",invocations:[{model_id:"A",status:"completed"},{model_id:"B",status:"failed"}]})}),
  });
  const batch = await coordinator.start(examples,request);
  assert.equal(calls,3); assert.equal(batch.planned,6); assert.equal(batch.terminal,6);
  assert.equal(batch.status,"partial");
});
test("cancel before started event cancels active child and stops scheduling", async () => {
  let calls = 0, cancelled = 0;
  const coordinator = new BatchCoordinator({
    stream: async (url, body, event) => {
      calls++; await coordinator.cancel();
      event("comparison.started",{run_id:"r"});
      event("invocation.failed",{invocation_id:"A"});
    },
    fetcher: async (url, opts) => {
      if (opts?.method === "POST") cancelled++;
      return {ok:true,json:async () => ({status:"cancelled",invocations:[]})};
    },
  });
  const batch = await coordinator.start(examples,request);
  assert.equal(calls,1); assert.equal(cancelled,1); assert.equal(batch.status,"cancelled");
});
test("caps reject without inference", async () => {
  const coordinator = new BatchCoordinator({stream: async () => assert.fail("must not run")});
  await assert.rejects(coordinator.start([...examples,...examples],request));
  await assert.rejects(coordinator.start(examples,{model_ids:["A"]}));
});

test("non-JSON batches require advisory evidence only for quality decisions", () => {
  const batch = {
    status: "completed", usecase_id: "summarise", criteria: ["faithfulness", "coverage"],
    model_ids: ["A", "B"], children: [1, 2, 3].map((id) => ({
      example: {id: String(id), reference_answer: "reference"}, status: "completed", run: {
        invocations: [
          {id: "a" + id, model_id: "A", status: "completed", cost_usd: .03, total_ms: 100},
          {id: "b" + id, model_id: "B", status: "completed", cost_usd: .01, total_ms: 150},
        ], evaluations: [],
      },
    })),
  };
  assert.equal(decide(batch, "quality").winners.length, 0);
  assert.equal(decide(batch, "cost").winners.length, 0);
  for (const child of batch.children) {
    child.run.evaluator_id = "judge-v1"; child.run.evaluator_version = "1";
    child.run.evaluations = [
      {invocation_id: child.run.invocations[0].id, scores: {faithfulness: 8, coverage: 8}},
      {invocation_id: child.run.invocations[1].id, scores: {faithfulness: 7, coverage: 7}},
    ];
  }
  const rows = aggregate(batch);
  assert.equal(rows[0].criterion_means.faithfulness, 8);
  assert.equal(rows[1].criterion_means.coverage, 7);
  assert.equal(rows[0].comparable_advisory_mean, 8);
  assert.equal(decide(batch, "quality").winners[0].model_id, "A");
});
