import { test } from "node:test";
import assert from "node:assert/strict";
import { BatchCoordinator, aggregate, decide } from "../static/batch.js";

const examples = [1,2,3].map(id => ({id: String(id), prompt: "invoice " + id, reference_answer: {amount: id}}));
const request = {model_ids: ["A","B"], usecase_id: "extract-json", dataset_id: "starter"};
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
  assert.equal(decide(tied,"latency",0,0).winners.length,2);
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
test("three examples execute sequentially with six planned invocations; failure continues", async () => {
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
  assert.equal(decide(batch, "cost").winners[0].model_id, "B");
  for (const child of batch.children) {
    child.run.evaluator_id = "judge-v1"; child.run.evaluator_version = "1";
    child.run.evaluations = [
      {invocation_id: child.run.invocations[0].id, scores: {faithfulness: 8, coverage: 8}},
      {invocation_id: child.run.invocations[1].id, scores: {faithfulness: 7, coverage: 7}},
    ];
  }
  assert.equal(decide(batch, "quality").winners[0].model_id, "A");
});
