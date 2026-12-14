// Runs production browser aggregation/ranking on backend-generated evidence.
import { aggregate, decide } from "../static/batch.js";
let input = "";
for await (const chunk of process.stdin) input += chunk;
const { batch } = JSON.parse(input);
const rows = aggregate(batch);
const decisions = Object.fromEntries(["quality", "cost", "latency"].map(objective => {
  const result = decide(batch, objective);
  return [objective, { ...result, winners: result.winners.map(row => row.model_id) }];
}));
process.stdout.write(JSON.stringify({ rows, decisions }));
