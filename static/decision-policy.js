export const policy = { coverage: 0.8, advisory: 7, schema: 80, fields: 80 };
export const tieOrder = {
  quality: ["cost", "latency"],
  cost: ["quality", "latency"],
  latency: ["quality", "cost"],
};
