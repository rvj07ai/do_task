// Fixed-size worker pool: cancellation prevents new work, active tasks settle.
export async function concurrent(items, limit, work, stopped = () => false) {
  let next = 0;
  await Promise.all(Array.from({length: Math.min(limit, items.length)}, async () => {
    while (!stopped() && next < items.length) {
      const index = next++;
      await work(items[index], index);
    }
  }));
}
export const sampleConcurrency = 5;
export const reviewConcurrency = 5;
