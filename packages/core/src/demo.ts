import { runDeterministicDemo } from './deterministic';

runDeterministicDemo().catch((error: unknown) => {
  console.error(error);
  process.exitCode = 1;
});
