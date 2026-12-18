# harness2-ts

**Label-free recursive agent harnessing for TypeScript agents**, inspired by Google Research's [Harness² (`google-research/harness2`)](https://github.com/google-research/harness2).

`harness2-ts` improves an agent's runtime harness — instructions, guardrails, tool guidance, skills, and memory — without hand-labeled training data. Each optimization loop runs a **Propose → Probe → Compose → Reflect** cycle: candidate harness patches are proposed, executed against real tasks in isolation, compared behaviorally to a reference run, composed only when they earn adoption, and reflected into evidence-gated lessons that persist for future runs.

> **What `harness2-ts` is (and isn't)**
> - **Is:** An offline/CI harness optimizer that wraps your existing Vercel AI SDK, Mastra, or custom agent and outputs a static, Git-diffable `harness.json`.
> - **Isn't:** A new agent runtime, a model fine-tuning/RL framework, or a labeled benchmark suite—model weights stay frozen and no ground-truth grader is required.

## How it works

```mermaid
flowchart LR
  A["1. Reference Run<br/>(Baseline Harness)"] --> B["2. Propose<br/>(Invariant + Domain Patches)"]
  B --> C["3. Probe (Isolated)<br/>(ToolReplay / Workspace)"]
  C --> D["4. Compose<br/>(Behavioral Contrasts)"]
  D -->|Adopt| E["5. Reflect<br/>(Evidence-Gated Lessons)"]
  D -->|Keep Baseline| F["No Change"]
  E --> G[("ImprovementStore<br/>(.harness-store/)")]
  G -.->|Retrieved Lessons| B
```

1. **Reference** — Run the task with the baseline `HarnessSurface` and record observable behavior.
2. **Propose** — Generate scoped `invariant` and `domain` `HarnessPatch` candidates, incorporating prior lessons. Each patch must state an explicit behavioral hypothesis.
3. **Probe** — Apply each patch and run the task with probe isolation. `ToolReplayIsolation` records real tool calls during the reference run and replays read-only responses during probes while dry-running mutating tools, so candidate evaluation is side-effect safe and fast. `WorkspaceIsolation` is also available for filesystem-mutating tasks.
4. **Compose** — Compare reference and probe trajectories as `BehavioralContrast`s. Adopt a composed harness only when a candidate beats the reference; otherwise keep the baseline.
5. **Reflect** — Extract durable lessons only from adopted, contrast-backed evidence. Lessons missing `evidence.taskId` or `evidence.contrastSummary` are dropped by the evidence gate and by `FsImprovementStore`.

Anyone can run the full loop credential-free with the deterministic executor, proposer, composer, and reflector — or wire in a real model with the Vercel AI SDK adapter.

## Architecture & packages

| Package | Description |
| --- | --- |
| [`@harness2-ts/core`](packages/core) | Core schemas, patch application and `diffHarness`, `ProposeProbeComposeEngine`, `ToolReplayIsolation` / `WorkspaceIsolation`, and credential-free deterministic meta-roles and demo. |
| [`@harness2-ts/adapter-ai-sdk`](packages/adapter-ai-sdk) | Vercel AI SDK integration: `createAiSdkExecutor`, harness instruction compilation, tool guidance augmentation, and structured-output `createAiSdkMetaRoles`. |
| [`@harness2-ts/adapter-mastra`](packages/adapter-mastra) | Mastra adapter with a minimal structural dependency footprint. |
| [`@harness2-ts/store-fs`](packages/store-fs) | Filesystem-backed `FsImprovementStore` persisting lessons (`lessons.jsonl`) and adopted harnesses (`harnesses.jsonl`, `latest-harness.json`) per domain, plus `loadHarnessFile` / `saveHarnessFile` helpers for standalone `harness.json` files. |
| [`@harness2-ts/cli`](packages/cli) | `harness2-ts` command-line tool with `demo` and `inspect <storeDir> [domain]` commands. |
| [`examples/incident-triage`](examples/incident-triage) | End-to-end reference example: 5 synthetic incident fixtures, 4 real read-only fixture tools, deterministic demo mode, and optional live model mode. |

## Quickstart

Requires Node.js 20+ and pnpm.

```bash
pnpm install
pnpm test
pnpm demo

# Run the incident-triage reference example (deterministic demo mode without API keys)
pnpm --filter incident-triage run optimize
# or force demo mode explicitly
pnpm --filter incident-triage run optimize -- --demo
```

Sample diff produced by `pnpm demo` (zero API keys required):

```diff
--- harness 1.0.0
+++ harness 1.0.2
~ version: 1.0.0 -> 1.0.2
~ instructions
- You are a helpful assistant.
+ You are a careful support specialist. Follow this task closely: Handle a refund request for an order marked as delivered. Verify important refund details before acting.
~ guardrails
+ Verify refund details before taking any irreversible action.
+ Confirm refund facts with the user or evidence before proceeding.
+ toolGuidance.lookup_refund: Use lookup_refund to verify refund information for support tasks.
```

The incident-triage example writes its store to `examples/incident-triage/.harness-store/` (gitignored). You can inspect it with the CLI after building:

```bash
pnpm --filter @harness2-ts/cli build
node packages/cli/dist/cli.js --help
node packages/cli/dist/cli.js demo
node packages/cli/dist/cli.js inspect examples/incident-triage/.harness-store incident-triage
```

### Live mode for incident-triage

`pnpm --filter incident-triage run optimize` automatically switches to live mode when `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` is set and the matching provider package is installed. Without a key (or with `--demo`) it runs the deterministic demo. To enable live mode:

```bash
pnpm --filter incident-triage add @ai-sdk/openai      # or @ai-sdk/anthropic
OPENAI_API_KEY=... pnpm --filter incident-triage run optimize
# Optional: override the model id
INCIDENT_TRIAGE_MODEL=gpt-4o-mini OPENAI_API_KEY=... pnpm --filter incident-triage run optimize
```

Useful example flags: `--store <dir>`, `--incident inc-001` (repeatable or comma-separated), `--help`.

## Offline workflow with `harness.json`

Optimization is designed to run outside the request path, with human review before adoption:

1. **Externalize the harness** — Put the agent's instructions, guardrails, and tool guidance in a static `harness.json` file and load it with `loadHarnessFile('harness.json')`. The file is validated against `HarnessSurfaceSchema`.
2. **Optimize offline or in CI** — Run `ProposeProbeComposeEngine.optimizeTask` with hard spend caps via `budget: { maxTokens, maxCostUsd, costPer1kInputTokens, costPer1kOutputTokens }`. The default `adoptionMode: 'propose'` returns a proposed harness, `contrasts`, and `lessons` without mutating any store. If a cap is reached, the engine stops launching further probes/iterations, emits `budget_exceeded`, and returns the best result so far with `budgetExceeded: true` and accurate `budgetUsage`.
3. **Review, then commit explicitly** — Inspect `diffHarness(result.baselineHarness, result.finalHarness)` and `result.contrasts`. If you approve the proposal, call `await result.commit()` to persist to an `ImprovementStore`, or `await saveHarnessFile('harness.json', result.finalHarness)` to write the reviewed static file. Pass `adoptionMode: 'auto'` only when you want the engine to persist automatically during the run.
4. **Serve the static harness in production** — Load the reviewed `harness.json` at startup with `loadHarnessFile` and reuse the in-memory `HarnessSurface`. Optimization never runs in the production request path, so runtime overhead is zero extra latency.

```ts
import {
  ProposeProbeComposeEngine,
  createDeterministicComposer,
  createDeterministicProposer,
  createDeterministicReflector,
  createDeterministicExecutor,
  diffHarness,
} from '@harness2-ts/core';
import {
  FsImprovementStore,
  loadHarnessFile,
  saveHarnessFile,
} from '@harness2-ts/store-fs';

const baseHarness = await loadHarnessFile('harness.json');
const engine = new ProposeProbeComposeEngine({
  executor: createDeterministicExecutor(),
  proposer: createDeterministicProposer(),
  composer: createDeterministicComposer(),
  reflector: createDeterministicReflector(),
});

// Default adoptionMode is 'propose': nothing is persisted during optimization.
const result = await engine.optimizeTask(task, baseHarness, {
  mode: 'sequential',
  k: 2,
  budget: {
    maxTokens: 20_000,
    maxCostUsd: 0.25,
    costPer1kInputTokens: 0.005,
    costPer1kOutputTokens: 0.015,
  },
});

console.log(result.budgetExceeded, result.budgetUsage);
console.log(diffHarness(result.baselineHarness, result.finalHarness));
console.log(result.contrasts);

// Persist only after review, either into a store or back to harness.json.
if (result.adopted) {
  const store = new FsImprovementStore('./.harness-store');
  const { harnessSaved, lessonsSaved } = await result.commit();
  await saveHarnessFile('harness.json', result.finalHarness);
}
```

## Minimal TypeScript example

```ts
import { tool } from 'ai';
import { openai } from '@ai-sdk/openai';
import { z } from 'zod';
import {
  ProposeProbeComposeEngine,
  ToolReplayIsolation,
  type HarnessSurface,
  type TaskInput,
} from '@harness2-ts/core';
import {
  createAiSdkExecutor,
  createAiSdkMetaRoles,
} from '@harness2-ts/adapter-ai-sdk';
import { FsImprovementStore } from '@harness2-ts/store-fs';

const task: TaskInput = {
  id: 'refund-001',
  domain: 'support',
  prompt: 'Handle a refund request for an order marked as delivered.',
};

const baseHarness: HarnessSurface = {
  version: '1.0.0',
  instructions: 'You are a helpful assistant.',
  guardrails: [],
  toolGuidance: {},
  skills: [],
  memory: [],
};

const tools = {
  lookupOrder: tool({
    description: 'Look up an order status by id.',
    inputSchema: z.object({ orderId: z.string() }),
    execute: async ({ orderId }) => ({ orderId, status: 'delivered' }),
  }),
};

const model = openai('gpt-4o-mini');
const metaRoles = createAiSdkMetaRoles({ model });
const store = new FsImprovementStore('./.harness-store');

// Read-only reference results are recorded and replayed across probes;
// mutating tools are dry-run during probes.
const isolation = new ToolReplayIsolation({
  readOnlyTools: ['lookupOrder'],
});

const engine = new ProposeProbeComposeEngine({
  executor: createAiSdkExecutor({
    model,
    tools,
    maxSteps: 8,
    isolation,
  }),
  proposer: metaRoles.proposer,
  composer: metaRoles.composer,
  reflector: metaRoles.reflector,
  isolation,
  store,
});

const result = await engine.optimizeTask(task, baseHarness, {
  mode: 'sequential',
  k: 1,
  concurrency: 2,
  isolation,
  store,
  // Default adoptionMode is 'propose'; pass 'auto' to persist during the run.
  adoptionMode: 'propose',
  budget: { maxTokens: 20_000, maxCostUsd: 0.25 },
});

console.log(result.decision, result.finalHarness.version, result.budgetExceeded);
// After reviewing diffHarness(result.baselineHarness, result.finalHarness):
await result.commit();
```

For a credential-free version of the same loop, swap the model-backed pieces for `createDeterministicExecutor()`, `createDeterministicProposer()`, `createDeterministicComposer()`, and `createDeterministicReflector()` from `@harness2-ts/core`, as demonstrated by `pnpm demo` and `examples/incident-triage`.

## Development

```bash
pnpm install       # install workspace dependencies
pnpm test          # run all package and example tests
pnpm typecheck     # typecheck all workspace packages
pnpm build         # build all publishable packages
pnpm demo          # credential-free deterministic demo trace
```
