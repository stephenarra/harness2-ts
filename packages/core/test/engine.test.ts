import { describe, expect, it, vi } from 'vitest';
import {
  createDeterministicComposer,
  diffHarness,
  ProposeProbeComposeEngine,
  type AgentExecutor,
  type EngineEvent,
  type ExecutionContext,
  type HarnessPatch,
  type HarnessSurface,
  type ImprovementStore,
  type Lesson,
  type ProbeIsolation,
  type ProbeIsolationMeta,
  type Proposer,
  type ProposeInput,
  type ReflectInput,
  type Reflector,
  type TaskInput,
  type Trajectory,
} from '../src/index';

const task: TaskInput = {
  id: 'task-1',
  domain: 'support',
  prompt: 'Help the customer with a refund.',
};

function makeHarness(version = '1.0.0'): HarnessSurface {
  return {
    version,
    instructions: 'Base instructions.',
    guardrails: [],
    toolGuidance: {},
    skills: [],
    memory: [],
  };
}

type TokenUsage = { inputTokens: number; outputTokens: number; totalTokens?: number };

function makeTrajectory(taskId: string, score: number, usage?: TokenUsage): Trajectory {
  const trajectory: Trajectory = {
    taskId,
    steps: [{ index: 0, role: 'assistant', content: 'done' }],
    output: 'done',
    success: score >= 0.5,
    score,
  };
  if (usage) {
    trajectory.metadata = {
      usage: {
        inputTokens: usage.inputTokens,
        outputTokens: usage.outputTokens,
        totalTokens: usage.totalTokens ?? usage.inputTokens + usage.outputTokens,
      },
    };
  }
  return trajectory;
}

function makePatch(id: string, scope: 'invariant' | 'domain'): HarnessPatch {
  return {
    id,
    scope,
    hypothesis: `Hypothesis for ${id}`,
    ops: [{ op: 'add_guardrail', guardrail: `Guardrail for ${id}` }],
  };
}

function makeProposer(): { proposer: Proposer; calls: ProposeInput[] } {
  const calls: ProposeInput[] = [];
  const proposer: Proposer = {
    async propose(input) {
      calls.push(input);
      return Array.from({ length: input.count }, (_, index) =>
        makePatch(`${input.scope}-i${input.iteration}-${index + 1}`, input.scope),
      );
    },
  };
  return { proposer, calls };
}

function makeExecutor(
  options: { referenceScore?: number; probeScore?: number; usage?: TokenUsage } = {},
): {
  executor: AgentExecutor;
  calls: ExecutionContext[];
} {
  const calls: ExecutionContext[] = [];
  const executor: AgentExecutor = async (currentTask, context) => {
    calls.push(context);
    const score =
      context.phase === 'reference' ? (options.referenceScore ?? 0.4) : (options.probeScore ?? 0.8);
    return makeTrajectory(currentTask.id, score, options.usage);
  };
  return { executor, calls };
}

function makeReflector(lessons: Lesson[] = []): {
  reflector: Reflector;
  calls: ReflectInput[];
} {
  const calls: ReflectInput[] = [];
  const reflector: Reflector = {
    async reflect(input) {
      calls.push(input);
      return lessons;
    },
  };
  return { reflector, calls };
}

function createMockStore(initialLessons: Lesson[] = []) {
  const savedLessons: Lesson[][] = [];
  const savedHarnesses: Array<{ domain: string; taskId: string; harness: HarnessSurface }> = [];
  const getLessons = vi.fn(async (_domain: string, _limit?: number) => initialLessons);
  const saveLessons = vi.fn(async (lessons: Lesson[]) => {
    savedLessons.push(lessons);
  });
  const saveAdoptedHarness = vi.fn(
    async (domain: string, taskId: string, harness: HarnessSurface) => {
      savedHarnesses.push({ domain, taskId, harness });
    },
  );
  const getLatestHarness = vi.fn(async () => null as HarnessSurface | null);
  const store: ImprovementStore = {
    getLessons,
    saveLessons,
    saveAdoptedHarness,
    getLatestHarness,
  };
  return {
    store,
    getLessons,
    saveLessons,
    saveAdoptedHarness,
    getLatestHarness,
    savedLessons,
    savedHarnesses,
  };
}

describe('ProposeProbeComposeEngine modes and budget', () => {
  it('runs parallel mode as one iteration of k invariant and k domain proposals', async () => {
    const base = makeHarness();
    const { proposer, calls: proposeCalls } = makeProposer();
    const { executor, calls: executorCalls } = makeExecutor({ referenceScore: 0.4, probeScore: 0.8 });
    const { reflector } = makeReflector();

    const engine = new ProposeProbeComposeEngine({
      executor,
      proposer,
      composer: createDeterministicComposer(),
      reflector,
    });

    const result = await engine.optimizeTask(task, base, {
      mode: 'parallel',
      k: 2,
      concurrency: 2,
    });

    expect(result.iterations).toHaveLength(1);
    expect(result.iterations[0]?.iteration).toBe(1);
    expect(result.probes).toHaveLength(4);
    expect(result.contrasts).toHaveLength(4);
    expect(result.adopted).toBe(true);
    expect(result.decision).toBe('adopt');
    expect(result.mode).toBe('parallel');
    expect(result.k).toBe(2);

    expect(proposeCalls).toHaveLength(2);
    expect(proposeCalls.map((call) => call.scope).sort()).toEqual(['domain', 'invariant']);
    expect(proposeCalls.every((call) => call.count === 2)).toBe(true);
    expect(proposeCalls.every((call) => call.iteration === 1)).toBe(true);
    expect(proposeCalls.every((call) => call.harness.version === '1.0.0')).toBe(true);

    expect(executorCalls).toHaveLength(5);
    expect(executorCalls[0]?.phase).toBe('reference');
    expect(executorCalls[0]?.harness).toEqual(base);
    expect(executorCalls.filter((call) => call.phase === 'probe')).toHaveLength(4);
    expect(result.referenceTrajectory.score).toBe(0.4);
    expect(result.contrasts.every((contrast) => contrast.improved)).toBe(true);
  });

  it('runs sequential mode as k iterations of 1+1 against the previous harness', async () => {
    const base = makeHarness();
    const { proposer, calls: proposeCalls } = makeProposer();
    const { executor, calls: executorCalls } = makeExecutor({ referenceScore: 0.3, probeScore: 0.9 });
    const { reflector } = makeReflector();

    const engine = new ProposeProbeComposeEngine({
      executor,
      proposer,
      composer: createDeterministicComposer(),
      reflector,
    });

    const result = await engine.optimizeTask(task, base, {
      mode: 'sequential',
      k: 3,
      concurrency: 2,
    });

    expect(result.iterations).toHaveLength(3);
    expect(result.iterations.map((iteration) => iteration.iteration)).toEqual([1, 2, 3]);
    expect(result.probes).toHaveLength(6);
    expect(result.adopted).toBe(true);
    expect(result.decision).toBe('adopt');
    expect(result.finalHarness.version).toBe('1.0.3');

    expect(proposeCalls).toHaveLength(6);
    expect(proposeCalls.every((call) => call.count === 1)).toBe(true);

    for (const iteration of [1, 2, 3]) {
      const callsForIteration = proposeCalls.filter((call) => call.iteration === iteration);
      expect(callsForIteration).toHaveLength(2);
      expect(callsForIteration.map((call) => call.scope).sort()).toEqual(['domain', 'invariant']);
      // Iteration N proposes against the harness composed after iteration N-1.
      expect(callsForIteration.every((call) => call.harness.version === `1.0.${iteration - 1}`)).toBe(true);
    }

    // Each subsequent iteration's base harness is the previous iteration's adopted harness.
    expect(result.iterations[1]?.baseHarness).toEqual(result.iterations[0]?.finalHarness);
    expect(result.iterations[2]?.baseHarness).toEqual(result.iterations[1]?.finalHarness);
    expect(executorCalls).toHaveLength(7);
  });

  it('enforces the k budget even when a proposer returns extra patches', async () => {
    const base = makeHarness();
    const proposer: Proposer = {
      async propose(input) {
        return Array.from({ length: input.count + 3 }, (_, index) =>
          makePatch(`extra-${input.scope}-i${input.iteration}-${index + 1}`, input.scope),
        );
      },
    };

    const { executor, calls: executorCalls } = makeExecutor();
    const engine = new ProposeProbeComposeEngine({
      executor,
      proposer,
      composer: createDeterministicComposer(),
      reflector: makeReflector().reflector,
    });

    const parallel = await engine.optimizeTask(task, base, { mode: 'parallel', k: 1 });
    expect(parallel.probes).toHaveLength(2);
    expect(parallel.iterations).toHaveLength(1);

    const sequential = await engine.optimizeTask(task, base, { mode: 'sequential', k: 2 });
    expect(sequential.probes).toHaveLength(4);
    expect(sequential.iterations).toHaveLength(2);
    expect(sequential.iterations.every((iteration) => iteration.probes.length === 2)).toBe(true);
    expect(sequential.probes.every((probe) => probe.patchIds.length === 1)).toBe(true);

    // 2 references + 2 parallel probes + 4 sequential probes.
    expect(executorCalls.filter((call) => call.phase === 'reference')).toHaveLength(2);
    expect(executorCalls.filter((call) => call.phase === 'probe')).toHaveLength(6);
  });

  it('rejects invalid k and concurrency values', async () => {
    const engine = new ProposeProbeComposeEngine({
      executor: makeExecutor().executor,
      proposer: makeProposer().proposer,
      composer: createDeterministicComposer(),
      reflector: makeReflector().reflector,
    });

    await expect(engine.optimizeTask(task, makeHarness(), { k: 0 })).rejects.toThrow(RangeError);
    await expect(engine.optimizeTask(task, makeHarness(), { k: 1.5 })).rejects.toThrow(RangeError);
    await expect(
      engine.optimizeTask(task, makeHarness(), { k: 1, concurrency: 0 }),
    ).rejects.toThrow(RangeError);
  });

  it('tracks token usage with zero estimated cost when no budget is configured', async () => {
    const engine = new ProposeProbeComposeEngine({
      executor: makeExecutor({ usage: { inputTokens: 10, outputTokens: 5 } }).executor,
      proposer: makeProposer().proposer,
      composer: createDeterministicComposer(),
      reflector: makeReflector().reflector,
    });

    const result = await engine.optimizeTask(task, makeHarness(), { mode: 'parallel', k: 1 });

    expect(result.budgetExceeded).toBe(false);
    expect(result.budgetUsage.inputTokens).toBeGreaterThan(0);
    expect(result.budgetUsage.totalTokens).toBeGreaterThan(0);
    expect(result.budgetUsage.estimatedCostUsd).toBe(0);
  });

  it('halts probes and iterations when maxTokens is reached and reports accurate usage', async () => {
    const { executor, calls } = makeExecutor({
      referenceScore: 0.3,
      probeScore: 0.9,
      usage: { inputTokens: 10, outputTokens: 5, totalTokens: 15 },
    });
    const events: EngineEvent[] = [];
    const engine = new ProposeProbeComposeEngine({
      executor,
      proposer: makeProposer().proposer,
      composer: createDeterministicComposer(),
      reflector: makeReflector().reflector,
    });

    const result = await engine.optimizeTask(task, makeHarness(), {
      mode: 'sequential',
      k: 3,
      concurrency: 1,
      budget: { maxTokens: 30 },
      onEvent: (event) => events.push(event),
    });

    expect(result.budgetExceeded).toBe(true);
    expect(result.budgetUsage).toEqual({
      inputTokens: 20,
      outputTokens: 10,
      totalTokens: 30,
      estimatedCostUsd: 0,
    });
    expect(result.iterations).toHaveLength(1);
    expect(result.probes).toHaveLength(1);
    expect(result.contrasts).toHaveLength(1);
    expect(calls.filter((call) => call.phase === 'reference')).toHaveLength(1);
    expect(calls.filter((call) => call.phase === 'probe')).toHaveLength(1);

    const budgetEvents = events.filter((event) => event.type === 'budget_exceeded');
    expect(budgetEvents).toHaveLength(1);
    expect(budgetEvents[0]).toMatchObject({
      type: 'budget_exceeded',
      usage: { inputTokens: 20, outputTokens: 10, totalTokens: 30 },
      budget: { maxTokens: 30 },
    });
  });

  it('halts execution when maxCostUsd is reached and reports estimated cost', async () => {
    const { executor, calls } = makeExecutor({
      referenceScore: 0.3,
      probeScore: 0.9,
      usage: { inputTokens: 10, outputTokens: 5, totalTokens: 15 },
    });
    const events: EngineEvent[] = [];
    const engine = new ProposeProbeComposeEngine({
      executor,
      proposer: makeProposer().proposer,
      composer: createDeterministicComposer(),
      reflector: makeReflector().reflector,
    });

    const result = await engine.optimizeTask(task, makeHarness(), {
      mode: 'sequential',
      k: 3,
      concurrency: 1,
      budget: {
        maxCostUsd: 0.03,
        costPer1kInputTokens: 1,
        costPer1kOutputTokens: 2,
      },
      onEvent: (event) => events.push(event),
    });

    expect(result.budgetExceeded).toBe(true);
    expect(result.budgetUsage.inputTokens).toBe(20);
    expect(result.budgetUsage.outputTokens).toBe(10);
    expect(result.budgetUsage.totalTokens).toBe(30);
    expect(result.budgetUsage.estimatedCostUsd).toBeCloseTo(0.04, 10);
    expect(result.iterations).toHaveLength(1);
    expect(result.probes).toHaveLength(1);
    expect(calls.filter((call) => call.phase === 'probe')).toHaveLength(1);
    expect(events.filter((event) => event.type === 'budget_exceeded')).toHaveLength(1);
  });

  it('stops probing mid-iteration when the budget cap is hit', async () => {
    const { executor, calls } = makeExecutor({
      referenceScore: 0.3,
      probeScore: 0.9,
      usage: { inputTokens: 10, outputTokens: 5, totalTokens: 15 },
    });
    const engine = new ProposeProbeComposeEngine({
      executor,
      proposer: makeProposer().proposer,
      composer: createDeterministicComposer(),
      reflector: makeReflector().reflector,
    });

    const result = await engine.optimizeTask(task, makeHarness(), {
      mode: 'parallel',
      k: 2,
      concurrency: 1,
      budget: { maxTokens: 30 },
    });

    expect(result.budgetExceeded).toBe(true);
    expect(result.iterations).toHaveLength(1);
    expect(result.probes).toHaveLength(1);
    expect(result.budgetUsage.totalTokens).toBe(30);
    expect(calls.filter((call) => call.phase === 'probe')).toHaveLength(1);
  });
});

describe('ProposeProbeComposeEngine composition and reflection', () => {
  it('falls back to keep_baseline when probes show no improvement', async () => {
    const base = makeHarness();
    const { proposer } = makeProposer();
    const { executor } = makeExecutor({ referenceScore: 0.9, probeScore: 0.5 });
    const lesson: Lesson = {
      id: 'lesson-1',
      domain: task.domain,
      scope: 'domain',
      summary: 'This should not be persisted.',
      evidence: { taskId: task.id, contrastSummary: 'Probe scored worse than reference.' },
    };
    const { reflector, calls: reflectCalls } = makeReflector([lesson]);
    const { store, saveAdoptedHarness, saveLessons } = createMockStore();

    const engine = new ProposeProbeComposeEngine({
      executor,
      proposer,
      composer: createDeterministicComposer(),
      reflector,
    });

    const result = await engine.optimizeTask(task, base, {
      mode: 'parallel',
      k: 2,
      store,
    });

    expect(result.decision).toBe('keep_baseline');
    expect(result.adopted).toBe(false);
    expect(result.finalHarness).toEqual(result.baselineHarness);
    expect(result.baselineHarness).toEqual(base);
    expect(result.iterations.every((iteration) => !iteration.adopted)).toBe(true);
    expect(
      result.iterations.every((iteration) => iteration.composition.decision === 'keep_baseline'),
    ).toBe(true);
    expect(result.contrasts.every((contrast) => !contrast.improved)).toBe(true);
    expect(result.lessons).toEqual([]);
    expect(reflectCalls).toHaveLength(1);
    expect(reflectCalls[0]?.adopted).toBe(false);
    expect(saveAdoptedHarness).not.toHaveBeenCalled();
    expect(saveLessons).not.toHaveBeenCalled();
  });

  it('persists the adopted harness and only evidence-gated lessons when adopted', async () => {
    const base = makeHarness();
    const { proposer } = makeProposer();
    const { executor } = makeExecutor({ referenceScore: 0.3, probeScore: 0.9 });

    const validLesson: Lesson = {
      id: 'lesson-valid',
      domain: task.domain,
      scope: 'invariant',
      summary: 'Grounding instructions and a guardrail improved the score.',
      evidence: {
        taskId: task.id,
        contrastSummary: 'Score improved from 0.30 to 0.90.',
      },
    };
    const blankContrastSummary = {
      ...validLesson,
      id: 'lesson-blank-contrast',
      evidence: { taskId: task.id, contrastSummary: '   ' },
    } as Lesson;
    const blankTaskId = {
      ...validLesson,
      id: 'lesson-blank-task',
      evidence: { taskId: '', contrastSummary: 'Score improved.' },
    } as Lesson;
    const missingEvidence = {
      id: 'lesson-missing-evidence',
      domain: task.domain,
      summary: 'No evidence field at all.',
    } as unknown as Lesson;

    const { reflector } = makeReflector([
      validLesson,
      blankContrastSummary,
      blankTaskId,
      missingEvidence,
    ]);
    const { store, saveAdoptedHarness, saveLessons } = createMockStore();

    const engine = new ProposeProbeComposeEngine({
      executor,
      proposer,
      composer: createDeterministicComposer(),
      reflector,
    });

    const result = await engine.optimizeTask(task, base, {
      mode: 'parallel',
      k: 1,
      store,
      adoptionMode: 'auto',
    });

    expect(result.adopted).toBe(true);
    expect(result.decision).toBe('adopt');
    expect(result.finalHarness).not.toEqual(base);
    expect(result.lessons).toEqual([validLesson]);

    expect(saveAdoptedHarness).toHaveBeenCalledTimes(1);
    expect(saveAdoptedHarness).toHaveBeenCalledWith(task.domain, task.id, result.finalHarness);
    expect(saveLessons).toHaveBeenCalledTimes(1);
    expect(saveLessons).toHaveBeenLastCalledWith([validLesson]);

    await expect(result.commit()).resolves.toEqual({ harnessSaved: true, lessonsSaved: 1 });
    expect(saveAdoptedHarness).toHaveBeenCalledTimes(1);
    expect(saveLessons).toHaveBeenCalledTimes(1);
  });

  it('defaults to propose mode and only persists when result.commit() is called', async () => {
    const base = makeHarness();
    const { proposer } = makeProposer();
    const { executor } = makeExecutor({ referenceScore: 0.3, probeScore: 0.9 });
    const validLesson: Lesson = {
      id: 'lesson-proposed',
      domain: task.domain,
      scope: 'invariant',
      summary: 'A proposed lesson that should wait for explicit commit.',
      evidence: {
        taskId: task.id,
        contrastSummary: 'Score improved from 0.30 to 0.90.',
      },
    };
    const { reflector } = makeReflector([validLesson]);
    const { store, saveAdoptedHarness, saveLessons } = createMockStore();
    const events: EngineEvent[] = [];

    const engine = new ProposeProbeComposeEngine({
      executor,
      proposer,
      composer: createDeterministicComposer(),
      reflector,
    });

    const result = await engine.optimizeTask(task, base, {
      mode: 'parallel',
      k: 1,
      store,
      onEvent: (event) => events.push(event),
    });

    expect(result.adoptionMode).toBe('propose');
    expect(result.adopted).toBe(true);
    expect(result.finalHarness).not.toEqual(base);
    expect(diffHarness(result.baselineHarness, result.finalHarness)).toContain('--- harness 1.0.0');
    expect(result.contrasts.some((contrast) => contrast.improved)).toBe(true);
    expect(result.lessons).toEqual([validLesson]);

    expect(saveAdoptedHarness).not.toHaveBeenCalled();
    expect(saveLessons).not.toHaveBeenCalled();
    const initialPersist = events.find((event) => event.type === 'persist');
    expect(initialPersist).toMatchObject({ adopted: true, harnessSaved: false, lessonsSaved: 0 });

    await expect(result.commit()).resolves.toEqual({ harnessSaved: true, lessonsSaved: 1 });
    expect(saveAdoptedHarness).toHaveBeenCalledTimes(1);
    expect(saveAdoptedHarness).toHaveBeenCalledWith(task.domain, task.id, result.finalHarness);
    expect(saveLessons).toHaveBeenCalledTimes(1);
    expect(saveLessons).toHaveBeenCalledWith([validLesson]);

    const persistEvents = events.filter((event) => event.type === 'persist');
    expect(persistEvents).toHaveLength(2);
    expect(persistEvents[1]).toMatchObject({
      adopted: true,
      harnessSaved: true,
      lessonsSaved: 1,
    });

    // commit() is idempotent.
    await expect(result.commit()).resolves.toEqual({ harnessSaved: true, lessonsSaved: 1 });
    expect(saveAdoptedHarness).toHaveBeenCalledTimes(1);
    expect(saveLessons).toHaveBeenCalledTimes(1);
  });

  it('commit() is a no-op when the baseline was kept', async () => {
    const base = makeHarness();
    const { proposer } = makeProposer();
    const { executor } = makeExecutor({ referenceScore: 0.9, probeScore: 0.5 });
    const { reflector } = makeReflector();
    const { store, saveAdoptedHarness, saveLessons } = createMockStore();

    const engine = new ProposeProbeComposeEngine({
      executor,
      proposer,
      composer: createDeterministicComposer(),
      reflector,
    });

    const result = await engine.optimizeTask(task, base, {
      mode: 'parallel',
      k: 1,
      store,
    });

    expect(result.adopted).toBe(false);
    await expect(result.commit()).resolves.toEqual({ harnessSaved: false, lessonsSaved: 0 });
    expect(saveAdoptedHarness).not.toHaveBeenCalled();
    expect(saveLessons).not.toHaveBeenCalled();
  });

  it('does not persist lessons when adopted but the reflector returns none', async () => {
    const base = makeHarness();
    const { proposer } = makeProposer();
    const { executor } = makeExecutor({ referenceScore: 0.3, probeScore: 0.9 });
    const { reflector } = makeReflector([]);
    const { store, saveAdoptedHarness, saveLessons } = createMockStore();

    const engine = new ProposeProbeComposeEngine({
      executor,
      proposer,
      composer: createDeterministicComposer(),
      reflector,
    });

    const result = await engine.optimizeTask(task, base, {
      mode: 'parallel',
      k: 2,
      store,
      adoptionMode: 'auto',
    });

    expect(result.adopted).toBe(true);
    expect(result.lessons).toEqual([]);
    expect(saveAdoptedHarness).toHaveBeenCalledTimes(1);
    expect(saveLessons).not.toHaveBeenCalled();
  });

  it('retrieves lessons before proposing and passes them to the proposer', async () => {
    const priorLesson: Lesson = {
      id: 'prior-lesson',
      domain: task.domain,
      evidence: { taskId: 'previous-task', contrastSummary: 'Previous improvement.' },
    };
    const { store, getLessons } = createMockStore([priorLesson]);
    const { proposer, calls: proposeCalls } = makeProposer();
    const { executor } = makeExecutor({ referenceScore: 0.4, probeScore: 0.8 });

    const engine = new ProposeProbeComposeEngine({
      executor,
      proposer,
      composer: createDeterministicComposer(),
      reflector: makeReflector().reflector,
    });

    await engine.optimizeTask(task, makeHarness(), {
      mode: 'parallel',
      k: 1,
      store,
      lessonLimit: 5,
    });

    expect(getLessons).toHaveBeenCalledWith(task.domain, 5);
    expect(proposeCalls).toHaveLength(2);
    expect(proposeCalls.every((call) => call.lessons.length === 1)).toBe(true);
    expect(proposeCalls[0]?.lessons[0]).toEqual(priorLesson);
  });
});

describe('ProposeProbeComposeEngine probing', () => {
  it('respects the concurrency limit, preserves probe order, and isolates every probe', async () => {
    const base = makeHarness();
    const { proposer } = makeProposer();
    let active = 0;
    let maxActive = 0;
    const executor: AgentExecutor = async (currentTask, context) => {
      if (context.phase === 'reference') return makeTrajectory(currentTask.id, 0.4);
      active += 1;
      maxActive = Math.max(maxActive, active);
      await new Promise((resolve) => setTimeout(resolve, 10));
      active -= 1;
      return makeTrajectory(currentTask.id, 0.8);
    };

    const isolationCalls: ProbeIsolationMeta[] = [];
    const isolation: ProbeIsolation = {
      name: 'test-isolation',
      async run(work, meta) {
        isolationCalls.push(meta);
        return work();
      },
    };

    const engine = new ProposeProbeComposeEngine({
      executor,
      proposer,
      composer: createDeterministicComposer(),
      reflector: makeReflector().reflector,
    });

    const result = await engine.optimizeTask(task, base, {
      mode: 'parallel',
      k: 3,
      concurrency: 2,
      isolation,
    });

    expect(result.probes).toHaveLength(6);
    expect(maxActive).toBeLessThanOrEqual(2);
    expect(maxActive).toBe(2);
    // One reference run plus six probe runs.
    expect(isolationCalls).toHaveLength(7);
    expect(isolationCalls.every((meta) => meta.taskId === task.id)).toBe(true);
    expect(isolationCalls.filter((meta) => meta.phase === 'reference')).toHaveLength(1);
    expect(isolationCalls.filter((meta) => meta.phase === 'probe')).toHaveLength(6);
    expect(result.probes.map((probe) => probe.patchId)).toEqual([
      'invariant-i1-1',
      'invariant-i1-2',
      'invariant-i1-3',
      'domain-i1-1',
      'domain-i1-2',
      'domain-i1-3',
    ]);
    expect(result.probes.every((probe) => probe.harness.version === '1.0.1')).toBe(true);
  });

  it('emits trace events across the full pipeline', async () => {
    const events: string[] = [];
    const engine = new ProposeProbeComposeEngine({
      executor: makeExecutor({ referenceScore: 0.4, probeScore: 0.8 }).executor,
      proposer: makeProposer().proposer,
      composer: createDeterministicComposer(),
      reflector: makeReflector().reflector,
    });

    await engine.optimizeTask(task, makeHarness(), {
      mode: 'parallel',
      k: 1,
      onEvent: (event) => events.push(event.type),
    });

    expect(events[0]).toBe('configure');
    expect(events).toContain('reference');
    expect(events).toContain('lessons');
    expect(events).toContain('propose');
    expect(events).toContain('probe');
    expect(events).toContain('compose');
    expect(events).toContain('reflect');
    expect(events).toContain('persist');
  });
});
