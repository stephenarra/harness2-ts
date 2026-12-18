import {
  BehavioralContrastSchema,
  CompositionResultSchema,
  HarnessPatchSchema,
  HarnessSurfaceSchema,
  LessonSchema,
  type BehavioralContrast,
  type CompositionDecision,
  type CompositionResult,
  type HarnessPatch,
  type HarnessSurface,
  type Lesson,
  type ProposalScope,
} from './schemas';
import { applyPatch } from './patch';
import type {
  AdoptionMode,
  AgentExecutor,
  BudgetConfig,
  BudgetUsage,
  CommitResult,
  Composer,
  ComposeInput,
  EngineDependencies,
  EngineEvent,
  ExecutionContext,
  ImprovementStore,
  IterationRecord,
  OptimizationResult,
  OptimizeOptions,
  ProbeIsolation,
  ProbeIsolationMeta,
  ProbeRecord,
  ProposeInput,
  Proposer,
  Reflector,
  ReflectInput,
  TaskInput,
  ToolExecutor,
  Trajectory,
} from './types';

export const inlineProbeIsolation: ProbeIsolation = {
  name: 'inline',
  async run<T>(work: () => Promise<T>): Promise<T> {
    return work();
  },
};

/**
 * Compare a candidate trajectory against a reference trajectory.
 * A higher score wins; on equal scores a success beats a failure.
 */
export function isImprovedTrajectory(reference: Trajectory, candidate: Trajectory): boolean {
  if (candidate.score > reference.score) return true;
  if (candidate.score < reference.score) return false;
  return candidate.success && !reference.success;
}

function roundScore(value: number): number {
  if (!Number.isFinite(value)) return value;
  return Math.round(value * 1_000_000) / 1_000_000;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function readTokenCount(value: unknown): number | undefined {
  if (typeof value === 'number') {
    return Number.isFinite(value) && value >= 0 ? value : undefined;
  }
  if (isRecord(value)) {
    return readTokenCount(value.total ?? value.value ?? value.count);
  }
  return undefined;
}

function extractTrajectoryTokens(trajectory: Trajectory): {
  inputTokens: number;
  outputTokens: number;
  totalTokens: number;
} {
  const metadata = isRecord(trajectory.metadata) ? trajectory.metadata : {};
  const trajectoryUsage = (trajectory as Trajectory & { usage?: unknown }).usage;
  const usage = isRecord(metadata.usage)
    ? metadata.usage
    : isRecord(trajectoryUsage)
      ? trajectoryUsage
      : metadata;
  const inputTokens = readTokenCount(usage.inputTokens ?? usage.promptTokens) ?? 0;
  const outputTokens = readTokenCount(usage.outputTokens ?? usage.completionTokens) ?? 0;
  const totalTokens = readTokenCount(usage.totalTokens) ?? inputTokens + outputTokens;
  return { inputTokens, outputTokens, totalTokens };
}

function estimatedCostUsd(
  inputTokens: number,
  outputTokens: number,
  budget: BudgetConfig | undefined,
): number {
  const inputRate = budget?.costPer1kInputTokens ?? 0;
  const outputRate = budget?.costPer1kOutputTokens ?? 0;
  return (
    (inputTokens / 1000) * (Number.isFinite(inputRate) ? inputRate : 0) +
    (outputTokens / 1000) * (Number.isFinite(outputRate) ? outputRate : 0)
  );
}

/**
 * Persist an adopted result's harness and evidence-gated lessons to a store.
 * Returns a no-op outcome when there is no store or the baseline was kept.
 */
export async function commitOptimizationResult(
  store: ImprovementStore | undefined,
  result: Pick<OptimizationResult, 'adopted' | 'domain' | 'taskId' | 'finalHarness' | 'lessons'>,
): Promise<CommitResult> {
  if (!store || !result.adopted) {
    return { harnessSaved: false, lessonsSaved: 0 };
  }
  await store.saveAdoptedHarness(result.domain, result.taskId, result.finalHarness);
  let lessonsSaved = 0;
  if (result.lessons.length > 0) {
    await store.saveLessons(result.lessons);
    lessonsSaved = result.lessons.length;
  }
  return { harnessSaved: true, lessonsSaved };
}

function formatScore(value: number): string {
  return Number.isFinite(value) ? value.toFixed(2) : String(value);
}

function formatDelta(value: number): string {
  const sign = value > 0 ? '+' : '';
  return `${sign}${formatScore(value)}`;
}

function stepCount(trajectory: Trajectory): number {
  return Array.isArray(trajectory.steps) ? trajectory.steps.length : 0;
}

function toolCallCount(trajectory: Trajectory): number {
  if (!Array.isArray(trajectory.steps)) return 0;
  return trajectory.steps.reduce(
    (total, step) => total + (Array.isArray(step.toolCalls) ? step.toolCalls.length : 0),
    0,
  );
}

function summarizeTrajectory(label: string, trajectory: Trajectory): string {
  return `${label}: score=${formatScore(trajectory.score)} success=${Boolean(trajectory.success)} steps=${stepCount(trajectory)} toolCalls=${toolCallCount(trajectory)}`;
}

export function createTrajectoryContrast(
  task: TaskInput,
  reference: Trajectory,
  probe: ProbeRecord,
): BehavioralContrast {
  const referenceScore = reference.score;
  const probeScore = probe.trajectory.score;
  const scoreDelta = roundScore(probeScore - referenceScore);
  const improved = isImprovedTrajectory(reference, probe.trajectory);
  const referenceSummary = summarizeTrajectory('reference', reference);
  const probeSummary = summarizeTrajectory(`probe ${probe.patchId}`, probe.trajectory);
  const contrastSummary = improved
    ? `Improved ${probe.patchId} by ${formatDelta(scoreDelta)} (${formatScore(referenceScore)} -> ${formatScore(probeScore)}); success ${Boolean(reference.success)} -> ${Boolean(probe.trajectory.success)}, steps ${stepCount(probe.trajectory)}.`
    : `No improvement for ${probe.patchId}: score ${formatScore(referenceScore)} -> ${formatScore(probeScore)} (${formatDelta(scoreDelta)}).`;

  return BehavioralContrastSchema.parse({
    probeId: probe.id,
    taskId: task.id,
    patchId: probe.patchId,
    patchIds: probe.patchIds,
    scope: probe.scope,
    referenceScore,
    probeScore,
    scoreDelta,
    referenceSuccess: Boolean(reference.success),
    probeSuccess: Boolean(probe.trajectory.success),
    improved,
    referenceSummary,
    probeSummary,
    contrastSummary,
  });
}

async function mapWithConcurrency<T, R>(
  items: readonly T[],
  limit: number,
  worker: (item: T, index: number) => Promise<R>,
): Promise<R[]> {
  if (items.length === 0) return [];
  const results: R[] = new Array<R>(items.length);
  let nextIndex = 0;
  const workerCount = Math.min(limit, items.length);
  const workers: Promise<void>[] = [];
  for (let workerIndex = 0; workerIndex < workerCount; workerIndex += 1) {
    workers.push(
      (async () => {
        while (true) {
          const current = nextIndex;
          nextIndex += 1;
          if (current >= items.length) break;
          const item = items[current] as T;
          results[current] = await worker(item, current);
        }
      })(),
    );
  }
  await Promise.all(workers);
  return results;
}

function attachIsolationHooks(
  context: ExecutionContext,
  isolation: ProbeIsolation,
  meta: ProbeIsolationMeta,
): void {
  const executeTool: ToolExecutor = async (toolName, args, execute) => {
    if (typeof isolation.executeTool === 'function') {
      return isolation.executeTool(toolName, args, execute, meta);
    }
    return await execute();
  };
  context.executeTool = executeTool;
  context.runTool = executeTool;
  context.callTool = executeTool;
}

function normalizeComposition(raw: unknown): CompositionResult {
  if (raw && typeof raw === 'object') {
    const record = raw as Record<string, unknown>;
    if (!('harness' in record) && 'composedHarness' in record) {
      return CompositionResultSchema.parse({ ...record, harness: record.composedHarness });
    }
  }
  return CompositionResultSchema.parse(raw);
}

function gateLesson(raw: unknown, task: TaskInput, index: number): Lesson | null {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null;
  const record = raw as Record<string, unknown>;
  const evidenceRaw = record.evidence;
  if (!evidenceRaw || typeof evidenceRaw !== 'object' || Array.isArray(evidenceRaw)) return null;
  const evidence = evidenceRaw as Record<string, unknown>;

  const taskId = typeof evidence.taskId === 'string' ? evidence.taskId.trim() : '';
  const contrastSummary =
    typeof evidence.contrastSummary === 'string' ? evidence.contrastSummary.trim() : '';
  if (taskId.length === 0 || contrastSummary.length === 0) return null;

  const id =
    typeof record.id === 'string' && record.id.trim().length > 0
      ? record.id.trim()
      : `lesson-${task.domain}-${task.id}-${index + 1}`;
  const domain =
    typeof record.domain === 'string' && record.domain.trim().length > 0
      ? record.domain.trim()
      : task.domain;

  const candidate: Record<string, unknown> = {
    ...record,
    id,
    domain,
    evidence: { ...evidence, taskId, contrastSummary },
  };
  const parsed = LessonSchema.safeParse(candidate);
  return parsed.success ? parsed.data : null;
}

export class ProposeProbeComposeEngine {
  private readonly executor: AgentExecutor;
  private readonly proposer: Proposer;
  private readonly composer: Composer;
  private readonly reflector: Reflector;
  private readonly defaultIsolation: ProbeIsolation;
  private readonly defaultStore: ImprovementStore | undefined;

  constructor(deps: EngineDependencies) {
    if (!deps || typeof deps.executor !== 'function') {
      throw new TypeError('ProposeProbeComposeEngine requires an executor function');
    }
    if (!deps.proposer || typeof deps.proposer.propose !== 'function') {
      throw new TypeError('ProposeProbeComposeEngine requires a proposer');
    }
    if (!deps.composer || typeof deps.composer.compose !== 'function') {
      throw new TypeError('ProposeProbeComposeEngine requires a composer');
    }
    if (!deps.reflector || typeof deps.reflector.reflect !== 'function') {
      throw new TypeError('ProposeProbeComposeEngine requires a reflector');
    }
    this.executor = deps.executor;
    this.proposer = deps.proposer;
    this.composer = deps.composer;
    this.reflector = deps.reflector;
    this.defaultIsolation = deps.isolation ?? inlineProbeIsolation;
    this.defaultStore = deps.store;
  }

  async optimizeTask(
    task: TaskInput,
    baseHarness: HarnessSurface,
    options: OptimizeOptions = {},
  ): Promise<OptimizationResult> {
    const mode = options.mode ?? 'parallel';
    if (mode !== 'parallel' && mode !== 'sequential') {
      throw new Error(`Invalid optimization mode: ${String(mode)}`);
    }

    const adoptionMode: AdoptionMode = options.adoptionMode ?? 'propose';
    if (adoptionMode !== 'propose' && adoptionMode !== 'auto') {
      throw new Error(`Invalid adoption mode: ${String(adoptionMode)}`);
    }

    const k = options.k ?? 1;
    if (!Number.isInteger(k) || k < 1) {
      throw new RangeError('k must be a positive integer');
    }

    const concurrency = options.concurrency ?? 2;
    if (!Number.isInteger(concurrency) || concurrency < 1) {
      throw new RangeError('concurrency must be a positive integer');
    }

    const isolation = options.isolation ?? this.defaultIsolation;
    if (!isolation || typeof isolation.run !== 'function') {
      throw new TypeError('isolation must provide a run() function');
    }

    const store = options.store ?? this.defaultStore;
    const emit = (event: EngineEvent): void => {
      options.onEvent?.(event);
    };

    const budget = options.budget;
    const budgetUsage: BudgetUsage = {
      inputTokens: 0,
      outputTokens: 0,
      totalTokens: 0,
      estimatedCostUsd: 0,
    };
    let budgetExceeded = false;

    const isBudgetReached = (): boolean => {
      if (!budget) return false;
      if (
        typeof budget.maxTokens === 'number' &&
        Number.isFinite(budget.maxTokens) &&
        budgetUsage.totalTokens >= budget.maxTokens
      ) {
        return true;
      }
      if (
        typeof budget.maxCostUsd === 'number' &&
        Number.isFinite(budget.maxCostUsd) &&
        budgetUsage.estimatedCostUsd >= budget.maxCostUsd
      ) {
        return true;
      }
      return false;
    };

    const checkBudget = (): boolean => {
      if (!isBudgetReached()) return false;
      if (!budgetExceeded) {
        budgetExceeded = true;
        emit({
          type: 'budget_exceeded',
          usage: { ...budgetUsage },
          budget: { ...budget },
        });
      }
      return true;
    };

    const recordTrajectoryUsage = (trajectory: Trajectory): void => {
      const tokens = extractTrajectoryTokens(trajectory);
      budgetUsage.inputTokens += tokens.inputTokens;
      budgetUsage.outputTokens += tokens.outputTokens;
      budgetUsage.totalTokens += tokens.totalTokens;
      budgetUsage.estimatedCostUsd = estimatedCostUsd(
        budgetUsage.inputTokens,
        budgetUsage.outputTokens,
        budget,
      );
    };

    const baselineHarness = HarnessSurfaceSchema.parse(baseHarness);
    emit({ type: 'configure', task, mode, k, concurrency });

    // 1. Reference run against the baseline harness. The isolation layer wraps
    // the reference run too so it can record tool responses / workspace state.
    const referenceContext: ExecutionContext = {
      harness: baselineHarness,
      task,
      phase: 'reference',
    };
    const referenceMeta: ProbeIsolationMeta = {
      taskId: task.id,
      patchId: 'reference',
      iteration: 0,
      index: 0,
      phase: 'reference',
      context: referenceContext,
    };
    attachIsolationHooks(referenceContext, isolation, referenceMeta);
    const referenceTrajectory = await isolation.run(
      () => this.executor(task, referenceContext),
      referenceMeta,
    );
    recordTrajectoryUsage(referenceTrajectory);
    emit({ type: 'reference', trajectory: referenceTrajectory, harness: baselineHarness });
    checkBudget();

    // 2. Retrieve prior lessons.
    let lessons: Lesson[] = [];
    if (store) {
      const retrieved =
        options.lessonLimit !== undefined
          ? await store.getLessons(task.domain, options.lessonLimit)
          : await store.getLessons(task.domain);
      lessons = Array.isArray(retrieved) ? [...retrieved] : [];
    }
    emit({ type: 'lessons', domain: task.domain, lessons });

    const proposeForScope = async (
      harness: HarnessSurface,
      scope: ProposalScope,
      count: number,
      iteration: number,
    ): Promise<HarnessPatch[]> => {
      const input: ProposeInput = {
        task,
        harness,
        referenceTrajectory,
        lessons,
        scope,
        count,
        iteration,
      };
      const proposed = await this.proposer.propose(input);
      if (!Array.isArray(proposed)) {
        throw new TypeError('Proposer.propose must return an array of patches');
      }
      // Enforce the proposal budget even if a proposer returns too many patches.
      return proposed.slice(0, count).map((patch) => HarnessPatchSchema.parse(patch));
    };

    const runIteration = async (
      iteration: number,
      iterationBase: HarnessSurface,
      patches: HarnessPatch[],
    ): Promise<IterationRecord> => {
      // 3. Probe each candidate harness in isolation, with bounded concurrency.
      const candidates = patches.map((patch) => ({
        patch,
        candidate: applyPatch(iterationBase, patch),
      }));

      const probeResults = await mapWithConcurrency(
        candidates,
        concurrency,
        async ({ patch, candidate }, index): Promise<ProbeRecord | null> => {
          // Stop launching further probes once the hard budget cap is reached.
          if (checkBudget()) return null;
          const probeId = `probe-i${iteration}-p${index + 1}-${patch.id}`;
          const context: ExecutionContext = {
            harness: candidate,
            task,
            phase: 'probe',
            patch,
            iteration,
          };
          const meta: ProbeIsolationMeta = {
            taskId: task.id,
            patchId: patch.id,
            iteration,
            index,
            phase: 'probe',
            context,
            probeId,
          };
          attachIsolationHooks(context, isolation, meta);
          const trajectory = await isolation.run(() => this.executor(task, context), meta);
          recordTrajectoryUsage(trajectory);
          checkBudget();
          const probe: ProbeRecord = {
            id: probeId,
            taskId: task.id,
            patchId: patch.id,
            patchIds: [patch.id],
            scope: patch.scope,
            iteration,
            harness: candidate,
            trajectory,
            patch,
          };
          return probe;
        },
      );
      const probes = probeResults.filter((probe): probe is ProbeRecord => probe !== null);

      const contrasts = probes.map((probe) => createTrajectoryContrast(task, referenceTrajectory, probe));
      for (let index = 0; index < probes.length; index += 1) {
        const probe = probes[index];
        const contrast = contrasts[index];
        if (probe && contrast) {
          emit({ type: 'probe', iteration, probe, contrast });
        }
      }

      // 4. Compose: adopt a composed harness or explicitly keep the baseline.
      const composeInput: ComposeInput = {
        task,
        baseHarness: iterationBase,
        referenceTrajectory,
        patches,
        probes,
        contrasts,
        iteration,
      };
      const composition = normalizeComposition(await this.composer.compose(composeInput));
      const composedHarness = composition.harness;
      if (composition.decision === 'adopt' && !composedHarness) {
        throw new Error(`Composer returned decision "adopt" without a harness in iteration ${iteration}`);
      }
      const adopted = composition.decision === 'adopt' && composedHarness != null;
      const finalHarness = adopted && composedHarness ? composedHarness : iterationBase;

      emit({ type: 'compose', iteration, composition, harness: finalHarness, adopted });

      return {
        iteration,
        baseHarness: iterationBase,
        patches,
        probes,
        contrasts,
        composition,
        adopted,
        finalHarness,
      };
    };

    const iterations: IterationRecord[] = [];
    let currentHarness = baselineHarness;

    if (mode === 'parallel') {
      const iteration = 1;
      if (!checkBudget()) {
        const [invariantPatches, domainPatches] = await Promise.all([
          proposeForScope(baselineHarness, 'invariant', k, iteration),
          proposeForScope(baselineHarness, 'domain', k, iteration),
        ]);
        emit({ type: 'propose', iteration, scope: 'invariant', patches: invariantPatches });
        emit({ type: 'propose', iteration, scope: 'domain', patches: domainPatches });

        const patches = [...invariantPatches, ...domainPatches];
        const record = await runIteration(iteration, baselineHarness, patches);
        iterations.push(record);
        currentHarness = record.finalHarness;
      }
    } else {
      for (let iteration = 1; iteration <= k; iteration += 1) {
        if (checkBudget()) break;
        const iterationBase = currentHarness;
        const [invariantPatches, domainPatches] = await Promise.all([
          proposeForScope(iterationBase, 'invariant', 1, iteration),
          proposeForScope(iterationBase, 'domain', 1, iteration),
        ]);
        emit({ type: 'propose', iteration, scope: 'invariant', patches: invariantPatches });
        emit({ type: 'propose', iteration, scope: 'domain', patches: domainPatches });

        const patches = [...invariantPatches, ...domainPatches];
        const record = await runIteration(iteration, iterationBase, patches);
        iterations.push(record);
        currentHarness = record.finalHarness;
      }
    }

    const probes = iterations.flatMap((record) => record.probes);
    const contrasts = iterations.flatMap((record) => record.contrasts);
    const adopted = iterations.some((record) => record.adopted);
    const decision: CompositionDecision = adopted ? 'adopt' : 'keep_baseline';
    const lastIteration = iterations[iterations.length - 1];
    const finalHarness = lastIteration ? lastIteration.finalHarness : baselineHarness;

    // 5. Reflect: only evidence-gated lessons are kept, and only when a new harness was adopted.
    const reflectInput: ReflectInput = {
      task,
      baselineHarness,
      finalHarness,
      adopted,
      decision,
      referenceTrajectory,
      probes,
      contrasts,
      iterations,
      existingLessons: lessons,
    };
    const rawLessons = await this.reflector.reflect(reflectInput);
    if (!Array.isArray(rawLessons)) {
      throw new TypeError('Reflector.reflect must return an array of lessons');
    }
    const rawLessonCount = rawLessons.length;
    const gatedLessons: Lesson[] = [];
    if (adopted) {
      rawLessons.forEach((rawLesson, index) => {
        const lesson = gateLesson(rawLesson, task, index);
        if (lesson) gatedLessons.push(lesson);
      });
    }
    emit({ type: 'reflect', adopted, rawLessonCount, lessons: gatedLessons });

    const result: OptimizationResult = {
      adopted,
      decision,
      domain: task.domain,
      taskId: task.id,
      baselineHarness,
      finalHarness,
      referenceTrajectory,
      probes,
      contrasts,
      lessons: gatedLessons,
      iterations,
      mode,
      k,
      adoptionMode,
      budgetExceeded,
      budgetUsage: { ...budgetUsage },
      commit: async () => ({ harnessSaved: false, lessonsSaved: 0 }),
    };

    let commitOutcome: CommitResult | undefined;
    const commit = async (): Promise<CommitResult> => {
      if (commitOutcome) return commitOutcome;
      const outcome = await commitOptimizationResult(store, result);
      commitOutcome = outcome;
      emit({
        type: 'persist',
        adopted: result.adopted,
        harnessSaved: outcome.harnessSaved,
        lessonsSaved: outcome.lessonsSaved,
      });
      return outcome;
    };
    result.commit = commit;

    if (adoptionMode === 'auto' && store && adopted) {
      await commit();
    } else {
      emit({ type: 'persist', adopted, harnessSaved: false, lessonsSaved: 0 });
    }

    return result;
  }
}
