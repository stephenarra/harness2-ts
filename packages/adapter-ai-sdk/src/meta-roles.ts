import { generateText, Output } from 'ai';
import type { LanguageModel } from 'ai';
import { z } from 'zod';
import {
  BehavioralContrastSchema,
  CompositionDecisionSchema,
  HarnessPatchSchema,
  HarnessSurfaceSchema,
  LessonSchema,
  ProposalScopeSchema,
  applyPatch,
  isImprovedTrajectory,
  type BehavioralContrast,
  type Composer,
  type ComposeInput,
  type CompositionResult,
  type HarnessPatch,
  type HarnessSurface,
  type Lesson,
  type ProbeRecord,
  type Proposer,
  type ProposeInput,
  type ReflectInput,
  type Reflector,
  type Trajectory,
} from '@harness2-ts/core';

export type AiSdkMetaRolesOptions = {
  model: LanguageModel;
  maxOutputTokens?: number;
};

export type AiSdkMetaRoles = {
  proposer: Proposer;
  composer: Composer;
  reflector: Reflector;
};

const ProposerResponseSchema = z.union([
  z.object({ patches: z.array(HarnessPatchSchema) }).passthrough(),
  z.array(HarnessPatchSchema),
]);

const ComposerResponseSchema = z
  .object({
    decision: CompositionDecisionSchema.optional(),
    mergedPatch: HarnessPatchSchema.nullable().optional(),
    patch: HarnessPatchSchema.nullable().optional(),
    harness: HarnessSurfaceSchema.nullable().optional(),
    composedHarness: HarnessSurfaceSchema.nullable().optional(),
    contrasts: z.array(BehavioralContrastSchema).optional(),
    rationale: z.string().optional(),
    selectedPatchIds: z.array(z.string()).optional(),
  })
  .passthrough();

const RawReflectedLessonSchema = z
  .object({
    id: z.string().optional(),
    domain: z.string().optional(),
    scope: ProposalScopeSchema.optional(),
    patchId: z.string().optional(),
    hypothesis: z.string().optional(),
    summary: z.string().optional(),
    lesson: z.string().optional(),
    evidence: z
      .object({
        taskId: z.string().optional(),
        contrastSummary: z.string().optional(),
        referenceScore: z.number().optional(),
        probeScore: z.number().optional(),
        probeId: z.string().optional(),
        patchId: z.string().optional(),
      })
      .passthrough()
      .nullable()
      .optional(),
    tags: z.array(z.string()).optional(),
    createdAt: z.string().optional(),
  })
  .passthrough();

const ReflectorResponseSchema = z.union([
  z.object({ lessons: z.array(RawReflectedLessonSchema) }).passthrough(),
  z.array(RawReflectedLessonSchema),
]);

type RawReflectedLesson = z.infer<typeof RawReflectedLessonSchema>;

async function generateStructured<T>(options: {
  model: LanguageModel;
  system: string;
  prompt: string;
  schema: z.ZodType<T>;
  name: string;
  maxOutputTokens?: number;
}): Promise<T> {
  const result = await generateText({
    model: options.model,
    system: options.system,
    prompt: options.prompt,
    output: Output.object({
      schema: options.schema,
      name: options.name,
    }),
    ...(options.maxOutputTokens !== undefined
      ? { maxOutputTokens: options.maxOutputTokens }
      : {}),
  });
  return (result as unknown as { output: T }).output;
}

function jsonBlock(value: unknown): string {
  try {
    return JSON.stringify(value, null, 2);
  } catch {
    return String(value);
  }
}

function nonEmpty(value: string | undefined): string | undefined {
  if (typeof value !== 'string') return undefined;
  const trimmed = value.trim();
  return trimmed.length > 0 ? trimmed : undefined;
}

function extractPatches(raw: unknown): HarnessPatch[] {
  if (Array.isArray(raw)) return raw.map((patch) => HarnessPatchSchema.parse(patch));
  if (raw && typeof raw === 'object') {
    const record = raw as Record<string, unknown>;
    if (Array.isArray(record.patches)) {
      return record.patches.map((patch) => HarnessPatchSchema.parse(patch));
    }
    if (record.patch && typeof record.patch === 'object') {
      return [HarnessPatchSchema.parse(record.patch)];
    }
  }
  return [];
}

function pickBestProbe(probes: readonly ProbeRecord[]): ProbeRecord | undefined {
  let best: ProbeRecord | undefined;
  for (const probe of probes) {
    if (!best) {
      best = probe;
      continue;
    }
    if (probe.trajectory.score > best.trajectory.score) {
      best = probe;
    } else if (
      probe.trajectory.score === best.trajectory.score &&
      probe.trajectory.success &&
      !best.trajectory.success
    ) {
      best = probe;
    }
  }
  return best;
}

function formatTrajectorySummary(trajectory: Trajectory): Record<string, unknown> {
  return {
    taskId: trajectory.taskId,
    output: trajectory.output,
    success: trajectory.success,
    score: trajectory.score,
    steps: trajectory.steps.map((step) => ({
      index: step.index,
      role: step.role,
      content: step.content,
      toolCalls: step.toolCalls,
      observation: step.observation,
    })),
    metadata: trajectory.metadata,
  };
}

const PROPOSER_SYSTEM_PROMPT = `You are the Proposer in the harness2-ts optimization loop.
Your job is to propose scoped, testable improvements (HarnessPatch objects) to a HarnessSurface based on a task, a reference trajectory, and previously learned lessons.

A HarnessPatch has this exact shape:
{
  "id": string,
  "scope": "invariant" | "domain",
  "hypothesis": string,
  "ops": PatchOp[]
}
Supported PatchOps:
- { "op": "replace_instructions", "instructions": string }
- { "op": "add_guardrail", "guardrail": string }
- { "op": "remove_guardrail", "index": integer }
- { "op": "set_tool_guidance", "tool": string, "guidance": string }
- { "op": "upsert_skill", "skill": { "name": string, "description"?: string, "content"?: string, "instructions"?: string, "tags"?: string[] } }
- { "op": "add_memory", "memory": { "id"?: string, "content": string, "tags"?: string[] } }

Scope discipline is critical:
- "invariant" patches target general process, reasoning, verification, planning, or tool-use discipline that should transfer across domains. Do NOT put domain-specific facts, jargon, or policies in invariant patches.
- "domain" patches target domain-specific knowledge, pitfalls, policies, skills, memory notes, or domain tool guidance. They should complement, not duplicate, invariant process guidance.

Every patch MUST include an explicit behavioral hypothesis describing the observable behavior change and why it should improve the outcome. Incorporate retrieved lessons as evidence about what worked or failed before, but do not blindly copy them. Produce exactly the requested number of distinct, high-quality patches for the requested scope. Prefer concise, concrete guidance over generic filler.

Return a JSON object of the form { "patches": HarnessPatch[] }.`;

function buildProposerPrompt(input: ProposeInput): string {
  return [
    `Proposal scope: ${input.scope}`,
    `Requested patch count: ${input.count}`,
    `Iteration: ${input.iteration}`,
    '',
    '## Task',
    jsonBlock(input.task),
    '',
    '## Current HarnessSurface',
    jsonBlock(input.harness),
    '',
    '## Reference Trajectory',
    jsonBlock(formatTrajectorySummary(input.referenceTrajectory)),
    '',
    '## Retrieved Lessons',
    jsonBlock(input.lessons),
    '',
    `Propose ${input.count} ${input.scope} patch(es). Each hypothesis must state the concrete behavioral change expected.`,
  ].join('\n');
}

const COMPOSER_SYSTEM_PROMPT = `You are the Composer in the harness2-ts optimization loop.
You perform contrastive analysis across a reference trajectory and candidate probe executions. Each candidate pairs a HarnessPatch with the probe trajectory produced when that patch was applied, plus a BehavioralContrast summarizing score/success differences.

Compare behavior, not just scores: inspect what the reference and candidate agents actually did, which tool calls and observations changed, and whether the candidate patch's behavioral hypothesis was supported. Merge only improvements that are evidence-backed and compatible with the base harness; discard redundant, conflicting, or unsupported changes.

You must choose one of two decisions:
1. "adopt": emit "decision": "adopt", a valid mergedPatch (HarnessPatch with id, scope, hypothesis, and non-empty ops) and/or a complete resulting harness, a rationale explaining the contrastive evidence, selectedPatchIds, and a BehavioralContrast[] analysis in "contrasts" covering the candidates you evaluated.
2. "keep_baseline": emit "decision": "keep_baseline", null/omitted mergedPatch and harness, a rationale, and "contrasts" describing why no candidate earned adoption. Choose keep_baseline whenever no candidate shows credible improvement over the reference or evidence is insufficient.

Every BehavioralContrast must include: taskId, referenceScore, probeScore, scoreDelta, referenceSuccess, probeSuccess, improved, referenceSummary, probeSummary, contrastSummary (and probeId/patchId/patchIds/scope when known).

Return JSON matching:
{
  "decision": "adopt" | "keep_baseline",
  "mergedPatch": HarnessPatch | null,
  "harness": HarnessSurface | null,
  "contrasts": BehavioralContrast[],
  "rationale": string,
  "selectedPatchIds": string[]
}`;

function buildComposerPrompt(input: ComposeInput): string {
  const contrastByProbe = new Map<string, BehavioralContrast>();
  for (const contrast of input.contrasts) {
    if (contrast.probeId) contrastByProbe.set(contrast.probeId, contrast);
  }
  const patchById = new Map(input.patches.map((patch) => [patch.id, patch]));

  const candidates = input.probes.map((probe) => ({
    probeId: probe.id,
    patchId: probe.patchId,
    patchIds: probe.patchIds,
    scope: probe.scope,
    patch: probe.patch ?? patchById.get(probe.patchId) ?? null,
    probeTrajectory: formatTrajectorySummary(probe.trajectory),
    contrast:
      contrastByProbe.get(probe.id) ??
      input.contrasts.find((contrast) => contrast.patchId === probe.patchId) ??
      null,
  }));

  return [
    `Iteration: ${input.iteration}`,
    '',
    '## Task',
    jsonBlock(input.task),
    '',
    '## Base HarnessSurface',
    jsonBlock(input.baseHarness),
    '',
    '## Reference Trajectory',
    jsonBlock(formatTrajectorySummary(input.referenceTrajectory)),
    '',
    '## Proposed Patches',
    jsonBlock(input.patches),
    '',
    '## Candidate (patch, probeTrajectory) Pairs',
    jsonBlock(candidates),
    '',
    '## Behavioral Contrasts',
    jsonBlock(input.contrasts),
    '',
    'Decide whether to adopt a merged harness or keep the baseline, and justify the decision using concrete contrasts.',
  ].join('\n');
}

const REFLECTOR_SYSTEM_PROMPT = `You are the Reflector in the harness2-ts optimization loop.
Extract durable lessons for future iterations ONLY when they are directly backed by concrete BehavioralContrast evidence from probe executions. This is a strict evidence gate:
- Every lesson MUST cite evidence.taskId and evidence.contrastSummary taken from an actual BehavioralContrast in the provided input.
- Include evidence.probeId and evidence.patchId when they identify the supporting contrast, along with referenceScore and probeScore when available.
- Never infer lessons from intuition, the baseline alone, or unprobed ideas.
- If the run did not adopt a change, or no concrete contrast supports a claim, return an empty lessons array.
- Prefer concise, reusable lessons that distinguish general process improvements from domain-specific knowledge. Avoid duplicating existingLessons.

Return a JSON object of the form { "lessons": Lesson[] }, where each Lesson has:
{
  "id": string,
  "domain": string,
  "scope"?: "invariant" | "domain",
  "patchId"?: string,
  "hypothesis"?: string,
  "summary"?: string,
  "lesson"?: string,
  "evidence": { "taskId": string, "contrastSummary": string, "referenceScore"?: number, "probeScore"?: number, "probeId"?: string, "patchId"?: string },
  "tags"?: string[],
  "createdAt"?: string
}`;

function buildReflectorPrompt(input: ReflectInput): string {
  const iterationSummaries = input.iterations.map((iteration) => ({
    iteration: iteration.iteration,
    adopted: iteration.adopted,
    decision: iteration.composition.decision,
    rationale: iteration.composition.rationale,
    selectedPatchIds: iteration.composition.selectedPatchIds,
    patchIds: iteration.patches.map((patch) => patch.id),
    probeIds: iteration.probes.map((probe) => probe.id),
  }));

  return [
    `Adopted: ${String(input.adopted)}`,
    `Decision: ${input.decision}`,
    '',
    '## Task',
    jsonBlock(input.task),
    '',
    '## Baseline Harness',
    jsonBlock(input.baselineHarness),
    '',
    '## Final Harness',
    jsonBlock(input.finalHarness),
    '',
    '## Reference Trajectory',
    jsonBlock(formatTrajectorySummary(input.referenceTrajectory)),
    '',
    '## Probes',
    jsonBlock(
      input.probes.map((probe) => ({
        id: probe.id,
        taskId: probe.taskId,
        patchId: probe.patchId,
        patchIds: probe.patchIds,
        scope: probe.scope,
        iteration: probe.iteration,
        patch: probe.patch ?? null,
        trajectory: formatTrajectorySummary(probe.trajectory),
      })),
    ),
    '',
    '## Behavioral Contrasts (the only valid evidence)',
    jsonBlock(input.contrasts),
    '',
    '## Iterations',
    jsonBlock(iterationSummaries),
    '',
    '## Existing Lessons',
    jsonBlock(input.existingLessons),
    '',
    'Return only evidence-gated lessons supported by the Behavioral Contrasts above.',
  ].join('\n');
}

function gateReflectedLesson(
  raw: RawReflectedLesson,
  input: ReflectInput,
  index: number,
  seenIds: Set<string>,
): Lesson | null {
  if (!raw || typeof raw !== 'object') return null;
  const evidence = raw.evidence;
  if (!evidence || typeof evidence !== 'object') return null;

  const taskId = nonEmpty(evidence.taskId);
  const contrastSummary = nonEmpty(evidence.contrastSummary);
  if (!taskId || !contrastSummary) return null;

  const matching = input.contrasts.filter(
    (contrast) =>
      contrast.taskId === taskId && nonEmpty(contrast.contrastSummary) !== undefined,
  );
  if (matching.length === 0) return null;

  const probeId = nonEmpty(evidence.probeId);
  const patchId = nonEmpty(evidence.patchId);
  if (probeId) {
    const contrastsWithProbe = matching.filter((contrast) => contrast.probeId !== undefined);
    if (
      contrastsWithProbe.length > 0 &&
      !contrastsWithProbe.some((contrast) => contrast.probeId === probeId)
    ) {
      return null;
    }
  }
  if (patchId) {
    const contrastsWithPatch = matching.filter(
      (contrast) => contrast.patchId !== undefined || (contrast.patchIds?.length ?? 0) > 0,
    );
    if (
      contrastsWithPatch.length > 0 &&
      !contrastsWithPatch.some(
        (contrast) => contrast.patchId === patchId || contrast.patchIds?.includes(patchId),
      )
    ) {
      return null;
    }
  }

  const fallbackUnit =
    matching[0]?.probeId ?? matching[0]?.patchId ?? `contrast-${String(index + 1)}`;
  const id =
    nonEmpty(raw.id) ?? `lesson-${input.task.domain}-${input.task.id}-${fallbackUnit}`;
  if (seenIds.has(id)) return null;

  const domain = nonEmpty(raw.domain) ?? input.task.domain;
  const candidate = {
    ...raw,
    id,
    domain,
    evidence: {
      ...evidence,
      taskId,
      contrastSummary,
      ...(probeId ? { probeId } : {}),
      ...(patchId ? { patchId } : {}),
    },
  };
  const parsed = LessonSchema.safeParse(candidate);
  if (!parsed.success) return null;
  seenIds.add(id);
  return parsed.data;
}

/**
 * Create Vercel AI SDK-backed Proposer, Composer, and Reflector roles using
 * structured outputs.
 */
export function createAiSdkMetaRoles(options: AiSdkMetaRolesOptions): AiSdkMetaRoles {
  if (!options || !options.model) {
    throw new TypeError('createAiSdkMetaRoles requires a model');
  }
  const { model, maxOutputTokens } = options;

  const proposer: Proposer = {
    async propose(input) {
      const count = Number.isFinite(input.count) ? Math.max(0, Math.floor(input.count)) : 0;
      if (count === 0) return [];

      const raw = await generateStructured<unknown>({
        model,
        system: PROPOSER_SYSTEM_PROMPT,
        prompt: buildProposerPrompt(input),
        schema: ProposerResponseSchema,
        name: 'harness_proposer_response',
        maxOutputTokens,
      });
      return extractPatches(raw).slice(0, count);
    },
  };

  const composer: Composer = {
    async compose(input) {
      const raw = await generateStructured<Record<string, unknown>>({
        model,
        system: COMPOSER_SYSTEM_PROMPT,
        prompt: buildComposerPrompt(input),
        schema: ComposerResponseSchema,
        name: 'harness_composer_response',
        maxOutputTokens,
      });

      const rationale = typeof raw.rationale === 'string' ? raw.rationale : '';
      const rawMergedPatch = raw.mergedPatch ?? raw.patch ?? null;
      const mergedPatch =
        rawMergedPatch && typeof rawMergedPatch === 'object'
          ? HarnessPatchSchema.parse(rawMergedPatch)
          : undefined;
      const rawHarness = raw.harness ?? raw.composedHarness ?? null;
      const decision = raw.decision
        ? CompositionDecisionSchema.parse(raw.decision)
        : mergedPatch || rawHarness
          ? 'adopt'
          : 'keep_baseline';
      const contrasts = Array.isArray(raw.contrasts)
        ? raw.contrasts.map((contrast) => BehavioralContrastSchema.parse(contrast))
        : undefined;

      let selectedPatchIds = Array.isArray(raw.selectedPatchIds)
        ? raw.selectedPatchIds.filter((id): id is string => typeof id === 'string')
        : undefined;
      if (!selectedPatchIds && mergedPatch) selectedPatchIds = [mergedPatch.id];

      if (decision === 'keep_baseline') {
        return {
          decision: 'keep_baseline',
          harness: null,
          rationale: rationale.length > 0 ? rationale : 'Keeping baseline harness.',
          selectedPatchIds: selectedPatchIds ?? [],
          ...(contrasts ? { contrasts } : {}),
        } as CompositionResult;
      }

      let harness: HarnessSurface | null = null;
      if (rawHarness && typeof rawHarness === 'object') {
        harness = HarnessSurfaceSchema.parse(rawHarness);
      } else if (mergedPatch) {
        harness = applyPatch(input.baseHarness, mergedPatch);
      } else {
        const bestProbe = pickBestProbe(input.probes);
        if (bestProbe && isImprovedTrajectory(input.referenceTrajectory, bestProbe.trajectory)) {
          harness = bestProbe.harness;
        }
      }

      if (!harness) {
        return {
          decision: 'keep_baseline',
          harness: null,
          rationale:
            rationale.length > 0
              ? rationale
              : 'Composer could not derive an improved harness; keeping baseline.',
          selectedPatchIds: [],
          ...(contrasts ? { contrasts } : {}),
        } as CompositionResult;
      }

      return {
        decision: 'adopt',
        harness,
        rationale,
        selectedPatchIds,
        ...(mergedPatch ? { mergedPatch } : {}),
        ...(contrasts ? { contrasts } : {}),
      } as CompositionResult;
    },
  };

  const reflector: Reflector = {
    async reflect(input) {
      if (!input.adopted || input.contrasts.length === 0) return [];

      const raw = await generateStructured<unknown>({
        model,
        system: REFLECTOR_SYSTEM_PROMPT,
        prompt: buildReflectorPrompt(input),
        schema: ReflectorResponseSchema,
        name: 'harness_reflector_response',
        maxOutputTokens,
      });

      let rawLessons: RawReflectedLesson[] = [];
      if (Array.isArray(raw)) {
        rawLessons = raw.map((lesson) => RawReflectedLessonSchema.parse(lesson));
      } else if (raw && typeof raw === 'object') {
        const record = raw as Record<string, unknown>;
        if (Array.isArray(record.lessons)) {
          rawLessons = record.lessons.map((lesson) => RawReflectedLessonSchema.parse(lesson));
        }
      }

      const seenIds = new Set(input.existingLessons.map((lesson) => lesson.id));
      const lessons: Lesson[] = [];
      rawLessons.forEach((rawLesson, index) => {
        const lesson = gateReflectedLesson(rawLesson, input, index, seenIds);
        if (lesson) lessons.push(lesson);
      });
      return lessons;
    },
  };

  return { proposer, composer, reflector };
}
