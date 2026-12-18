import {
  HarnessPatchSchema,
  type BehavioralContrast,
  type CompositionResult,
  type HarnessPatch,
  type HarnessSurface,
  type Lesson,
  type PatchOp,
  type ProposalScope,
} from './schemas';
import { diffHarness } from './patch';
import { ProposeProbeComposeEngine, isImprovedTrajectory } from './engine';
import type {
  AgentExecutor,
  Composer,
  EngineEvent,
  ImprovementStore,
  OptimizationResult,
  OptimizeMode,
  ProbeRecord,
  Proposer,
  Reflector,
  TaskInput,
  Trajectory,
  TrajectoryStep,
} from './types';

const STOPWORDS = new Set([
  'the',
  'and',
  'for',
  'with',
  'that',
  'this',
  'from',
  'have',
  'into',
  'your',
  'you',
  'are',
  'was',
  'were',
  'will',
  'should',
  'must',
  'can',
  'before',
  'after',
  'when',
  'handle',
  'request',
  'task',
  'please',
  'about',
  'then',
  'than',
  'them',
  'they',
  'their',
  'our',
  'not',
  'but',
  'all',
  'any',
  'its',
  'has',
  'had',
  'been',
]);

type DeterministicEvaluation = {
  score: number;
  success: boolean;
  matchedKeywords: string[];
  matchingTools: string[];
};

function extractTaskKeywords(task: TaskInput): string[] {
  const prompt = typeof task.prompt === 'string' ? task.prompt : '';
  const domain = typeof task.domain === 'string' ? task.domain : '';
  const promptTokens = prompt
    .toLowerCase()
    .split(/[^a-z0-9]+/)
    .filter((token) => token.length >= 3 && !STOPWORDS.has(token));
  const domainTokens = domain.toLowerCase().split(/[^a-z0-9]+/).filter((token) => token.length > 0);
  const keywords: string[] = [];
  const seen = new Set<string>();
  for (const token of [...promptTokens, ...domainTokens]) {
    if (token.length > 0 && !seen.has(token)) {
      seen.add(token);
      keywords.push(token);
    }
  }
  return keywords;
}

function includesKeyword(text: string, keywords: readonly string[]): boolean {
  const lower = text.toLowerCase();
  return keywords.some((keyword) => lower.includes(keyword));
}

function evaluateHarness(harness: HarnessSurface, task: TaskInput): DeterministicEvaluation {
  const keywords = extractTaskKeywords(task);
  const matchedKeywords = new Set<string>();
  const recordMatches = (text: string): void => {
    const lower = text.toLowerCase();
    for (const keyword of keywords) {
      if (lower.includes(keyword)) matchedKeywords.add(keyword);
    }
  };

  let score = 0.3;

  if (includesKeyword(harness.instructions, keywords)) {
    score += 0.15;
    recordMatches(harness.instructions);
  }

  let guardrailHits = 0;
  for (const guardrail of harness.guardrails) {
    if (guardrailHits >= 3) break;
    const matches =
      includesKeyword(guardrail, keywords) ||
      /\b(verify|confirm|check|evidence|policy)\b/i.test(guardrail);
    if (matches) {
      score += 0.05;
      guardrailHits += 1;
      recordMatches(guardrail);
    }
  }

  let toolHits = 0;
  const matchingTools: string[] = [];
  const toolEntries = Object.entries(harness.toolGuidance).sort(([left], [right]) =>
    left.localeCompare(right),
  );
  for (const [tool, guidance] of toolEntries) {
    if (toolHits >= 2) break;
    const combined = `${tool} ${guidance}`;
    if (includesKeyword(combined, keywords) || /verify|lookup|confirm/i.test(guidance)) {
      score += 0.05;
      toolHits += 1;
      matchingTools.push(tool);
      recordMatches(combined);
    }
  }

  let skillHits = 0;
  for (const skill of harness.skills) {
    if (skillHits >= 2) break;
    const text = [
      skill.name,
      skill.description ?? '',
      skill.content ?? '',
      skill.instructions ?? '',
      ...(skill.tags ?? []),
    ].join(' ');
    if (includesKeyword(text, keywords)) {
      score += 0.08;
      skillHits += 1;
      recordMatches(text);
    }
  }

  let memoryHits = 0;
  for (const entry of harness.memory) {
    if (memoryHits >= 2) break;
    const text = [entry.content, ...(entry.tags ?? [])].join(' ');
    if (includesKeyword(text, keywords)) {
      score += 0.04;
      memoryHits += 1;
      recordMatches(text);
    }
  }

  const rounded = Math.round(Math.max(0, Math.min(1, score)) * 100) / 100;
  return {
    score: rounded,
    success: rounded >= 0.5,
    matchedKeywords: [...matchedKeywords].sort(),
    matchingTools,
  };
}

/** Create a credential-free, deterministic mock agent executor. */
export function createDeterministicExecutor(): AgentExecutor {
  return async (task, context) => {
    const harness = context.harness;
    const evaluation = evaluateHarness(harness, task);
    const steps: TrajectoryStep[] = [];

    steps.push({
      index: steps.length,
      role: 'system',
      content: `Harness ${harness.version}: ${harness.instructions}`,
    });
    steps.push({
      index: steps.length,
      role: 'user',
      content: task.prompt,
    });

    for (const tool of evaluation.matchingTools) {
      const guidance = harness.toolGuidance[tool] ?? '';
      steps.push({
        index: steps.length,
        role: 'tool',
        content: `Called ${tool}: ${guidance}`,
        toolCalls: [{ tool, arguments: { taskId: task.id }, result: 'ok' }],
        observation: 'ok',
      });
    }

    const output = evaluation.success
      ? `Completed ${task.domain} task ${task.id} (score ${evaluation.score.toFixed(2)}).`
      : `Partially completed ${task.domain} task ${task.id} (score ${evaluation.score.toFixed(2)}).`;
    steps.push({
      index: steps.length,
      role: 'assistant',
      content: output,
    });

    return {
      taskId: task.id,
      steps,
      output,
      success: evaluation.success,
      score: evaluation.score,
      metadata: {
        matchedKeywords: evaluation.matchedKeywords,
        matchingTools: evaluation.matchingTools,
        harnessVersion: harness.version,
        phase: context.phase,
      },
    };
  };
}

type PatchTemplateContext = {
  task: TaskInput;
  domain: string;
  keyword: string;
  slug: string;
  iteration: number;
  variant: number;
  variantSuffix: string;
};

type PatchTemplate = {
  hypothesis: string;
  ops: (context: PatchTemplateContext) => PatchOp[];
};

const INVARIANT_TEMPLATES: PatchTemplate[] = [
  {
    hypothesis: 'Explicit task-aligned instructions and a verification guardrail improve grounding.',
    ops: ({ domain, keyword, task, variantSuffix }) => [
      {
        op: 'replace_instructions',
        instructions: `You are a careful ${domain} specialist. Follow this task closely: ${task.prompt} Verify important ${keyword} details before acting.`,
      },
      {
        op: 'add_guardrail',
        guardrail: `Verify ${keyword} details before taking any irreversible action${variantSuffix}.`,
      },
    ],
  },
  {
    hypothesis: 'A confirmation guardrail plus tool guidance reduces unsupported actions.',
    ops: ({ domain, keyword, slug, variantSuffix }) => [
      {
        op: 'add_guardrail',
        guardrail: `Confirm ${keyword} facts with the user or evidence before proceeding${variantSuffix}.`,
      },
      {
        op: 'set_tool_guidance',
        tool: `lookup_${slug}`,
        guidance: `Use lookup_${slug} to verify ${keyword} information for ${domain} tasks.`,
      },
    ],
  },
  {
    hypothesis: 'A reusable playbook skill with a policy check improves consistency.',
    ops: ({ domain, keyword, slug, variant, variantSuffix }) => [
      {
        op: 'upsert_skill',
        skill: {
          name: `${domain}-${slug}-playbook-${variant}`,
          description: `Checklist for ${domain} tasks involving ${keyword}.`,
          content: `For ${keyword} in ${domain}, gather evidence, verify constraints, then respond clearly${variantSuffix}.`,
          tags: [domain, slug],
        },
      },
      {
        op: 'add_guardrail',
        guardrail: `Check ${domain} policy and ${keyword} constraints before responding${variantSuffix}.`,
      },
    ],
  },
];

const DOMAIN_TEMPLATES: PatchTemplate[] = [
  {
    hypothesis: 'Domain skill and memory recall strengthen domain-specific answers.',
    ops: ({ domain, keyword, slug, iteration, variant, variantSuffix }) => [
      {
        op: 'upsert_skill',
        skill: {
          name: `${domain}-${slug}-domain-skill-${variant}`,
          description: `Domain guidance for ${domain} work about ${keyword}.`,
          content: `When handling ${keyword} for ${domain}, apply domain evidence and verify constraints${variantSuffix}.`,
          tags: [domain, slug],
        },
      },
      {
        op: 'add_memory',
        memory: {
          id: `memory-${domain}-${slug}-i${iteration}-v${variant}`,
          content: `Domain memory: ${domain} work involving ${keyword} requires explicit verification.`,
          tags: [domain, slug],
        },
      },
    ],
  },
  {
    hypothesis: 'A domain memory note and tool guidance improve verification.',
    ops: ({ domain, keyword, slug, iteration, variant, variantSuffix }) => [
      {
        op: 'add_memory',
        memory: {
          id: `memory-${domain}-${slug}-tool-i${iteration}-v${variant}`,
          content: `Remember ${domain} context for ${keyword} cases and confirm details before responding${variantSuffix}.`,
          tags: [domain, slug],
        },
      },
      {
        op: 'set_tool_guidance',
        tool: `lookup_${slug}`,
        guidance: `Use lookup_${slug} to confirm ${keyword} details in ${domain}.`,
      },
    ],
  },
  {
    hypothesis: 'Domain tool guidance plus a policy guardrail reduces mistakes.',
    ops: ({ domain, keyword, slug, variantSuffix }) => [
      {
        op: 'set_tool_guidance',
        tool: `lookup_${slug}`,
        guidance: `Use lookup_${slug} to confirm ${keyword} facts and constraints in ${domain}.`,
      },
      {
        op: 'add_guardrail',
        guardrail: `Confirm ${keyword} details match ${domain} policy before responding${variantSuffix}.`,
      },
    ],
  },
];

const TEMPLATES: Record<ProposalScope, PatchTemplate[]> = {
  invariant: INVARIANT_TEMPLATES,
  domain: DOMAIN_TEMPLATES,
};

/** Create a deterministic proposer that emits scoped, budget-aware patches. */
export function createDeterministicProposer(): Proposer {
  return {
    async propose(input) {
      const task = input.task;
      const keywords = extractTaskKeywords(task);
      const keyword = keywords[0] ?? String(task.domain || 'task').toLowerCase();
      const slug =
        keyword
          .replace(/[^a-z0-9]+/gi, '_')
          .replace(/^_+|_+$/g, '')
          .toLowerCase() || 'task';
      const count = Number.isFinite(input.count) ? Math.max(0, Math.floor(input.count)) : 0;
      const iteration = Number.isFinite(input.iteration)
        ? Math.max(1, Math.floor(input.iteration))
        : 1;
      const templates = TEMPLATES[input.scope];
      const patches: HarnessPatch[] = [];

      for (let index = 0; index < count; index += 1) {
        const position = iteration - 1 + index;
        const templateIndex = position % templates.length;
        const variant = Math.floor(position / templates.length) + 1;
        const template = templates[templateIndex];
        if (!template) continue;
        const variantSuffix = variant > 1 ? ` (variant ${variant})` : '';
        const context: PatchTemplateContext = {
          task,
          domain: String(task.domain),
          keyword,
          slug,
          iteration,
          variant,
          variantSuffix,
        };
        patches.push(
          HarnessPatchSchema.parse({
            id: `patch-${input.scope}-i${iteration}-p${String(index + 1).padStart(2, '0')}-v${variant}`,
            scope: input.scope,
            hypothesis: `${template.hypothesis} [${keyword}]`,
            ops: template.ops(context),
          }),
        );
      }
      return patches;
    },
  };
}

function trajectoryStepCount(trajectory: Trajectory): number {
  return Array.isArray(trajectory.steps) ? trajectory.steps.length : 0;
}

function formatScore(value: number): string {
  return Number.isFinite(value) ? value.toFixed(2) : String(value);
}

function roundScore(value: number): number {
  if (!Number.isFinite(value)) return value;
  return Math.round(value * 1_000_000) / 1_000_000;
}

function isBetterProbe(candidate: ProbeRecord, current: ProbeRecord): boolean {
  if (candidate.trajectory.score !== current.trajectory.score) {
    return candidate.trajectory.score > current.trajectory.score;
  }
  if (candidate.trajectory.success !== current.trajectory.success) {
    return candidate.trajectory.success;
  }
  return trajectoryStepCount(candidate.trajectory) < trajectoryStepCount(current.trajectory);
}

function keepBaselineComposition(rationale: string): CompositionResult {
  return {
    decision: 'keep_baseline',
    harness: null,
    rationale,
    selectedPatchIds: [],
  };
}

/** Create a deterministic composer that adopts the best improving probe or keeps baseline. */
export function createDeterministicComposer(): Composer {
  return {
    async compose(input) {
      if (input.probes.length === 0) {
        return keepBaselineComposition('No probe candidates were available; keeping baseline.');
      }

      let bestProbe: ProbeRecord | undefined;
      let bestIndex = -1;
      for (let index = 0; index < input.probes.length; index += 1) {
        const probe = input.probes[index];
        if (!probe) continue;
        if (!bestProbe || isBetterProbe(probe, bestProbe)) {
          bestProbe = probe;
          bestIndex = index;
        }
      }
      if (!bestProbe) {
        return keepBaselineComposition('No valid probe candidates were found; keeping baseline.');
      }

      const referenceScore = input.referenceTrajectory.score;
      if (!isImprovedTrajectory(input.referenceTrajectory, bestProbe.trajectory)) {
        return keepBaselineComposition(
          `Best probe ${bestProbe.patchId} scored ${formatScore(bestProbe.trajectory.score)} versus reference ${formatScore(referenceScore)}; keeping baseline.`,
        );
      }

      const delta = roundScore(bestProbe.trajectory.score - referenceScore);
      return {
        decision: 'adopt',
        harness: bestProbe.harness,
        rationale: `Adopted probe ${bestProbe.patchId} (probe #${bestIndex + 1}): score ${formatScore(referenceScore)} -> ${formatScore(bestProbe.trajectory.score)} (${delta >= 0 ? '+' : ''}${formatScore(delta)}).`,
        selectedPatchIds: [bestProbe.patchId],
      };
    },
  };
}

function pickBestContrast(contrasts: readonly BehavioralContrast[]): BehavioralContrast | undefined {
  let best: BehavioralContrast | undefined;
  for (const contrast of contrasts) {
    if (!best || contrast.probeScore > best.probeScore) best = contrast;
  }
  return best;
}

/** Create a deterministic reflector that emits evidence-backed lessons for adopted changes. */
export function createDeterministicReflector(): Reflector {
  return {
    async reflect(input) {
      if (!input.adopted) return [];

      const allPatches = new Map<string, HarnessPatch>();
      for (const iteration of input.iterations) {
        for (const patch of iteration.patches) allPatches.set(patch.id, patch);
      }
      for (const probe of input.probes) {
        if (probe.patch) allPatches.set(probe.patch.id, probe.patch);
      }

      const adoptedPatchIds = new Set<string>();
      for (const iteration of input.iterations) {
        if (iteration.composition.decision !== 'adopt') continue;
        if (
          iteration.composition.selectedPatchIds &&
          iteration.composition.selectedPatchIds.length > 0
        ) {
          for (const patchId of iteration.composition.selectedPatchIds) adoptedPatchIds.add(patchId);
        } else if (iteration.adopted) {
          let bestProbe: ProbeRecord | undefined;
          for (const probe of iteration.probes) {
            if (!bestProbe || isBetterProbe(probe, bestProbe)) bestProbe = probe;
          }
          if (bestProbe) adoptedPatchIds.add(bestProbe.patchId);
        }
      }

      const improved = input.contrasts.filter(
        (contrast) => contrast.improved && contrast.contrastSummary.trim().length > 0,
      );
      let selected = improved.filter((contrast) => {
        if (adoptedPatchIds.size === 0) return true;
        return contrast.patchId != null && adoptedPatchIds.has(contrast.patchId);
      });
      if (selected.length === 0) {
        const best = pickBestContrast(improved);
        selected = best ? [best] : [];
      }

      const lessons: Lesson[] = [];
      const seenIds = new Set<string>();
      selected.forEach((contrast, index) => {
        const probe =
          input.probes.find((candidate) => candidate.id === contrast.probeId) ??
          input.probes.find((candidate) => candidate.patchId === contrast.patchId);
        const patchId = probe?.patchId ?? contrast.patchId;
        const patch = patchId ? allPatches.get(patchId) : undefined;
        const scope: ProposalScope = patch?.scope ?? probe?.scope ?? contrast.scope ?? 'domain';
        const hypothesis =
          patch?.hypothesis ?? `Probe ${patchId ?? 'candidate'} improved task behavior.`;
        const unit = probe?.id ?? patchId ?? `contrast-${index + 1}`;
        const id = `lesson-${input.task.domain}-${input.task.id}-${unit}`;
        if (seenIds.has(id)) return;
        seenIds.add(id);

        const summary = `For ${input.task.domain} task ${input.task.id}, ${hypothesis} Score improved from ${formatScore(contrast.referenceScore)} to ${formatScore(contrast.probeScore)}.`;
        lessons.push({
          id,
          domain: input.task.domain,
          scope,
          patchId,
          hypothesis,
          summary,
          evidence: {
            taskId: input.task.id,
            contrastSummary: contrast.contrastSummary.trim(),
            referenceScore: contrast.referenceScore,
            probeScore: contrast.probeScore,
            probeId: probe?.id,
            patchId,
          },
          tags: [input.task.domain, scope],
        });
      });

      return lessons;
    },
  };
}

function hasLessonEvidence(lesson: Lesson): boolean {
  const evidence = lesson?.evidence;
  if (!evidence) return false;
  const taskId = typeof evidence.taskId === 'string' ? evidence.taskId.trim() : '';
  const contrastSummary =
    typeof evidence.contrastSummary === 'string' ? evidence.contrastSummary.trim() : '';
  return taskId.length > 0 && contrastSummary.length > 0;
}

function createInMemoryStore(): ImprovementStore {
  const lessonsByDomain = new Map<string, Lesson[]>();
  const harnessesByDomain = new Map<string, HarnessSurface>();

  return {
    async getLessons(domain, limit) {
      const all = lessonsByDomain.get(domain) ?? [];
      if (limit === undefined) return [...all];
      if (!Number.isFinite(limit) || limit <= 0) return [];
      return all.slice(-Math.floor(limit));
    },
    async saveLessons(lessons) {
      for (const lesson of lessons) {
        if (!lesson || !hasLessonEvidence(lesson)) continue;
        const list = lessonsByDomain.get(lesson.domain) ?? [];
        if (!list.some((existing) => existing.id === lesson.id)) {
          list.push(lesson);
        }
        lessonsByDomain.set(lesson.domain, list);
      }
    },
    async saveAdoptedHarness(domain, _taskId, harness) {
      harnessesByDomain.set(domain, harness);
    },
    async getLatestHarness(domain) {
      return harnessesByDomain.get(domain) ?? null;
    },
  };
}

function formatDelta(value: number): string {
  const sign = value > 0 ? '+' : '';
  return `${sign}${formatScore(value)}`;
}

function formatEvent(event: EngineEvent): string {
  switch (event.type) {
    case 'configure':
      return `[configure] mode=${event.mode} k=${event.k} concurrency=${event.concurrency} task=${event.task.id} domain=${event.task.domain}`;
    case 'reference':
      return `[reference] harness=${event.harness.version} score=${formatScore(event.trajectory.score)} success=${Boolean(event.trajectory.success)} steps=${trajectoryStepCount(event.trajectory)}`;
    case 'lessons':
      return `[lessons] domain=${event.domain} retrieved=${event.lessons.length}`;
    case 'propose':
      return `[propose] iteration=${event.iteration} scope=${event.scope} patches=${event.patches.length} ids=${event.patches.map((patch) => patch.id).join(',') || 'none'}`;
    case 'probe':
      return `[probe] iteration=${event.iteration} patch=${event.probe.patchId} score=${formatScore(event.contrast.probeScore)} delta=${formatDelta(event.contrast.scoreDelta)} improved=${event.contrast.improved}`;
    case 'compose':
      return `[compose] iteration=${event.iteration} decision=${event.composition.decision} adopted=${event.adopted} harness=${event.harness.version} selected=${(event.composition.selectedPatchIds ?? []).join(',') || 'none'} rationale="${event.composition.rationale}"`;
    case 'reflect':
      return `[reflect] adopted=${event.adopted} rawLessons=${event.rawLessonCount} evidenceGatedLessons=${event.lessons.length}`;
    case 'persist':
      return `[persist] adopted=${event.adopted} harnessSaved=${event.harnessSaved} lessonsSaved=${event.lessonsSaved}`;
    case 'budget_exceeded':
      return `[budget_exceeded] inputTokens=${event.usage.inputTokens} outputTokens=${event.usage.outputTokens} totalTokens=${event.usage.totalTokens} estimatedCostUsd=${event.usage.estimatedCostUsd} budget=${JSON.stringify(event.budget)}`;
    default: {
      const exhaustive: never = event;
      return String(exhaustive);
    }
  }
}

export type DeterministicDemoOptions = {
  log?: (line: string) => void;
  mode?: OptimizeMode;
  k?: number;
  concurrency?: number;
};

/**
 * Run the credential-free deterministic mock pipeline and print a complete
 * Propose -> Probe -> Compose -> Reflect trace. No network or API keys needed.
 */
export async function runDeterministicDemo(
  options: DeterministicDemoOptions = {},
): Promise<OptimizationResult> {
  const log = options.log ?? ((line: string) => console.log(line));
  const mode = options.mode ?? 'sequential';
  const k = options.k ?? 2;
  const concurrency = options.concurrency ?? 2;

  const task: TaskInput = {
    id: 'demo-refund-001',
    domain: 'support',
    prompt: 'Handle a refund request for an order marked as delivered.',
    successCriteria: ['Verify order status', 'Apply the refund policy', 'Respond clearly'],
  };

  const baseHarness: HarnessSurface = {
    version: '1.0.0',
    instructions: 'You are a helpful assistant.',
    guardrails: [],
    toolGuidance: {},
    skills: [],
    memory: [],
  };

  const engine = new ProposeProbeComposeEngine({
    executor: createDeterministicExecutor(),
    proposer: createDeterministicProposer(),
    composer: createDeterministicComposer(),
    reflector: createDeterministicReflector(),
    store: createInMemoryStore(),
  });

  log('=== harness2-ts deterministic demo ===');
  const result = await engine.optimizeTask(task, baseHarness, {
    mode,
    k,
    concurrency,
    onEvent: (event) => {
      log(formatEvent(event));
      if (event.type === 'reflect') {
        for (const lesson of event.lessons) {
          log(`  - lesson ${lesson.id}: ${lesson.evidence.contrastSummary}`);
        }
      }
    },
  });

  log(
    `=== final: decision=${result.decision} adopted=${result.adopted} baseline=${result.baselineHarness.version} final=${result.finalHarness.version} probes=${result.probes.length} lessons=${result.lessons.length} ===`,
  );
  log(diffHarness(result.baselineHarness, result.finalHarness));
  return result;
}
