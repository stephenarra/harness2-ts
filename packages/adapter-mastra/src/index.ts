import { mkdir, writeFile } from 'node:fs/promises';
import path from 'node:path';
import type {
  AgentExecutor,
  ExecutionContext,
  HarnessSurface,
  MemoryEntry,
  Skill,
  TaskInput,
  ToolCallRecord,
  Trajectory,
  TrajectoryStep,
} from '@harness2-ts/core';

/** Structural Mastra Agent interface (compatible with `Agent.generate()`). */
export interface MastraAgent {
  generate(prompt: string, options?: Record<string, unknown>): PromiseLike<any> | any;
  [key: string]: unknown;
}

/** Structural workspace config passed to Mastra agents when skills are written. */
export type MastraWorkspaceConfig = {
  dir: string;
  skillsDir: string;
};

export type CreateMastraAgentConfig = {
  /** Compiled harness instructions (instructions, guardrails, skills, memory). */
  instructions: string;
  /** Alias of instructions for callers that expect a system prompt field. */
  system: string;
  harness: HarnessSurface;
  guardrails: string[];
  skills: Skill[];
  memory: MemoryEntry[];
  task: TaskInput;
  context: ExecutionContext;
  executionContext: ExecutionContext;
  model?: unknown;
  tools?: unknown;
  workspace?: MastraWorkspaceConfig;
  skillsDir?: string;
  [key: string]: unknown;
};

export type CreateMastraAgent = (
  config: CreateMastraAgentConfig,
) => MastraAgent | Promise<MastraAgent>;

export type MastraSkillWriter = (
  skills: readonly Skill[],
  details: {
    skillsDir: string;
    harness: HarnessSurface;
    task: TaskInput;
    context: ExecutionContext;
  },
) => void | Promise<void>;

export type WriteSkillsTarget =
  | boolean
  | string
  | {
      dir?: string;
      path?: string;
      workspaceDir?: string;
      workspacePath?: string;
      skillsDir?: string;
    }
  | MastraSkillWriter;

export type CreateMastraExecutorOptions = {
  createAgent: CreateMastraAgent;
  /**
   * Writes `HarnessSurface.skills` into a workspace skill directory.
   * A string is treated as a workspace root (skills go to `<root>/skills`);
   * pass `skillsDir` directly to control the exact skill directory.
   */
  writeSkillsToWorkspace?: WriteSkillsTarget;
  /** Workspace root; skills are written to `<workspaceDir>/skills`. */
  workspaceDir?: string;
  /** Alias for `workspaceDir`. */
  workspacePath?: string;
  /** Alias for `workspaceDir`. */
  workspaceRoot?: string;
  /** Exact directory where skill folders are written. */
  skillsDir?: string;
  /** Optional workspace descriptor (`string` or `{ dir, skillsDir }`). */
  workspace?: string | { dir?: string; path?: string; skillsDir?: string };
  /** Optional tools passed through to the agent factory. */
  tools?: unknown;
  /** Default model passed through to the agent factory. */
  model?: unknown;
  /** Extra options passed to agent.generate(). */
  generateOptions?:
    | Record<string, unknown>
    | ((context: ExecutionContext) => Record<string, unknown> | Promise<Record<string, unknown>>);
  /** Optional custom scoring function for the resulting trajectory. */
  score?: (trajectory: Trajectory, context: ExecutionContext) => number | Promise<number>;
  /** Optional custom success predicate for the resulting trajectory. */
  isSuccess?: (trajectory: Trajectory, context: ExecutionContext) => boolean | Promise<boolean>;
};

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function normalizeText(value: string | undefined): string {
  return typeof value === 'string' ? value.trim() : '';
}

function formatSkill(skill: Skill): string {
  const lines: string[] = [`### ${skill.name}`];
  const description = normalizeText(skill.description);
  if (description.length > 0) lines.push(description);
  const instructions = normalizeText(skill.instructions);
  if (instructions.length > 0) lines.push(instructions);
  const content = normalizeText(skill.content);
  if (content.length > 0) lines.push(content);
  const tags = (skill.tags ?? []).map((tag) => tag.trim()).filter((tag) => tag.length > 0);
  if (tags.length > 0) lines.push(`Tags: ${tags.join(', ')}`);
  return lines.join('\n');
}

function formatMemoryEntry(entry: MemoryEntry): string {
  const content = normalizeText(entry.content);
  const tags = (entry.tags ?? []).map((tag) => tag.trim()).filter((tag) => tag.length > 0);
  const suffix = tags.length > 0 ? ` (tags: ${tags.join(', ')})` : '';
  return `- ${content}${suffix}`;
}

/** Compile a HarnessSurface into a structured instructions/system prompt. */
export function compileHarnessInstructions(harness: HarnessSurface): string {
  const sections: string[] = [];
  const instructions = normalizeText(harness.instructions);
  sections.push(
    ['# Instructions', instructions.length > 0 ? instructions : 'Follow the task carefully.'].join(
      '\n\n',
    ),
  );

  const guardrails = (harness.guardrails ?? [])
    .map((guardrail) => guardrail.trim())
    .filter((guardrail) => guardrail.length > 0);
  if (guardrails.length > 0) {
    sections.push(['# Guardrails', ...guardrails.map((guardrail) => `- ${guardrail}`)].join('\n'));
  }

  const skills = harness.skills ?? [];
  if (skills.length > 0) {
    sections.push(['# Skills', ...skills.map((skill) => formatSkill(skill))].join('\n\n'));
  }

  const memory = harness.memory ?? [];
  if (memory.length > 0) {
    sections.push(['# Memory', ...memory.map((entry) => formatMemoryEntry(entry))].join('\n'));
  }

  return sections.join('\n\n').trim();
}

export function sanitizeSkillDirectoryName(name: string): string {
  const sanitized = name
    .trim()
    .replace(/[^a-zA-Z0-9._-]+/g, '-')
    .replace(/^[.-]+|[.-]+$/g, '')
    .replace(/\.{2,}/g, '.');
  if (sanitized.length === 0 || sanitized === '.' || sanitized === '..') return 'skill';
  return sanitized;
}

function renderSkillMarkdown(skill: Skill): string {
  const description = normalizeText(skill.description);
  const tags = (skill.tags ?? []).map((tag) => tag.trim()).filter((tag) => tag.length > 0);
  const frontmatter = [
    '---',
    `name: ${JSON.stringify(skill.name)}`,
    `description: ${JSON.stringify(description)}`,
    ...(tags.length > 0 ? [`tags: ${JSON.stringify(tags)}`] : []),
    '---',
  ].join('\n');

  const bodyParts = [normalizeText(skill.instructions), normalizeText(skill.content)].filter(
    (part) => part.length > 0,
  );
  return `${frontmatter}\n\n${bodyParts.join('\n\n')}\n`;
}

/**
 * Write skills as standard workspace skill folders:
 * `<skillsDir>/<skill-name>/SKILL.md`.
 */
export async function writeHarnessSkillsToDirectory(
  skills: readonly Skill[],
  skillsDir: string,
): Promise<string[]> {
  const written: string[] = [];
  await mkdir(skillsDir, { recursive: true });
  for (const skill of skills) {
    if (!skill || typeof skill.name !== 'string') continue;
    const folderName = sanitizeSkillDirectoryName(skill.name);
    const skillDir = path.join(skillsDir, folderName);
    await mkdir(skillDir, { recursive: true });
    const filePath = path.join(skillDir, 'SKILL.md');
    await writeFile(filePath, renderSkillMarkdown(skill), 'utf8');
    written.push(filePath);
  }
  return written;
}

function resolveSkillsTarget(options: CreateMastraExecutorOptions): {
  target: WriteSkillsTarget | undefined;
  workspaceRoot: string | undefined;
  skillsDir: string | undefined;
} {
  const target = options.writeSkillsToWorkspace;
  const workspaceObject =
    typeof options.workspace === 'object' && options.workspace !== null
      ? options.workspace
      : undefined;
  const workspaceString = typeof options.workspace === 'string' ? options.workspace : undefined;

  const workspaceRoot =
    options.workspaceDir ??
    options.workspacePath ??
    options.workspaceRoot ??
    workspaceString ??
    workspaceObject?.dir ??
    workspaceObject?.path ??
    (typeof target === 'string' ? target : undefined) ??
    (typeof target === 'object' && target !== null && typeof target !== 'function'
      ? target.workspaceDir ?? target.workspacePath ?? target.dir ?? target.path
      : undefined);

  let skillsDir =
    options.skillsDir ??
    workspaceObject?.skillsDir ??
    (typeof target === 'object' &&
    target !== null &&
    typeof target !== 'function' &&
    !Array.isArray(target)
      ? target.skillsDir
      : undefined);

  const enabled =
    target === false
      ? false
      : target !== undefined ||
        Boolean(
          options.skillsDir ??
            options.workspaceDir ??
            options.workspacePath ??
            options.workspaceRoot ??
            options.workspace,
        );

  if (enabled && !skillsDir) {
    if (workspaceRoot) {
      skillsDir = path.join(workspaceRoot, 'skills');
    } else {
      skillsDir = path.resolve(process.cwd(), '.mastra', 'skills');
    }
  }

  if (!enabled) skillsDir = undefined;
  return { target, workspaceRoot, skillsDir };
}

async function applySkillsToWorkspace(
  options: CreateMastraExecutorOptions,
  context: ExecutionContext,
): Promise<MastraWorkspaceConfig | undefined> {
  const { target, workspaceRoot, skillsDir } = resolveSkillsTarget(options);
  if (!skillsDir) return undefined;

  const skills = context.harness.skills ?? [];
  if (typeof target === 'function') {
    await target(skills, {
      skillsDir,
      harness: context.harness,
      task: context.task,
      context,
    });
  } else if (skills.length > 0) {
    await writeHarnessSkillsToDirectory(skills, skillsDir);
  }

  return {
    dir: workspaceRoot ?? path.dirname(skillsDir),
    skillsDir,
  };
}

function safeGet<T>(getter: () => T): T | undefined {
  try {
    return getter();
  } catch {
    return undefined;
  }
}

function normalizeArguments(raw: unknown): Record<string, unknown> {
  if (isRecord(raw)) return raw;
  if (typeof raw === 'string') {
    try {
      const parsed = JSON.parse(raw) as unknown;
      if (isRecord(parsed)) return parsed;
    } catch {
      // Fall through.
    }
    return { value: raw };
  }
  if (raw === undefined) return {};
  return { value: raw };
}

function errorMessage(error: unknown): string {
  if (error instanceof Error) return error.message;
  if (typeof error === 'string') return error;
  try {
    return JSON.stringify(error);
  } catch {
    return String(error);
  }
}

function unwrapStep(rawStep: Record<string, unknown>): Record<string, unknown> {
  if (isRecord(rawStep.payload)) {
    return { ...rawStep.payload, ...rawStep };
  }
  return rawStep;
}

function extractText(step: Record<string, unknown>): string {
  if (typeof step.text === 'string') return step.text;
  const content = step.content;
  if (Array.isArray(content)) {
    return content
      .map((part) =>
        isRecord(part) && part.type === 'text' && typeof part.text === 'string' ? part.text : '',
      )
      .filter((text) => text.length > 0)
      .join('');
  }
  if (isRecord(step.response) && typeof step.response.text === 'string') return step.response.text;
  return '';
}

function extractReasoning(step: Record<string, unknown>): string {
  const candidates = [step.reasoningText, step.reasoning];
  for (const value of candidates) {
    if (typeof value === 'string' && value.trim().length > 0) return value.trim();
    if (Array.isArray(value)) {
      const text = value
        .map((part) => {
          if (typeof part === 'string') return part;
          if (isRecord(part)) {
            if (typeof part.text === 'string') return part.text;
            if (typeof part.content === 'string') return part.content;
          }
          return '';
        })
        .filter((part) => part.length > 0)
        .join('\n');
      if (text.length > 0) return text;
    }
  }
  const content = step.content;
  if (Array.isArray(content)) {
    return content
      .map((part) => {
        if (isRecord(part) && part.type === 'reasoning' && typeof part.text === 'string') {
          return part.text;
        }
        return '';
      })
      .filter((part) => part.length > 0)
      .join('\n');
  }
  return '';
}

function collectToolList(
  value: unknown,
  typeFilter?: string,
): Record<string, unknown>[] {
  const result: Record<string, unknown>[] = [];
  if (Array.isArray(value)) {
    for (const item of value) {
      if (isRecord(item)) {
        if (!typeFilter || item.type === typeFilter) result.push(item);
      }
    }
    return result;
  }
  if (isRecord(value) && Array.isArray(value.content)) {
    return collectToolList(value.content, typeFilter);
  }
  return result;
}

function collectToolCalls(step: Record<string, unknown>): Record<string, unknown>[] {
  const direct = collectToolList(step.toolCalls);
  if (direct.length > 0) return direct;
  return collectToolList(step.content, 'tool-call');
}

function collectToolResults(step: Record<string, unknown>): Record<string, unknown>[] {
  const direct = collectToolList(step.toolResults);
  if (direct.length > 0) return direct;
  const contentResults = collectToolList(step.content, 'tool-result');
  const contentErrors = collectToolList(step.content, 'tool-error');
  return [...contentResults, ...contentErrors];
}

function toolCallId(record: Record<string, unknown>): string | undefined {
  const id = record.toolCallId ?? record.callId ?? record.id;
  return typeof id === 'string' ? id : undefined;
}

function toolCallName(record: Record<string, unknown>): string {
  const name = record.toolName ?? record.tool ?? record.name;
  return typeof name === 'string' ? name : String(name ?? 'unknown');
}

function normalizeToolCalls(
  rawCalls: readonly Record<string, unknown>[],
  rawResults: readonly Record<string, unknown>[],
): ToolCallRecord[] {
  const resultById = new Map<string, Record<string, unknown>>();
  for (const result of rawResults) {
    const id = toolCallId(result);
    if (id) resultById.set(id, result);
  }
  const usedResults = new Set<number>();

  return rawCalls.map((call, index) => {
    const callId = toolCallId(call);
    let result = callId ? resultById.get(callId) : undefined;
    if (!result) {
      const sameNameIndex = rawResults.findIndex(
        (candidate, candidateIndex) =>
          !usedResults.has(candidateIndex) && toolCallName(candidate) === toolCallName(call),
      );
      if (sameNameIndex >= 0) result = rawResults[sameNameIndex];
    }
    if (!result && !callId && rawResults.length === rawCalls.length) {
      result = rawResults[index];
    }
    if (result) {
      const resultIndex = rawResults.indexOf(result);
      if (resultIndex >= 0) usedResults.add(resultIndex);
    }

    const argsSource = call.input ?? call.args ?? call.arguments ?? {};
    const record: ToolCallRecord = {
      tool: toolCallName(call),
      arguments: normalizeArguments(argsSource),
    };

    if (result) {
      if (result.error !== undefined) {
        record.error = errorMessage(result.error);
      } else if ('output' in result) {
        record.result = result.output;
      } else if ('result' in result) {
        record.result = result.result;
      } else if ('content' in result) {
        record.result = result.content;
      }
    } else if (call.result !== undefined) {
      record.result = call.result;
    } else if (call.error !== undefined) {
      record.error = errorMessage(call.error);
    }

    return record;
  });
}

function extractFinishReason(
  result: Record<string, unknown>,
  lastStep?: Record<string, unknown>,
): string {
  const raw = result.finishReason ?? lastStep?.finishReason ?? 'unknown';
  if (typeof raw === 'string') return raw;
  if (isRecord(raw)) {
    if (typeof raw.unified === 'string') return raw.unified;
    if (typeof raw.raw === 'string') return raw.raw;
  }
  return raw === undefined || raw === null ? 'unknown' : String(raw);
}

type MastraNormalizeOptions = {
  result: unknown;
  task: TaskInput;
  context: ExecutionContext;
  compiledInstructions: string;
  score?: CreateMastraExecutorOptions['score'];
  isSuccess?: CreateMastraExecutorOptions['isSuccess'];
};

export async function normalizeMastraResultToTrajectory(
  options: MastraNormalizeOptions,
): Promise<Trajectory> {
  const { task, context, compiledInstructions } = options;
  const result: Record<string, unknown> = isRecord(options.result) ? options.result : {};

  const rawStepsSource =
    Array.isArray(result.steps) && result.steps.length > 0 ? result.steps : [result];
  const rawSteps = rawStepsSource.map((step) =>
    unwrapStep(isRecord(step) ? step : {}),
  );

  const steps: TrajectoryStep[] = [
    { index: 0, role: 'system', content: compiledInstructions },
    { index: 1, role: 'user', content: task.prompt },
  ];

  const allToolCalls: ToolCallRecord[] = [];
  const reasoningParts: string[] = [];

  for (const rawStep of rawSteps) {
    const text = extractText(rawStep);
    const reasoning = extractReasoning(rawStep);
    if (reasoning.length > 0) reasoningParts.push(reasoning);

    const toolCalls = normalizeToolCalls(
      collectToolCalls(rawStep),
      collectToolResults(rawStep),
    );
    allToolCalls.push(...toolCalls);

    const step: TrajectoryStep = {
      index: steps.length,
      role: 'assistant',
      content: text,
    };
    if (toolCalls.length > 0) step.toolCalls = toolCalls;
    steps.push(step);
  }

  if (allToolCalls.length === 0) {
    const topLevelCalls = normalizeToolCalls(
      collectToolCalls(result),
      collectToolResults(result),
    );
    if (topLevelCalls.length > 0) {
      allToolCalls.push(...topLevelCalls);
      const lastAssistant = [...steps].reverse().find((step) => step.role === 'assistant');
      if (lastAssistant) lastAssistant.toolCalls = topLevelCalls;
    }
  }

  const lastRawStep = rawSteps[rawSteps.length - 1];
  const text =
    typeof result.text === 'string' && result.text.length > 0
      ? result.text
      : lastRawStep
        ? extractText(lastRawStep)
        : '';

  const finalOutput =
    safeGet(() => result.output) ??
    result.finalOutput ??
    (isRecord(result.response) ? result.response.text : undefined) ??
    text;

  const finishReason = extractFinishReason(result, lastRawStep);
  const usage = result.totalUsage ?? result.usage ?? lastRawStep?.usage ?? null;
  const rawStatus = typeof result.status === 'string' ? result.status : undefined;
  const hasError = result.error !== undefined && result.error !== null;
  const failed =
    finishReason === 'error' ||
    rawStatus === 'error' ||
    rawStatus === 'failed' ||
    hasError;
  const status = rawStatus ?? (failed ? 'error' : 'completed');

  let output = text;
  if (output.length === 0 && finalOutput !== undefined && finalOutput !== null) {
    output = typeof finalOutput === 'string' ? finalOutput : JSON.stringify(finalOutput);
  }

  const metadata: Record<string, unknown> = {
    adapter: 'mastra',
    phase: context.phase,
    ...(context.patch ? { patchId: context.patch.id } : {}),
    ...(context.iteration !== undefined ? { iteration: context.iteration } : {}),
    toolCalls: allToolCalls,
    reasoning: reasoningParts.join('\n\n'),
    text,
    finishReason,
    finalOutput,
    status,
    usage,
  };

  let success = !failed;
  const trajectory: Trajectory = {
    taskId: task.id,
    steps,
    output,
    success,
    score: success ? 1 : 0,
    metadata,
  };

  if (options.isSuccess) {
    success = Boolean(await options.isSuccess(trajectory, context));
    trajectory.success = success;
  }

  if (options.score) {
    trajectory.score = await options.score(trajectory, context);
  } else {
    trajectory.score = success ? 1 : 0;
  }

  return trajectory;
}

/**
 * Create a harness2-ts AgentExecutor backed by Mastra's `Agent.generate()` API.
 * Instructions, guardrails, skills, and memory are injected into the agent
 * factory; skills can also be materialized into a workspace skill directory.
 */
export function createMastraExecutor(options: CreateMastraExecutorOptions): AgentExecutor {
  if (!options || typeof options.createAgent !== 'function') {
    throw new TypeError('createMastraExecutor requires a createAgent function');
  }

  return async (task, context) => {
    const compiledInstructions = compileHarnessInstructions(context.harness);
    const workspace = await applySkillsToWorkspace(options, context);

    const agent = await options.createAgent({
      instructions: compiledInstructions,
      system: compiledInstructions,
      harness: context.harness,
      guardrails: context.harness.guardrails,
      skills: context.harness.skills,
      memory: context.harness.memory,
      task,
      context,
      executionContext: context,
      ...(options.model !== undefined ? { model: options.model } : {}),
      ...(options.tools !== undefined ? { tools: options.tools } : {}),
      ...(workspace ? { workspace, skillsDir: workspace.skillsDir } : {}),
    });

    const extraOptions =
      typeof options.generateOptions === 'function'
        ? await options.generateOptions(context)
        : options.generateOptions;

    const result =
      extraOptions && Object.keys(extraOptions).length > 0
        ? await agent.generate(task.prompt, extraOptions)
        : await agent.generate(task.prompt);

    return normalizeMastraResultToTrajectory({
      result,
      task,
      context,
      compiledInstructions,
      score: options.score,
      isSuccess: options.isSuccess,
    });
  };
}
