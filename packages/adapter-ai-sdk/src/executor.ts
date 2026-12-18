import { ToolLoopAgent, generateText, stepCountIs } from 'ai';
import type { LanguageModel, StopCondition, ToolSet } from 'ai';
import type {
  AgentExecutor,
  ExecutionContext,
  HarnessSurface,
  ProbeIsolation,
  TaskInput,
  ToolCallRecord,
  Trajectory,
  TrajectoryStep,
} from '@harness2-ts/core';
import { augmentToolsWithHarness, compileHarnessInstructions, type WrapTool } from './compile';

export type AiSdkTools = ToolSet | Record<string, any>;

export type AiSdkToolsResolver = (
  context: ExecutionContext,
) => AiSdkTools | Promise<AiSdkTools>;

export type AiSdkAgentConfig = {
  model?: LanguageModel;
  instructions: string;
  system: string;
  tools?: AiSdkTools;
  maxOutputTokens?: number;
  maxSteps?: number;
  stopWhen?: unknown;
  harness: HarnessSurface;
  task: TaskInput;
  context: ExecutionContext;
  [key: string]: unknown;
};

export type AiSdkAgentLike = {
  generate(options: Record<string, any>): PromiseLike<any> | any;
};

export type CreateAiSdkAgent = (
  config: AiSdkAgentConfig,
) => AiSdkAgentLike | Promise<AiSdkAgentLike>;

export type ToolLoopAgentLikeConfig = {
  model?: LanguageModel;
  id?: string;
  instructions?: string;
  tools?: AiSdkTools;
  stopWhen?: StopCondition<any> | Array<StopCondition<any>>;
  maxOutputTokens?: number;
  [key: string]: unknown;
};

export type AiSdkGenerateOptionsResolver =
  | Record<string, unknown>
  | ((context: ExecutionContext) => Record<string, unknown> | Promise<Record<string, unknown>>);

export type AiSdkExecutorOptions = {
  /** Model used by generateText mode or as the default for agent configs. */
  model?: LanguageModel;
  /** Tools (or a per-execution resolver) available to the agent. */
  tools?: AiSdkTools | AiSdkToolsResolver;
  /** Maximum number of generation steps; mapped to AI SDK's `stepCountIs`. */
  maxSteps?: number;
  maxOutputTokens?: number;
  stopWhen?: StopCondition<any> | Array<StopCondition<any>>;
  /** Custom agent factory mode. */
  createAgent?: CreateAiSdkAgent;
  /** ToolLoopAgent settings mode (constructed per execution with harness injection). */
  toolLoopAgent?: ToolLoopAgentLikeConfig;
  /** Alias for `toolLoopAgent`. */
  agentConfig?: ToolLoopAgentLikeConfig;
  /** Alias for `toolLoopAgent`. */
  agent?: ToolLoopAgentLikeConfig;
  /** Extra options passed to generateText or agent.generate(). */
  generateOptions?: AiSdkGenerateOptionsResolver;
  agentGenerateOptions?: AiSdkGenerateOptionsResolver;
  /** Optional tool wrapper (e.g. probe isolation). */
  wrapTool?: WrapTool;
  /** Optional probe isolation used to wrap tool executions automatically. */
  isolation?: ProbeIsolation;
  /** Optional custom scoring function for the resulting trajectory. */
  score?: (trajectory: Trajectory, context: ExecutionContext) => number | Promise<number>;
  /** Optional custom success predicate for the resulting trajectory. */
  isSuccess?: (trajectory: Trajectory, context: ExecutionContext) => boolean | Promise<boolean>;
  /** Optional override/transform for compiled instructions. */
  system?: string | ((compiled: string, context: ExecutionContext) => string);
};

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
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
      // Fall through to wrapping the raw value.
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

function getToolCallName(call: Record<string, unknown>): string {
  const name = call.toolName ?? call.tool ?? call.name ?? call.toolName;
  return typeof name === 'string' ? name : String(name ?? 'unknown');
}

function getToolCallId(call: Record<string, unknown>): string | undefined {
  const id = call.toolCallId ?? call.callId ?? call.id;
  return typeof id === 'string' ? id : undefined;
}

function collectToolResults(step: Record<string, unknown>): Record<string, unknown>[] {
  const results: Record<string, unknown>[] = [];
  const append = (candidate: unknown): void => {
    if (isRecord(candidate)) results.push(candidate);
  };

  const direct = step.toolResults;
  if (Array.isArray(direct) && direct.length > 0) {
    for (const result of direct) append(result);
  } else {
    const content = step.content;
    if (Array.isArray(content)) {
      for (const part of content) {
        if (isRecord(part) && (part.type === 'tool-result' || part.type === 'tool-error')) {
          append(part);
        }
      }
    }
  }
  return results;
}

function collectToolCalls(step: Record<string, unknown>): Record<string, unknown>[] {
  const calls: Record<string, unknown>[] = [];
  const append = (candidate: unknown): void => {
    if (isRecord(candidate)) calls.push(candidate);
  };

  const direct = step.toolCalls;
  if (Array.isArray(direct) && direct.length > 0) {
    for (const call of direct) append(call);
  } else {
    const content = step.content;
    if (Array.isArray(content)) {
      for (const part of content) {
        if (isRecord(part) && part.type === 'tool-call') append(part);
      }
    }
  }
  return calls;
}

function extractReasoning(step: Record<string, unknown>): string {
  const direct = step.reasoningText;
  if (typeof direct === 'string' && direct.trim().length > 0) return direct.trim();

  const reasoning = step.reasoning;
  if (typeof reasoning === 'string') return reasoning.trim();
  if (Array.isArray(reasoning)) {
    return reasoning
      .map((part) => {
        if (typeof part === 'string') return part;
        if (isRecord(part)) {
          if (typeof part.text === 'string') return part.text;
          if (typeof part.content === 'string') return part.content;
        }
        return '';
      })
      .filter((text) => text.length > 0)
      .join('\n');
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
      .filter((text) => text.length > 0)
      .join('\n');
  }
  return '';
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
  return '';
}

function normalizeToolCalls(
  rawCalls: readonly Record<string, unknown>[],
  rawResults: readonly Record<string, unknown>[],
  globalResults: Map<string, Record<string, unknown>>,
): ToolCallRecord[] {
  const localResults = new Map<string, Record<string, unknown>>();
  for (const result of rawResults) {
    const id = getToolCallId(result);
    if (id) localResults.set(id, result);
  }

  return rawCalls.map((call) => {
    const callId = getToolCallId(call);
    const tool = getToolCallName(call);
    const argsSource = call.input ?? call.args ?? call.arguments ?? {};
    const record: ToolCallRecord = {
      tool,
      arguments: normalizeArguments(argsSource),
    };

    const result = (callId ? localResults.get(callId) ?? globalResults.get(callId) : undefined) ??
      (rawResults.length === rawCalls.length ? rawResults[rawCalls.indexOf(call)] : undefined);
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

function extractFinishReason(result: Record<string, unknown>, lastStep?: Record<string, unknown>): string {
  const raw = result.finishReason ?? lastStep?.finishReason ?? 'unknown';
  if (typeof raw === 'string') return raw;
  if (isRecord(raw)) {
    if (typeof raw.unified === 'string') return raw.unified;
    if (typeof raw.raw === 'string') return raw.raw;
  }
  return raw === undefined || raw === null ? 'unknown' : String(raw);
}

async function normalizeResultToTrajectory(options: {
  result: unknown;
  task: TaskInput;
  context: ExecutionContext;
  compiledInstructions: string;
  mode: string;
  score?: AiSdkExecutorOptions['score'];
  isSuccess?: AiSdkExecutorOptions['isSuccess'];
}): Promise<Trajectory> {
  const { task, context, compiledInstructions, mode } = options;
  const result: Record<string, unknown> = isRecord(options.result) ? options.result : {};

  const rawStepsSource = Array.isArray(result.steps) && result.steps.length > 0 ? result.steps : [result];
  const rawSteps = rawStepsSource.map((step) => (isRecord(step) ? step : {}));

  const globalResultMap = new Map<string, Record<string, unknown>>();
  for (const resultEntry of [result, ...rawSteps]) {
    for (const toolResult of collectToolResults(resultEntry)) {
      const id = getToolCallId(toolResult);
      if (id) globalResultMap.set(id, toolResult);
    }
  }

  const steps: TrajectoryStep[] = [
    {
      index: 0,
      role: 'system',
      content: compiledInstructions,
    },
    {
      index: 1,
      role: 'user',
      content: task.prompt,
    },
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
      globalResultMap,
    );
    allToolCalls.push(...toolCalls);

    const stepIndex = steps.length;
    const step: TrajectoryStep = {
      index: stepIndex,
      role: 'assistant',
      content: text,
    };
    if (toolCalls.length > 0) step.toolCalls = toolCalls;
    steps.push(step);
  }

  // If the result exposed tool calls/results only at the top level, attach them.
  if (allToolCalls.length === 0) {
    const topLevelCalls = normalizeToolCalls(
      collectToolCalls(result),
      collectToolResults(result),
      globalResultMap,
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
    safeGet(() => result.experimental_output) ??
    result.finalOutput ??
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
    mode,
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
  const provisional: Trajectory = {
    taskId: task.id,
    steps,
    output,
    success,
    score: success ? 1 : 0,
    metadata,
  };

  if (options.isSuccess) {
    success = Boolean(await options.isSuccess(provisional, context));
    provisional.success = success;
  }

  if (options.score) {
    provisional.score = await options.score(provisional, context);
  } else {
    provisional.score = success ? 1 : 0;
  }

  return provisional;
}

function createIsolationWrapTool(
  isolation: ProbeIsolation,
  task: TaskInput,
  context: ExecutionContext,
): WrapTool {
  let toolIndex = 0;
  return (toolName, execute) => {
    const index = toolIndex;
    toolIndex += 1;
    return (input: unknown, options?: unknown) =>
      isolation.run(
        async () => execute(input, options),
        {
          taskId: task.id,
          patchId: context.patch?.id ?? 'reference',
          iteration: context.iteration ?? 0,
          index,
          phase: context.phase,
          toolName,
          args: input,
        },
      );
  };
}

async function resolveTools(
  toolsOption: AiSdkExecutorOptions['tools'],
  context: ExecutionContext,
  wrapTool: WrapTool | undefined,
): Promise<Record<string, any> | undefined> {
  const raw = typeof toolsOption === 'function' ? await toolsOption(context) : toolsOption;
  if (!raw) return undefined;
  return augmentToolsWithHarness(raw as Record<string, any>, context.harness, wrapTool);
}

async function resolveExtraOptions(
  resolver: AiSdkGenerateOptionsResolver | undefined,
  context: ExecutionContext,
): Promise<Record<string, unknown>> {
  if (!resolver) return {};
  if (typeof resolver === 'function') return await resolver(context);
  return resolver;
}

/**
 * Create a harness2-ts AgentExecutor backed by the Vercel AI SDK.
 *
 * Supports direct `generateText` mode (with `model`, `tools`, `maxSteps`),
 * a `createAgent` factory, and `ToolLoopAgent` settings/configuration mode.
 */
export function createAiSdkExecutor(options: AiSdkExecutorOptions): AgentExecutor {
  if (!options || typeof options !== 'object') {
    throw new TypeError('createAiSdkExecutor requires options');
  }

  if (options.maxSteps !== undefined && (!Number.isInteger(options.maxSteps) || options.maxSteps < 1)) {
    throw new RangeError('maxSteps must be a positive integer');
  }

  const agentConfig =
    options.toolLoopAgent ??
    options.agentConfig ??
    (isRecord(options.agent) && typeof options.agent.generate !== 'function'
      ? (options.agent as ToolLoopAgentLikeConfig)
      : undefined);

  if (!options.createAgent && !agentConfig && !options.model) {
    throw new TypeError(
      'createAiSdkExecutor requires a model, a createAgent factory, or a toolLoopAgent/agentConfig',
    );
  }

  const runGenerateText = generateText as unknown as (
    input: Record<string, unknown>,
  ) => Promise<unknown>;

  return async (task, context) => {
    const compiledInstructions = compileHarnessInstructions(context.harness);
    const system =
      typeof options.system === 'function'
        ? options.system(compiledInstructions, context)
        : options.system ?? compiledInstructions;
    const wrapTool =
      options.wrapTool ??
      (options.isolation
        ? createIsolationWrapTool(options.isolation, task, context)
        : undefined);

    const augmentedTools = await resolveTools(options.tools, context, wrapTool);
    const hasTools = augmentedTools !== undefined && Object.keys(augmentedTools).length > 0;
    const stopWhen =
      options.stopWhen ??
      (options.maxSteps !== undefined
        ? stepCountIs(options.maxSteps)
        : hasTools
          ? stepCountIs(10)
          : undefined);

    let result: unknown;
    let mode: string;

    if (options.createAgent) {
      mode = 'createAgent';
      const config: AiSdkAgentConfig = {
        ...(isRecord(agentConfig) ? agentConfig : {}),
        model: options.model ?? agentConfig?.model,
        instructions: system,
        system,
        ...(augmentedTools ? { tools: augmentedTools } : {}),
        ...(options.maxOutputTokens !== undefined
          ? { maxOutputTokens: options.maxOutputTokens }
          : {}),
        ...(options.maxSteps !== undefined ? { maxSteps: options.maxSteps } : {}),
        ...(stopWhen ? { stopWhen } : {}),
        harness: context.harness,
        task,
        context,
      };
      const agent = await options.createAgent(config);
      const generateOptions = await resolveExtraOptions(
        options.agentGenerateOptions ?? options.generateOptions,
        context,
      );
      result = await agent.generate({
        prompt: task.prompt,
        ...generateOptions,
      });
    } else if (agentConfig) {
      mode = 'toolLoopAgent';
      const agentModel = options.model ?? agentConfig.model;
      if (!agentModel) {
        throw new TypeError('ToolLoopAgent mode requires a model');
      }
      const effectiveStopWhen = stopWhen ?? agentConfig.stopWhen;
      const agent = new ToolLoopAgent({
        ...agentConfig,
        model: agentModel,
        instructions: system,
        ...(augmentedTools ? { tools: augmentedTools } : {}),
        ...(options.maxOutputTokens !== undefined
          ? { maxOutputTokens: options.maxOutputTokens }
          : {}),
        ...(effectiveStopWhen ? { stopWhen: effectiveStopWhen } : {}),
      } as any);
      const generateOptions = await resolveExtraOptions(
        options.agentGenerateOptions ?? options.generateOptions,
        context,
      );
      result = await agent.generate({
        prompt: task.prompt,
        ...generateOptions,
      } as any);
    } else {
      mode = 'generateText';
      if (!options.model) {
        throw new TypeError('generateText mode requires a model');
      }
      const generateOptions = await resolveExtraOptions(options.generateOptions, context);
      result = await runGenerateText({
        model: options.model,
        system,
        prompt: task.prompt,
        ...(augmentedTools ? { tools: augmentedTools } : {}),
        ...(stopWhen ? { stopWhen } : {}),
        ...(options.maxOutputTokens !== undefined
          ? { maxOutputTokens: options.maxOutputTokens }
          : {}),
        ...generateOptions,
      });
    }

    return normalizeResultToTrajectory({
      result,
      task,
      context,
      compiledInstructions: system,
      mode,
      score: options.score,
      isSuccess: options.isSuccess,
    });
  };
}

export { normalizeResultToTrajectory };
