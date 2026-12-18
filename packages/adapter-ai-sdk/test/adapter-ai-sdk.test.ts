import { describe, expect, it, vi } from 'vitest';
import type {
  LanguageModelV3,
  LanguageModelV3CallOptions,
  LanguageModelV3Content,
} from '@ai-sdk/provider';
import { jsonSchema, tool } from 'ai';
import {
  applyPatch,
  type BehavioralContrast,
  type ComposeInput,
  type ExecutionContext,
  type HarnessPatch,
  type HarnessSurface,
  type Lesson,
  type ProbeRecord,
  type ProposeInput,
  type ReflectInput,
  type TaskInput,
  type Trajectory,
} from '@harness2-ts/core';
import {
  augmentToolsWithHarness,
  compileHarnessInstructions,
  createAiSdkExecutor,
  createAiSdkMetaRoles,
  type WrapTool,
} from '../src/index';

type MockToolCall = {
  toolName: string;
  toolCallId?: string;
  input?: unknown;
};

type MockResponse = {
  text?: string;
  reasoning?: string;
  toolCalls?: MockToolCall[];
  finishReason?: 'stop' | 'length' | 'content-filter' | 'tool-calls' | 'error' | 'other';
  inputTokens?: number;
  outputTokens?: number;
};

function createMockModel(
  responder: (options: LanguageModelV3CallOptions, callIndex: number) => MockResponse | string,
): { model: LanguageModelV3; calls: LanguageModelV3CallOptions[] } {
  const calls: LanguageModelV3CallOptions[] = [];
  let callIndex = 0;

  const model: LanguageModelV3 = {
    specificationVersion: 'v3',
    provider: 'mock',
    modelId: 'mock-model',
    supportedUrls: {},
    async doGenerate(options) {
      calls.push(options);
      const response = responder(options, callIndex);
      callIndex += 1;
      const normalized: MockResponse = typeof response === 'string' ? { text: response } : response;

      const content: LanguageModelV3Content[] = [];
      if (normalized.reasoning) {
        content.push({ type: 'reasoning', text: normalized.reasoning });
      }
      for (const [index, call] of (normalized.toolCalls ?? []).entries()) {
        content.push({
          type: 'tool-call',
          toolCallId: call.toolCallId ?? `call-${String(index + 1)}`,
          toolName: call.toolName,
          input: JSON.stringify(call.input ?? {}),
        });
      }
      if (normalized.text !== undefined && normalized.text.length > 0) {
        content.push({ type: 'text', text: normalized.text });
      }

      const inputTokens = normalized.inputTokens ?? 1;
      const outputTokens = normalized.outputTokens ?? 1;
      return {
        content,
        finishReason: {
          unified:
            normalized.finishReason ??
            (normalized.toolCalls && normalized.toolCalls.length > 0 ? 'tool-calls' : 'stop'),
          raw: undefined,
        },
        usage: {
          inputTokens: {
            total: inputTokens,
            noCache: inputTokens,
            cacheRead: undefined,
            cacheWrite: undefined,
          },
          outputTokens: {
            total: outputTokens,
            text: outputTokens,
            reasoning: normalized.reasoning ? 1 : undefined,
          },
        },
        warnings: [],
      };
    },
    async doStream() {
      throw new Error('doStream is not implemented in mock model');
    },
  };

  return { model, calls };
}

function makeHarness(overrides: Partial<HarnessSurface> = {}): HarnessSurface {
  return {
    version: '1.0.0',
    instructions: 'Base harness instructions.',
    guardrails: ['Verify facts before answering.'],
    toolGuidance: { search: 'Use search to confirm details.' },
    skills: [
      {
        name: 'refund-playbook',
        description: 'Procedure for refund requests.',
        content: 'Check order status, then policy, then respond.',
        instructions: 'Always cite the policy.',
        tags: ['support', 'refunds'],
      },
    ],
    memory: [
      {
        id: 'memory-1',
        content: 'Refunds over $100 require manager approval.',
        tags: ['support'],
      },
    ],
    ...overrides,
  };
}

const task: TaskInput = {
  id: 'task-1',
  domain: 'support',
  prompt: 'Handle a refund request for an order marked as delivered.',
};

function makeTrajectory(overrides: Partial<Trajectory> = {}): Trajectory {
  return {
    taskId: 'task-1',
    steps: [
      { index: 0, role: 'system', content: 'Base harness instructions.' },
      { index: 1, role: 'user', content: task.prompt },
      { index: 2, role: 'assistant', content: 'Done.' },
    ],
    output: 'Done.',
    success: true,
    score: 0.5,
    ...overrides,
  };
}

function makePatch(overrides: Partial<HarnessPatch> = {}): HarnessPatch {
  return {
    id: 'patch-1',
    scope: 'domain',
    hypothesis: 'Adding a verification guardrail improves grounding.',
    ops: [{ op: 'add_guardrail', guardrail: 'Confirm order status before refunding.' }],
    ...overrides,
  };
}

function makeExecutionContext(overrides: Partial<ExecutionContext> = {}): ExecutionContext {
  return {
    harness: makeHarness(),
    task,
    phase: 'reference',
    ...overrides,
  };
}

describe('compileHarnessInstructions', () => {
  it('compiles instructions, guardrails, skills, and memory into sections', () => {
    const compiled = compileHarnessInstructions(makeHarness());

    expect(compiled).toContain('# Instructions');
    expect(compiled).toContain('Base harness instructions.');
    expect(compiled).toContain('# Guardrails');
    expect(compiled).toContain('- Verify facts before answering.');
    expect(compiled).toContain('# Skills');
    expect(compiled).toContain('### refund-playbook');
    expect(compiled).toContain('Procedure for refund requests.');
    expect(compiled).toContain('Always cite the policy.');
    expect(compiled).toContain('Check order status, then policy, then respond.');
    expect(compiled).toContain('Tags: support, refunds');
    expect(compiled).toContain('# Memory');
    expect(compiled).toContain('Refunds over $100 require manager approval.');
    expect(compiled).toContain('(tags: support)');
  });

  it('omits empty optional sections', () => {
    const compiled = compileHarnessInstructions(
      makeHarness({ guardrails: [], skills: [], memory: [] }),
    );
    expect(compiled).toContain('# Instructions');
    expect(compiled).not.toContain('# Guardrails');
    expect(compiled).not.toContain('# Skills');
    expect(compiled).not.toContain('# Memory');
  });
});

describe('augmentToolsWithHarness', () => {
  it('augments descriptions with tool guidance and preserves tools without guidance', () => {
    const searchExecute = vi.fn(async (input: { query: string }) => ({ hits: [input.query] }));
    const pingExecute = vi.fn(async () => 'pong');
    const tools = {
      search: { description: 'Search documents.', execute: searchExecute },
      ping: { description: 'Ping the server.', execute: pingExecute },
    };
    const harness = makeHarness({
      toolGuidance: { search: 'Use search to confirm details.' },
    });

    const augmented = augmentToolsWithHarness(tools, harness);

    expect(augmented.search.description).toContain('Search documents.');
    expect(augmented.search.description).toContain('Use search to confirm details.');
    expect(augmented.ping.description).toBe('Ping the server.');
    expect(augmented.search).not.toBe(tools.search);
    expect(augmented.search.execute).toBe(searchExecute);
    expect(tools.search.description).toBe('Search documents.');
  });

  it('wraps each tool execute function with wrapTool', async () => {
    const wrapTool = vi.fn<WrapTool>((toolName, execute) => async (...args: unknown[]) => {
      const result = await (execute as (...callArgs: any[]) => any)(...args);
      return `${toolName}:${String(result)}`;
    });
    const tools = {
      search: {
        description: 'Search documents.',
        execute: vi.fn(async (input: { query: string }) => `results:${input.query}`),
      },
    };

    const augmented = augmentToolsWithHarness(tools, makeHarness(), wrapTool);
    expect(wrapTool).toHaveBeenCalledTimes(1);
    expect(wrapTool).toHaveBeenCalledWith('search', tools.search.execute);
    await expect(augmented.search.execute({ query: 'refund' })).resolves.toBe(
      'search:results:refund',
    );
    expect(tools.search.execute).toHaveBeenCalledWith({ query: 'refund' });
  });
});

describe('createAiSdkExecutor', () => {
  it('normalizes generateText results into a Trajectory and wraps tools', async () => {
    const { model, calls } = createMockModel((_options, callIndex) => {
      if (callIndex === 0) {
        return {
          reasoning: 'Need to search the policy first.',
          toolCalls: [{ toolName: 'search', input: { query: 'refund' } }],
          inputTokens: 4,
          outputTokens: 2,
        };
      }
      return {
        text: 'Refunds are available within 30 days.',
        reasoning: 'The search result is sufficient.',
        finishReason: 'stop',
        inputTokens: 5,
        outputTokens: 7,
      };
    });

    const searchTool = tool({
      description: 'Search documentation.',
      inputSchema: jsonSchema<{ query: string }>({
        type: 'object',
        properties: { query: { type: 'string' } },
        required: ['query'],
      }),
      execute: async ({ query }) => ({ hits: [`hit:${query}`] }),
    });

    const wrappedToolNames: string[] = [];
    const wrapTool = vi.fn<WrapTool>((toolName, execute) => async (...args: unknown[]) => {
      wrappedToolNames.push(toolName);
      return (execute as (...callArgs: any[]) => any)(...args);
    });

    const executor = createAiSdkExecutor({
      model,
      tools: { search: searchTool },
      maxSteps: 3,
      wrapTool,
    });

    const context = makeExecutionContext();
    const trajectory = await executor(task, context);

    expect(trajectory.taskId).toBe('task-1');
    expect(trajectory.output).toBe('Refunds are available within 30 days.');
    expect(trajectory.success).toBe(true);
    expect(trajectory.score).toBe(1);
    expect(trajectory.steps[0]?.role).toBe('system');
    expect(trajectory.steps[0]?.content).toContain('# Guardrails');
    expect(trajectory.steps[1]?.role).toBe('user');
    expect(trajectory.steps[1]?.content).toBe(task.prompt);
    expect(trajectory.steps.some((step) => step.role === 'assistant')).toBe(true);

    const metadata = trajectory.metadata as Record<string, any>;
    expect(metadata.toolCalls).toHaveLength(1);
    expect(metadata.toolCalls[0]).toMatchObject({
      tool: 'search',
      arguments: { query: 'refund' },
      result: { hits: ['hit:refund'] },
    });
    expect(metadata.reasoning).toContain('Need to search the policy first.');
    expect(metadata.reasoning).toContain('The search result is sufficient.');
    expect(metadata.text).toBe('Refunds are available within 30 days.');
    expect(metadata.finishReason).toBe('stop');
    expect(metadata.status).toBe('completed');
    expect(metadata.finalOutput).toBe('Refunds are available within 30 days.');
    expect(metadata.usage).toBeTruthy();
    expect(metadata.usage.totalTokens).toBeGreaterThan(0);

    expect(wrappedToolNames).toEqual(['search']);
    expect(wrapTool).toHaveBeenCalledTimes(1);
    expect(wrapTool.mock.calls[0]?.[0]).toBe('search');

    expect(calls).toHaveLength(2);
    const firstPrompt = JSON.stringify(calls[0]?.prompt);
    expect(firstPrompt).toContain('Verify facts before answering.');
    expect(firstPrompt).toContain('Refunds over $100 require manager approval.');
    expect(JSON.stringify(calls[0]?.tools)).toContain('Use search to confirm details.');
  });

  it('supports a createAgent factory with harness instruction and tool injection', async () => {
    const generate = vi.fn(async (_options: Record<string, any>) => ({
      text: 'Factory agent output.',
      finishReason: 'stop',
      steps: [
        {
          text: 'Factory agent output.',
          reasoningText: 'Factory reasoning.',
          toolCalls: [{ toolName: 'lookup', input: { id: 7 } }],
          toolResults: [{ toolName: 'lookup', output: { status: 'delivered' } }],
        },
      ],
      usage: { inputTokens: 2, outputTokens: 3, totalTokens: 5 },
    }));
    const createAgent = vi.fn((_config: Record<string, any>) => ({ generate }));
    const lookupExecute = vi.fn(async () => 'ok');
    const wrapped: string[] = [];
    const wrapTool: WrapTool = (toolName, execute) => async (...args: unknown[]) => {
      wrapped.push(toolName);
      return (execute as (...callArgs: any[]) => any)(...args);
    };

    const executor = createAiSdkExecutor({
      createAgent,
      tools: {
        lookup: { description: 'Look up an order.', execute: lookupExecute },
      },
      wrapTool,
    });

    const trajectory = await executor(task, makeExecutionContext());

    expect(createAgent).toHaveBeenCalledTimes(1);
    const config = createAgent.mock.calls[0]?.[0] as Record<string, any>;
    expect(config.instructions).toContain('# Instructions');
    expect(config.instructions).toContain('# Guardrails');
    expect(config.system).toBe(config.instructions);
    expect(config.harness.version).toBe('1.0.0');
    expect(config.task).toEqual(task);
    expect(config.tools.lookup.description).toBe('Look up an order.');
    expect(typeof config.tools.lookup.execute).toBe('function');

    await config.tools.lookup.execute({ id: 7 });
    expect(wrapped).toEqual(['lookup']);
    expect(lookupExecute).toHaveBeenCalledWith({ id: 7 });

    expect(generate).toHaveBeenCalledWith({ prompt: task.prompt });
    expect(trajectory.output).toBe('Factory agent output.');
    expect(trajectory.steps.some((step) => step.toolCalls?.length === 1)).toBe(true);
    const metadata = trajectory.metadata as Record<string, any>;
    expect(metadata.finishReason).toBe('stop');
    expect(metadata.reasoning).toBe('Factory reasoning.');
    expect(metadata.toolCalls[0]).toMatchObject({
      tool: 'lookup',
      arguments: { id: 7 },
      result: { status: 'delivered' },
    });
  });

  it('supports ToolLoopAgent configuration mode', async () => {
    const { model } = createMockModel(() => ({
      text: 'ToolLoopAgent says hello.',
      finishReason: 'stop',
    }));
    const executor = createAiSdkExecutor({
      toolLoopAgent: { model },
    });

    const trajectory = await executor(task, makeExecutionContext());

    expect(trajectory.output).toBe('ToolLoopAgent says hello.');
    expect(trajectory.success).toBe(true);
    expect(trajectory.steps[0]?.content).toContain('Refunds over $100 require manager approval.');
  });
});

describe('createAiSdkMetaRoles', () => {
  const referenceTrajectory = makeTrajectory({ output: 'Reference output.', score: 0.5 });
  const baseHarness = makeHarness();
  const patch = makePatch();
  const probeHarness = applyPatch(baseHarness, patch);
  const probeTrajectory = makeTrajectory({ output: 'Probe output improved.', score: 0.8 });
  const probe: ProbeRecord = {
    id: 'probe-i1-p1-patch-1',
    taskId: 'task-1',
    patchId: 'patch-1',
    patchIds: ['patch-1'],
    scope: 'domain',
    iteration: 1,
    harness: probeHarness,
    trajectory: probeTrajectory,
    patch,
  };
  const contrast: BehavioralContrast = {
    probeId: probe.id,
    taskId: 'task-1',
    patchId: 'patch-1',
    patchIds: ['patch-1'],
    scope: 'domain',
    referenceScore: 0.5,
    probeScore: 0.8,
    scoreDelta: 0.3,
    referenceSuccess: true,
    probeSuccess: true,
    improved: true,
    referenceSummary: 'reference: score=0.50 success=true steps=3 toolCalls=0',
    probeSummary: 'probe patch-1: score=0.80 success=true steps=3 toolCalls=0',
    contrastSummary: 'Improved patch-1 by +0.30 (0.50 -> 0.80).',
  };
  const lesson: Lesson = {
    id: 'lesson-existing',
    domain: 'support',
    scope: 'domain',
    summary: 'Verify order status before refund decisions.',
    evidence: {
      taskId: 'task-1',
      contrastSummary: 'Improved previous patch by +0.20.',
    },
  };

  it('Proposer emits patches with scope and defenses and includes lessons in the prompt', async () => {
    const structuredResponse = {
      patches: [
        patch,
        makePatch({
          id: 'patch-2',
          scope: 'domain',
          hypothesis: 'Add a domain memory note about refunds.',
          ops: [
            {
              op: 'add_memory',
              memory: { id: 'memory-refund', content: 'Refunds under $50 auto-approve.' },
            },
          ],
        }),
      ],
    };
    const { model, calls } = createMockModel(() => ({
      text: JSON.stringify(structuredResponse),
      finishReason: 'stop',
    }));
    const { proposer } = createAiSdkMetaRoles({ model, maxOutputTokens: 512 });
    const input: ProposeInput = {
      task,
      harness: baseHarness,
      referenceTrajectory,
      lessons: [lesson],
      scope: 'domain',
      count: 2,
      iteration: 1,
    };

    const patches = await proposer.propose(input);

    expect(patches).toEqual(structuredResponse.patches);
    expect(calls).toHaveLength(1);
    expect(calls[0]?.maxOutputTokens).toBe(512);
    expect(calls[0]?.responseFormat?.type).toBe('json');
    const promptText = JSON.stringify(calls[0]?.prompt);
    expect(promptText).toContain('invariant');
    expect(promptText).toContain('domain');
    expect(promptText).toContain('Verify order status before refund decisions.');
    expect(promptText).toContain('Base harness instructions.');
    expect(promptText).toContain('Handle a refund request');
  });

  it('Composer adopts a merged patch by applying it to the base harness', async () => {
    const mergedPatch = makePatch({
      id: 'merged-1',
      hypothesis: 'Apply the evidence-backed verification guardrail.',
      ops: [
        { op: 'add_guardrail', guardrail: 'Confirm order status before refunding.' },
        { op: 'set_tool_guidance', tool: 'search', guidance: 'Confirm order status.' },
      ],
    });
    const response = {
      decision: 'adopt' as const,
      mergedPatch,
      contrasts: [contrast],
      rationale: 'Probe improved score from 0.50 to 0.80 with the guardrail.',
      selectedPatchIds: ['patch-1'],
    };
    const { model, calls } = createMockModel(() => ({
      text: JSON.stringify(response),
      finishReason: 'stop',
    }));
    const { composer } = createAiSdkMetaRoles({ model });
    const input: ComposeInput = {
      task,
      baseHarness,
      referenceTrajectory,
      patches: [patch],
      probes: [probe],
      contrasts: [contrast],
      iteration: 1,
    };

    const result = await composer.compose(input);

    expect(result.decision).toBe('adopt');
    expect(result.harness).toEqual(applyPatch(baseHarness, mergedPatch));
    expect(result.harness?.guardrails).toContain('Confirm order status before refunding.');
    expect(result.rationale).toBe(response.rationale);
    expect(result.selectedPatchIds).toEqual(['patch-1']);
    expect((result as any).mergedPatch).toEqual(mergedPatch);
    expect((result as any).contrasts).toEqual([contrast]);

    const promptText = JSON.stringify(calls[0]?.prompt);
    expect(promptText).toContain('Reference output.');
    expect(promptText).toContain('Probe output improved.');
    expect(promptText).toContain('contrastSummary');
    expect(promptText).toContain('Adding a verification guardrail improves grounding.');
  });

  it('Composer returns keep_baseline when no candidate improves', async () => {
    const response = {
      decision: 'keep_baseline' as const,
      mergedPatch: null,
      contrasts: [contrast],
      rationale: 'No candidate demonstrated a reliable improvement.',
    };
    const { model } = createMockModel(() => ({
      text: JSON.stringify(response),
      finishReason: 'stop',
    }));
    const { composer } = createAiSdkMetaRoles({ model });
    const input: ComposeInput = {
      task,
      baseHarness,
      referenceTrajectory,
      patches: [patch],
      probes: [probe],
      contrasts: [contrast],
      iteration: 1,
    };

    const result = await composer.compose(input);

    expect(result.decision).toBe('keep_baseline');
    expect(result.harness).toBeNull();
    expect(result.rationale).toBe(response.rationale);
    expect(result.selectedPatchIds).toEqual([]);
  });

  it('Reflector returns only lessons backed by concrete BehavioralContrasts', async () => {
    const validLesson: Lesson = {
      id: 'lesson-valid',
      domain: 'support',
      scope: 'domain',
      patchId: 'patch-1',
      hypothesis: patch.hypothesis,
      summary: 'Verification guardrails improved refund handling.',
      evidence: {
        taskId: 'task-1',
        contrastSummary: contrast.contrastSummary,
        referenceScore: 0.5,
        probeScore: 0.8,
        probeId: probe.id,
        patchId: 'patch-1',
      },
      tags: ['support', 'domain'],
    };
    const unbackedLesson: Lesson = {
      id: 'lesson-unbacked',
      domain: 'support',
      summary: 'Unsupported speculation.',
      evidence: {
        taskId: 'other-task',
        contrastSummary: 'Nothing supports this.',
      },
    };
    const wrongProbeLesson: Lesson = {
      id: 'lesson-wrong-probe',
      domain: 'support',
      summary: 'Cites a missing probe.',
      evidence: {
        taskId: 'task-1',
        contrastSummary: contrast.contrastSummary,
        probeId: 'probe-does-not-exist',
      },
    };
    const missingEvidence = {
      id: 'lesson-no-evidence',
      domain: 'support',
      summary: 'Missing evidence entirely.',
    };
    const response = {
      lessons: [validLesson, unbackedLesson, wrongProbeLesson, missingEvidence],
    };
    const { model, calls } = createMockModel(() => ({
      text: JSON.stringify(response),
      finishReason: 'stop',
    }));
    const { reflector } = createAiSdkMetaRoles({ model });
    const input: ReflectInput = {
      task,
      baselineHarness: baseHarness,
      finalHarness: probeHarness,
      adopted: true,
      decision: 'adopt',
      referenceTrajectory,
      probes: [probe],
      contrasts: [contrast],
      iterations: [],
      existingLessons: [lesson],
    };

    const lessons = await reflector.reflect(input);

    expect(lessons).toEqual([validLesson]);
    const promptText = JSON.stringify(calls[0]?.prompt);
    expect(promptText).toContain(contrast.contrastSummary);
    expect(promptText).toContain('only valid evidence');
  });

  it('Reflector returns no lessons without calling the model when not adopted', async () => {
    const { model, calls } = createMockModel(() => ({
      text: JSON.stringify({ lessons: [] }),
    }));
    const { reflector } = createAiSdkMetaRoles({ model });
    const input: ReflectInput = {
      task,
      baselineHarness: baseHarness,
      finalHarness: baseHarness,
      adopted: false,
      decision: 'keep_baseline',
      referenceTrajectory,
      probes: [probe],
      contrasts: [contrast],
      iterations: [],
      existingLessons: [],
    };

    await expect(reflector.reflect(input)).resolves.toEqual([]);
    expect(calls).toHaveLength(0);
  });

  it('Proposer returns empty for a zero count without calling the model', async () => {
    const { model, calls } = createMockModel(() => ({ text: JSON.stringify({ patches: [] }) }));
    const { proposer } = createAiSdkMetaRoles({ model });

    const patches = await proposer.propose({
      task,
      harness: baseHarness,
      referenceTrajectory,
      lessons: [],
      scope: 'invariant',
      count: 0,
      iteration: 1,
    });

    expect(patches).toEqual([]);
    expect(calls).toHaveLength(0);
  });
});
