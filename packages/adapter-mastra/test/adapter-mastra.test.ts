import { mkdtemp, readFile, rm } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it, vi } from 'vitest';
import type {
  ExecutionContext,
  HarnessSurface,
  TaskInput,
  Trajectory,
} from '@harness2-ts/core';
import {
  compileHarnessInstructions,
  createMastraExecutor,
  type CreateMastraAgentConfig,
  type MastraAgent,
} from '../src/index';

function makeHarness(overrides: Partial<HarnessSurface> = {}): HarnessSurface {
  return {
    version: '1.0.0',
    instructions: 'Base Mastra instructions.',
    guardrails: ['Never promise refunds without verifying the order.'],
    toolGuidance: { lookup_order: 'Verify the order status first.' },
    skills: [
      {
        name: 'refund-playbook',
        description: 'Steps for handling refunds.',
        instructions: 'Check order status before applying policy.',
        content: 'If delivered, offer store credit or return.',
        tags: ['support', 'refunds'],
      },
      {
        name: 'Escalation Policy!',
        description: 'When to escalate.',
        content: 'Escalate refunds above $100.',
      },
    ],
    memory: [
      {
        id: 'memory-1',
        content: 'Refunds above $100 require manager approval.',
        tags: ['support'],
      },
    ],
    ...overrides,
  };
}

const task: TaskInput = {
  id: 'task-mastra-1',
  domain: 'support',
  prompt: 'Process a refund for order ord-1.',
};

function makeExecutionContext(harness = makeHarness()): ExecutionContext {
  return { harness, task, phase: 'reference' };
}

describe('createMastraExecutor', () => {
  const tempDirs: string[] = [];

  afterEach(async () => {
    for (const dir of tempDirs.splice(0)) {
      await rm(dir, { recursive: true, force: true });
    }
  });

  it('injects compiled instructions and writes skills to the workspace skill directory', async () => {
    const tempDir = await mkdtemp(path.join(os.tmpdir(), 'harness2-ts-mastra-'));
    tempDirs.push(tempDir);

    const generate = vi.fn(async (_prompt: string) => ({
      text: 'Refund processed.',
      finishReason: 'stop',
      steps: [{ text: 'Refund processed.', finishReason: 'stop' }],
    }));
    const createAgent = vi.fn((_config: CreateMastraAgentConfig): MastraAgent => ({
      generate,
    }));

    const executor = createMastraExecutor({
      createAgent,
      writeSkillsToWorkspace: tempDir,
    });

    const trajectory = await executor(task, makeExecutionContext());

    expect(createAgent).toHaveBeenCalledTimes(1);
    const config = createAgent.mock.calls[0]?.[0] as CreateMastraAgentConfig;
    expect(config.instructions).toContain('# Instructions');
    expect(config.instructions).toContain('Base Mastra instructions.');
    expect(config.instructions).toContain('# Guardrails');
    expect(config.instructions).toContain(
      'Never promise refunds without verifying the order.',
    );
    expect(config.instructions).toContain('# Skills');
    expect(config.instructions).toContain('refund-playbook');
    expect(config.instructions).toContain('# Memory');
    expect(config.instructions).toContain('Refunds above $100 require manager approval.');
    expect(config.system).toBe(config.instructions);
    expect(config.harness).toEqual(makeHarness());
    expect(config.task).toEqual(task);
    expect(config.guardrails).toEqual(makeHarness().guardrails);
    expect(config.memory).toEqual(makeHarness().memory);

    const skillsDir = path.join(tempDir, 'skills');
    expect(config.skillsDir).toBe(skillsDir);
    expect(config.workspace).toEqual({ dir: tempDir, skillsDir });

    const skillFile = await readFile(
      path.join(skillsDir, 'refund-playbook', 'SKILL.md'),
      'utf8',
    );
    expect(skillFile).toContain('name: "refund-playbook"');
    expect(skillFile).toContain('description: "Steps for handling refunds."');
    expect(skillFile).toContain('Check order status before applying policy.');
    expect(skillFile).toContain('If delivered, offer store credit or return.');

    const sanitizedSkillFile = await readFile(
      path.join(skillsDir, 'Escalation-Policy', 'SKILL.md'),
      'utf8',
    );
    expect(sanitizedSkillFile).toContain('name: "Escalation Policy!"');
    expect(sanitizedSkillFile).toContain('Escalate refunds above $100.');

    expect(generate).toHaveBeenCalledTimes(1);
    expect(generate).toHaveBeenCalledWith(task.prompt);
    expect(trajectory.output).toBe('Refund processed.');
    expect(trajectory.success).toBe(true);
  });

  it('normalizes Mastra agent.generate step traces into a Trajectory', async () => {
    const mockResult = {
      text: 'Refund processed successfully.',
      finishReason: 'stop',
      steps: [
        {
          text: '',
          reasoning: 'First check the order status.',
          toolCalls: [
            {
              toolName: 'lookup_order',
              toolCallId: 'call-1',
              args: { orderId: 'ord-1' },
            },
          ],
          toolResults: [
            {
              toolName: 'lookup_order',
              toolCallId: 'call-1',
              result: { status: 'delivered' },
            },
          ],
          finishReason: 'tool-calls',
        },
        {
          text: 'Refund processed successfully.',
          reasoningText: 'Order status confirms policy applies.',
          finishReason: 'stop',
        },
      ],
      usage: { promptTokens: 4, completionTokens: 6, totalTokens: 10 },
    };
    const createAgent = vi.fn(
      (_config: CreateMastraAgentConfig): MastraAgent => ({
        generate: vi.fn(async () => mockResult),
      }),
    );

    const executor = createMastraExecutor({ createAgent, writeSkillsToWorkspace: false });
    const trajectory = await executor(task, makeExecutionContext());

    expect(trajectory.taskId).toBe(task.id);
    expect(trajectory.output).toBe('Refund processed successfully.');
    expect(trajectory.success).toBe(true);
    expect(trajectory.score).toBe(1);
    expect(trajectory.steps[0]).toMatchObject({ index: 0, role: 'system' });
    expect(trajectory.steps[0]?.content).toContain('Base Mastra instructions.');
    expect(trajectory.steps[1]).toMatchObject({
      index: 1,
      role: 'user',
      content: task.prompt,
    });
    expect(trajectory.steps[2]).toMatchObject({ index: 2, role: 'assistant' });
    expect(trajectory.steps[2]?.toolCalls).toHaveLength(1);
    expect(trajectory.steps[3]?.content).toBe('Refund processed successfully.');

    const metadata = trajectory.metadata as Record<string, any>;
    expect(metadata.finishReason).toBe('stop');
    expect(metadata.text).toBe('Refund processed successfully.');
    expect(metadata.status).toBe('completed');
    expect(metadata.finalOutput).toBe('Refund processed successfully.');
    expect(metadata.reasoning).toContain('First check the order status.');
    expect(metadata.reasoning).toContain('Order status confirms policy applies.');
    expect(metadata.usage).toEqual({
      promptTokens: 4,
      completionTokens: 6,
      totalTokens: 10,
    });
    expect(metadata.toolCalls).toHaveLength(1);
    expect(metadata.toolCalls[0]).toMatchObject({
      tool: 'lookup_order',
      arguments: { orderId: 'ord-1' },
      result: { status: 'delivered' },
    });
  });

  it('supports custom scoring and fixed instructions', async () => {
    const createAgent = vi.fn(
      (_config: CreateMastraAgentConfig): MastraAgent => ({
        generate: vi.fn(async () => ({
          text: 'Partial result.',
          finishReason: 'length',
          steps: [{ text: 'Partial result.', finishReason: 'length' }],
        })),
      }),
    );
    const executor = createMastraExecutor({
      createAgent,
      writeSkillsToWorkspace: false,
      score: () => 0.25,
      isSuccess: () => false,
    });

    const trajectory: Trajectory = await executor(task, makeExecutionContext());
    expect(trajectory.success).toBe(false);
    expect(trajectory.score).toBe(0.25);
  });

  it('writes nothing when writeSkillsToWorkspace is false and no workspace path is given', async () => {
    const createAgent = vi.fn(
      (_config: CreateMastraAgentConfig): MastraAgent => ({
        generate: vi.fn(async () => ({
          text: 'Done.',
          finishReason: 'stop',
          steps: [{ text: 'Done.', finishReason: 'stop' }],
        })),
      }),
    );
    const executor = createMastraExecutor({ createAgent, writeSkillsToWorkspace: false });
    await executor(task, makeExecutionContext());

    const config = createAgent.mock.calls[0]?.[0] as CreateMastraAgentConfig;
    expect(config.skillsDir).toBeUndefined();
    expect(config.workspace).toBeUndefined();
    expect(compileHarnessInstructions(makeHarness())).toContain('# Memory');
  });
});
