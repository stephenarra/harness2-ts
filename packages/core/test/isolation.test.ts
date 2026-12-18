import { access, mkdtemp, mkdir, readFile, rm, stat, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  canonicalizeArgs,
  createDeterministicComposer,
  ProposeProbeComposeEngine,
  ToolReplayIsolation,
  WorkspaceIsolation,
  type AgentExecutor,
  type ExecutionContext,
  type HarnessSurface,
  type ProbeIsolationMeta,
  type Proposer,
  type Reflector,
  type TaskInput,
  type Trajectory,
} from '../src/index';

const task: TaskInput = {
  id: 'task-iso',
  domain: 'support',
  prompt: 'Handle a refund request.',
};

const harness: HarnessSurface = {
  version: '1.0.0',
  instructions: 'Base instructions.',
  guardrails: [],
  toolGuidance: {},
  skills: [],
  memory: [],
};

function makeMeta(
  overrides: Partial<ProbeIsolationMeta> = {},
): ProbeIsolationMeta {
  return {
    taskId: task.id,
    patchId: 'reference',
    iteration: 0,
    index: 0,
    ...overrides,
  };
}

function makeContext(phase: 'reference' | 'probe' = 'reference'): ExecutionContext {
  return {
    harness,
    task,
    phase,
  };
}

const tempDirs: string[] = [];

async function makeSourceDir(): Promise<string> {
  const dir = await mkdtemp(path.join(os.tmpdir(), 'harness-iso-test-'));
  tempDirs.push(dir);
  return dir;
}

afterEach(async () => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop();
    if (dir) await rm(dir, { recursive: true, force: true });
  }
});

describe('ToolReplayIsolation', () => {
  it('records reference calls and canonicalizes argument key order', async () => {
    const isolation = new ToolReplayIsolation({ readOnlyTools: ['read'] });
    const realRead = vi.fn(async (args: Record<string, unknown>) => ({
      args,
      value: 'result',
    }));

    await isolation.run(
      async () => {
        await isolation.executeTool(
          'read',
          { b: 2, a: { d: 4, c: 3 } },
          () => realRead({ b: 2, a: { d: 4, c: 3 } }),
        );
      },
      makeMeta({ phase: 'reference' }),
    );

    expect(realRead).toHaveBeenCalledTimes(1);
    const recorded = isolation.getRecordedCalls();
    expect(recorded).toHaveLength(1);
    expect(recorded[0]).toMatchObject({
      toolName: 'read',
      args: { b: 2, a: { d: 4, c: 3 } },
      result: { args: { b: 2, a: { d: 4, c: 3 } }, value: 'result' },
    });
    expect(recorded[0]?.canonicalArgs).toBe(
      canonicalizeArgs({ a: { c: 3, d: 4 }, b: 2 }),
    );
  });

  it('records errors thrown by reference tools and rethrows them', async () => {
    const isolation = new ToolReplayIsolation({ readOnlyTools: ['fail'] });

    await expect(
      isolation.run(
        async () =>
          isolation.executeTool('fail', { id: 1 }, async () => {
            throw new Error('boom');
          }),
        makeMeta({ phase: 'reference' }),
      ),
    ).rejects.toThrow('boom');

    expect(isolation.getRecordedCalls()).toHaveLength(1);
    expect(isolation.getRecordedCalls()[0]?.error).toBe('boom');
  });

  it('replays cached read-only results during parallel probes without re-executing real tools', async () => {
    const isolation = new ToolReplayIsolation({ readOnlyTools: ['read'] });
    const realRead = vi.fn(async (args: { query: string }) => ({
      hits: [`hit:${args.query}`],
    }));

    await isolation.run(
      async () => {
        await isolation.executeTool('read', { query: 'refund' }, () =>
          realRead({ query: 'refund' }),
        );
      },
      makeMeta({ phase: 'reference' }),
    );
    expect(realRead).toHaveBeenCalledTimes(1);

    const results = await Promise.all(
      ['p1', 'p2', 'p3'].map((patchId) =>
        isolation.run(
          async () => {
            await new Promise((resolve) => setTimeout(resolve, 5));
            return isolation.executeTool('read', { query: 'refund' }, () =>
              realRead({ query: 'refund' }),
            );
          },
          makeMeta({
            patchId,
            iteration: 1,
            index: Number(patchId.slice(1)) - 1,
            phase: 'probe',
          }),
        ),
      ),
    );

    expect(results).toEqual([
      { hits: ['hit:refund'] },
      { hits: ['hit:refund'] },
      { hits: ['hit:refund'] },
    ]);
    expect(realRead).toHaveBeenCalledTimes(1);
    expect(isolation.getReplayedCalls()).toHaveLength(3);
    expect(isolation.getRecordedCalls()).toHaveLength(1);
  });

  it('matches cached entries regardless of argument key order', async () => {
    const isolation = new ToolReplayIsolation({ readOnlyTools: ['read'] });
    const realRead = vi.fn(async () => 'cached');

    await isolation.run(
      async () => {
        await isolation.executeTool(
          'read',
          { a: 1, nested: { b: 2, c: 3 } },
          realRead,
        );
      },
      makeMeta({ phase: 'reference' }),
    );

    const result = await isolation.run(
      async () =>
        isolation.executeTool(
          'read',
          { nested: { c: 3, b: 2 }, a: 1 },
          realRead,
        ),
      makeMeta({ patchId: 'p1', iteration: 1, phase: 'probe' }),
    );

    expect(result).toBe('cached');
    expect(realRead).toHaveBeenCalledTimes(1);
  });

  it('executes read-only tools live during probes when replayReadOnly is false', async () => {
    const isolation = new ToolReplayIsolation({
      readOnlyTools: ['read'],
      replayReadOnly: false,
    });
    let liveCounter = 0;
    const realRead = vi.fn(async () => {
      liveCounter += 1;
      return { counter: liveCounter };
    });

    await isolation.run(
      async () => {
        await isolation.executeTool('read', { id: 1 }, realRead);
      },
      makeMeta({ phase: 'reference' }),
    );

    const result = await isolation.run(
      async () => isolation.executeTool('read', { id: 1 }, realRead),
      makeMeta({ patchId: 'p1', iteration: 1, phase: 'probe' }),
    );

    expect(result).toEqual({ counter: 2 });
    expect(realRead).toHaveBeenCalledTimes(2);
    expect(isolation.getReplayedCalls()).toHaveLength(0);
  });

  it('intercepts mutating tools with dryRun in parallel probes and never leaks side effects', async () => {
    const externalState: string[] = [];
    const isolation = new ToolReplayIsolation({
      readOnlyTools: ['read'],
      mutatingTools: ['write'],
      dryRun: (toolName, args) => {
        const record = args as { value: string };
        return { dryRun: true, toolName, value: record.value, patchScoped: true };
      },
    });
    const realWrite = vi.fn(async (args: { value: string }) => {
      externalState.push(args.value);
      return { written: args.value };
    });

    await isolation.run(
      async () => {
        await isolation.executeTool('write', { value: 'ref' }, () =>
          realWrite({ value: 'ref' }),
        );
      },
      makeMeta({ phase: 'reference' }),
    );
    externalState.length = 0;
    realWrite.mockClear();

    const results = await Promise.all(
      [
        { patchId: 'p1', value: 'one' },
        { patchId: 'p2', value: 'two' },
      ].map(({ patchId, value }, index) =>
        isolation.run(
          async () =>
            isolation.executeTool('write', { value }, () =>
              realWrite({ value }),
            ),
          makeMeta({ patchId, iteration: 1, index, phase: 'probe' }),
        ),
      ),
    );

    expect(realWrite).not.toHaveBeenCalled();
    expect(externalState).toEqual([]);
    expect(results).toEqual([
      { dryRun: true, toolName: 'write', value: 'one', patchScoped: true },
      { dryRun: true, toolName: 'write', value: 'two', patchScoped: true },
    ]);
    expect(isolation.getInterceptedDryRuns()).toHaveLength(2);
    expect(isolation.getInterceptedDryRuns().map((call) => call.toolName)).toEqual([
      'write',
      'write',
    ]);
  });

  it('uses the default dryRun response and supports isMutating predicate', async () => {
    const isolation = new ToolReplayIsolation({
      isMutating: (toolName) => toolName.startsWith('delete'),
    });
    const realDelete = vi.fn(async () => 'deleted');

    const result = await isolation.run(
      async () =>
        isolation.executeTool(
          'delete_file',
          { path: 'a.txt' },
          realDelete,
        ),
      makeMeta({ patchId: 'p1', iteration: 1, phase: 'probe' }),
    );

    expect(realDelete).not.toHaveBeenCalled();
    expect(result).toEqual({
      dryRun: true,
      toolName: 'delete_file',
      args: { path: 'a.txt' },
    });
  });

  it('records and replays tools invoked through ProbeIsolation.run tool-level meta', async () => {
    const isolation = new ToolReplayIsolation({ readOnlyTools: ['read'] });
    const realRead = vi.fn(async () => 'value');

    await isolation.run(async () => realRead(), {
      ...makeMeta({ phase: 'reference' }),
      toolName: 'read',
      args: { a: 1 },
    });
    const replayed = await isolation.run(async () => realRead(), {
      ...makeMeta({ patchId: 'p1', iteration: 1, phase: 'probe' }),
      toolName: 'read',
      args: { a: 1 },
    });

    expect(replayed).toBe('value');
    expect(realRead).toHaveBeenCalledTimes(1);
    expect(isolation.getRecordedCalls()).toHaveLength(1);
  });

  it('integrates with ProposeProbeComposeEngine for reference recording and probe isolation', async () => {
    const tools = {
      read: vi.fn(async (args: { id: string }) => ({ id: args.id, status: 'ok' })),
      write: vi.fn(async (args: { id: string }) => {
        tools.writeCalls.push(args.id);
        return 'written';
      }),
      writeCalls: [] as string[],
    };
    const isolation = new ToolReplayIsolation({
      readOnlyTools: ['read'],
      mutatingTools: ['write'],
    });

    const executor: AgentExecutor = async (currentTask, context) => {
      const ctx = context as ExecutionContext;
      const read = await ctx.executeTool!('read', { id: currentTask.id }, () =>
        tools.read({ id: currentTask.id }),
      );
      const write = await ctx.executeTool!('write', { id: currentTask.id }, () =>
        tools.write({ id: currentTask.id }),
      );
      return {
        taskId: currentTask.id,
        steps: [
          {
            index: 0,
            role: 'assistant',
            content: 'done',
            toolCalls: [
              { tool: 'read', arguments: { id: currentTask.id }, result: read },
              { tool: 'write', arguments: { id: currentTask.id }, result: write },
            ],
          },
        ],
        output: 'done',
        success: context.phase === 'probe',
        score: context.phase === 'probe' ? 0.9 : 0.4,
      };
    };

    const proposer: Proposer = {
      async propose(input) {
        return Array.from({ length: input.count }, (_, index) => ({
          id: `${input.scope}-${index + 1}`,
          scope: input.scope,
          hypothesis: 'test',
          ops: [{ op: 'add_guardrail', guardrail: `guard-${index}` }],
        }));
      },
    };
    const reflector: Reflector = { async reflect() { return []; } };

    const engine = new ProposeProbeComposeEngine({
      executor,
      proposer,
      composer: createDeterministicComposer(),
      reflector,
      isolation,
    });

    const result = await engine.optimizeTask(task, harness, {
      mode: 'parallel',
      k: 1,
      concurrency: 2,
    });

    expect(result.probes).toHaveLength(2);
    expect(tools.read).toHaveBeenCalledTimes(1);
    // Reference run writes for real, but parallel probes never execute write.
    expect(tools.write).toHaveBeenCalledTimes(1);
    expect(tools.writeCalls).toEqual([task.id]);
    expect(isolation.getInterceptedDryRuns()).toHaveLength(2);
    expect(isolation.getReplayedCalls()).toHaveLength(2);
  });
});

describe('WorkspaceIsolation', () => {
  it('isolates parallel probes, captures accurate diffs, and cleans up temp dirs', async () => {
    const sourceDir = await makeSourceDir();
    await writeFile(path.join(sourceDir, 'a.txt'), 'original');
    await writeFile(path.join(sourceDir, 'keep.txt'), 'keep');
    await mkdir(path.join(sourceDir, 'sub'), { recursive: true });
    await writeFile(path.join(sourceDir, 'sub', 'b.txt'), 'delete-me');
    await mkdir(path.join(sourceDir, 'node_modules'), { recursive: true });
    await writeFile(path.join(sourceDir, 'node_modules', 'pkg.js'), 'ignored');

    const isolation = new WorkspaceIsolation({
      sourceDir,
      tempPrefix: 'harness-ws-test-',
      ignore: ['node_modules', '.git'],
    });

    const workspaceDirs: string[] = [];
    const diffs = await Promise.all(
      ['p1', 'p2'].map((patchId, index) =>
        isolation.run(
          async (runContext) => {
            const workspaceDir = runContext?.workspaceDir ?? '';
            workspaceDirs.push(workspaceDir);
            expect(workspaceDir).not.toBe(sourceDir);
            // Ignored content should not be copied.
            await expect(access(path.join(workspaceDir, 'node_modules'))).rejects.toThrow();

            await writeFile(path.join(workspaceDir, 'a.txt'), `modified-${patchId}`);
            await writeFile(path.join(workspaceDir, `new-${patchId}.txt`), 'created');
            await rm(path.join(workspaceDir, 'sub', 'b.txt'));

            await new Promise((resolve) => setTimeout(resolve, 10));
            return { patchId, workspaceDir };
          },
          makeMeta({ patchId, iteration: 1, index, phase: 'probe' }),
        ),
      ),
    );

    expect(new Set(workspaceDirs).size).toBe(2);
    for (const { workspaceDir } of diffs) {
      await expect(stat(workspaceDir)).rejects.toThrow();
    }

    // Source workspace is untouched.
    expect(await readFile(path.join(sourceDir, 'a.txt'), 'utf8')).toBe('original');
    expect(await readFile(path.join(sourceDir, 'sub', 'b.txt'), 'utf8')).toBe('delete-me');
    await expect(access(path.join(sourceDir, 'new-p1.txt'))).rejects.toThrow();

    const captured = isolation.getProbeDiffs();
    expect(captured.size).toBe(2);
    expect(captured.get('p1')).toEqual({
      created: ['new-p1.txt'],
      modified: ['a.txt'],
      deleted: ['sub/b.txt'],
    });
    expect(captured.get('p2')).toEqual({
      created: ['new-p2.txt'],
      modified: ['a.txt'],
      deleted: ['sub/b.txt'],
    });
  });

  it('captures diffs and removes the temp directory even when a probe throws', async () => {
    const sourceDir = await makeSourceDir();
    await writeFile(path.join(sourceDir, 'existing.txt'), 'old');
    const isolation = new WorkspaceIsolation({ sourceDir });
    let workspaceDir = '';
    const context = makeContext('probe');

    await expect(
      isolation.run(
        async (runContext) => {
          workspaceDir = runContext?.workspaceDir ?? context.workspaceDir ?? '';
          expect(context.workspaceDir).toBe(workspaceDir);
          await writeFile(path.join(workspaceDir, 'partial.txt'), 'partial');
          throw new Error('probe failed');
        },
        makeMeta({
          patchId: 'throwing-probe',
          iteration: 1,
          phase: 'probe',
          context,
        }),
      ),
    ).rejects.toThrow('probe failed');

    expect(workspaceDir).toBeTruthy();
    await expect(stat(workspaceDir)).rejects.toThrow();
    expect(isolation.getProbeDiffs().get('throwing-probe')).toEqual({
      created: ['partial.txt'],
      modified: [],
      deleted: [],
    });
    expect(await readFile(path.join(sourceDir, 'existing.txt'), 'utf8')).toBe('old');
  });

  it('passes an isolated workspaceDir via ExecutionContext for reference runs and cleans up', async () => {
    const sourceDir = await makeSourceDir();
    await writeFile(path.join(sourceDir, 'file.txt'), 'data');
    const isolation = new WorkspaceIsolation({ sourceDir });
    const context = makeContext('reference');
    let seenWorkspaceDir = '';

    await isolation.run(
      async () => {
        seenWorkspaceDir = context.workspaceDir ?? '';
        await writeFile(path.join(seenWorkspaceDir, 'ref-temp.txt'), 'temp');
        expect(await readFile(path.join(seenWorkspaceDir, 'file.txt'), 'utf8')).toBe('data');
      },
      makeMeta({ phase: 'reference', context }),
    );

    expect(seenWorkspaceDir).toBeTruthy();
    expect(seenWorkspaceDir).not.toBe(sourceDir);
    await expect(stat(seenWorkspaceDir)).rejects.toThrow();
    expect(isolation.getProbeDiffs().size).toBe(0);
    expect(await readFile(path.join(sourceDir, 'file.txt'), 'utf8')).toBe('data');
  });

  it('integrates with ProposeProbeComposeEngine and keeps probes isolated from sourceDir', async () => {
    const sourceDir = await makeSourceDir();
    await writeFile(path.join(sourceDir, 'state.txt'), 'source');
    const isolation = new WorkspaceIsolation({ sourceDir, tempPrefix: 'harness-ws-engine-' });

    const executor: AgentExecutor = async (currentTask, context) => {
      const workspaceDir = context.workspaceDir;
      expect(workspaceDir).toBeTruthy();
      await writeFile(path.join(workspaceDir as string, 'state.txt'), `patched-${context.patch?.id ?? 'ref'}`);
      await writeFile(path.join(workspaceDir as string, `probe-${context.patch?.id ?? 'ref'}.txt`), 'new');
      const trajectory: Trajectory = {
        taskId: currentTask.id,
        steps: [{ index: 0, role: 'assistant', content: 'done' }],
        output: 'done',
        success: context.phase === 'probe',
        score: context.phase === 'probe' ? 0.9 : 0.4,
      };
      return trajectory;
    };

    const proposer: Proposer = {
      async propose(input) {
        return Array.from({ length: input.count }, (_, index) => ({
          id: `${input.scope}-${index + 1}`,
          scope: input.scope,
          hypothesis: 'test',
          ops: [{ op: 'add_guardrail', guardrail: `guard-${index}` }],
        }));
      },
    };
    const reflector: Reflector = { async reflect() { return []; } };
    const engine = new ProposeProbeComposeEngine({
      executor,
      proposer,
      composer: createDeterministicComposer(),
      reflector,
      isolation,
    });

    await engine.optimizeTask(task, harness, { mode: 'parallel', k: 1, concurrency: 2 });

    expect(await readFile(path.join(sourceDir, 'state.txt'), 'utf8')).toBe('source');
    await expect(access(path.join(sourceDir, 'probe-invariant-1.txt'))).rejects.toThrow();

    const diffs = isolation.getProbeDiffs();
    expect(diffs.size).toBe(2);
    for (const diff of diffs.values()) {
      expect(diff.modified).toEqual(['state.txt']);
      expect(diff.created).toHaveLength(1);
      expect(diff.deleted).toEqual([]);
    }
    // All temp workspaces have been removed.
    for (const id of diffs.keys()) {
      const dir = isolation.getProbeWorkspaceDir(id);
      expect(dir).toBeTruthy();
      await expect(stat(dir as string)).rejects.toThrow();
    }
  });
});
