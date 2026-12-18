import { mkdtemp, rm } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import type { HarnessSurface, Lesson } from '@harness2-ts/core';
import { FsImprovementStore } from '@harness2-ts/store-fs';
import { formatUsage, runCli } from '../src/cli';

const tempDirs: string[] = [];

async function makeTempDir(): Promise<string> {
  const dir = await mkdtemp(path.join(os.tmpdir(), 'harness2-ts-cli-'));
  tempDirs.push(dir);
  return dir;
}

function createCollector() {
  const stdout: string[] = [];
  const stderr: string[] = [];
  return {
    stdout,
    stderr,
    io: {
      stdout: (line: string) => stdout.push(line),
      stderr: (line: string) => stderr.push(line),
    },
  };
}

function makeLesson(id: string, domain: string): Lesson {
  return {
    id,
    domain,
    scope: 'domain',
    summary: `Lesson summary for ${id}.`,
    evidence: {
      taskId: 'task-1',
      contrastSummary: 'Improved probe-i1-p1 by +0.20 (0.35 -> 0.55).',
    },
    tags: [domain],
  };
}

function makeHarness(version: string): HarnessSurface {
  return {
    version,
    instructions: `Instructions for ${version}.`,
    guardrails: ['Verify evidence before acting.'],
    toolGuidance: { searchLogs: 'Search relevant logs.' },
    skills: [],
    memory: [],
  };
}

afterEach(async () => {
  await Promise.all(
    tempDirs.splice(0).map((dir) => rm(dir, { recursive: true, force: true })),
  );
});

describe('harness2-ts CLI', () => {
  it('prints usage for --help and no arguments', async () => {
    const help = createCollector();
    expect(await runCli(['--help'], help.io)).toBe(0);
    const helpText = help.stdout.join('\n');
    expect(helpText).toContain('Usage:');
    expect(helpText).toContain('harness2-ts demo');
    expect(helpText).toContain('harness2-ts inspect <storeDir> [domain]');
    expect(helpText).toContain('--help');

    const empty = createCollector();
    expect(await runCli([], empty.io)).toBe(0);
    expect(empty.stdout.join('\n')).toBe(formatUsage());
  });

  it('runs the deterministic demo command', async () => {
    const collector = createCollector();
    const code = await runCli(['demo'], collector.io);
    expect(code).toBe(0);
    const output = collector.stdout.join('\n');
    expect(output).toContain('=== harness2-ts deterministic demo ===');
    expect(output).toContain('[reference]');
    expect(output).toContain('[propose]');
    expect(output).toContain('[probe]');
    expect(output).toContain('[compose]');
    expect(output).toContain('[reflect]');
    expect(output).toContain('=== final: decision=adopt');
  });

  it('inspects persisted lessons and latest adopted harness for one domain', async () => {
    const storeDir = await makeTempDir();
    const store = new FsImprovementStore(storeDir);
    const lesson = makeLesson('lesson-support-task-1', 'support');
    const harness = makeHarness('1.0.2');
    await store.saveLessons([lesson]);
    await store.saveAdoptedHarness('support', 'task-1', harness);

    const collector = createCollector();
    const code = await runCli(['inspect', storeDir, 'support'], collector.io);
    expect(code).toBe(0);
    const output = collector.stdout.join('\n');
    expect(output).toContain(`Store: ${path.resolve(storeDir)}`);
    expect(output).toContain('=== domain: support ===');
    expect(output).toContain('Lessons (1):');
    expect(output).toContain('lesson-support-task-1');
    expect(output).toContain('Lesson summary for lesson-support-task-1.');
    expect(output).toContain('taskId=task-1');
    expect(output).toContain('Latest adopted harness (version 1.0.2):');
    expect(output).toContain('"version": "1.0.2"');
    expect(output).toContain('"searchLogs": "Search relevant logs."');
  });

  it('inspects all domains when no domain argument is provided', async () => {
    const storeDir = await makeTempDir();
    const store = new FsImprovementStore(storeDir);
    await store.saveLessons([
      makeLesson('lesson-support-1', 'support'),
      makeLesson('lesson-incident-1', 'incident-triage'),
    ]);
    await store.saveAdoptedHarness('incident-triage', 'inc-001', makeHarness('1.0.3'));

    const collector = createCollector();
    const code = await runCli(['inspect', storeDir], collector.io);
    expect(code).toBe(0);
    const output = collector.stdout.join('\n');
    expect(output).toContain('=== domain: incident-triage ===');
    expect(output).toContain('=== domain: support ===');
    expect(output).toContain('lesson-incident-1');
    expect(output).toContain('lesson-support-1');
    expect(output).toContain('Latest adopted harness (version 1.0.3):');
  });

  it('handles missing store directories, missing arguments, and unknown commands', async () => {
    const missingDir = path.join(os.tmpdir(), `harness2-ts-missing-${Date.now()}`);
    const missing = createCollector();
    expect(await runCli(['inspect', missingDir], missing.io)).toBe(1);
    expect(missing.stderr.join('\n')).toContain('Store directory not found');

    const noArg = createCollector();
    expect(await runCli(['inspect'], noArg.io)).toBe(1);
    expect(noArg.stderr.join('\n')).toContain('Missing <storeDir> argument');

    const unknown = createCollector();
    expect(await runCli(['nope'], unknown.io)).toBe(1);
    expect(unknown.stderr.join('\n')).toContain('Unknown command: nope');
  });
});
