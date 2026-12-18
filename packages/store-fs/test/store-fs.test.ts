import { mkdtemp, readFile, rm, writeFile } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import type { HarnessSurface, Lesson } from '@harness2-ts/core';
import {
  FsImprovementStore,
  isEvidenceGatedLesson,
  loadHarnessFile,
  saveHarnessFile,
} from '../src/index';

function makeLesson(overrides: Partial<Lesson> & { id: string; domain: string }): Lesson {
  return {
    scope: 'domain',
    summary: `Summary for ${overrides.id}`,
    evidence: { taskId: 'task-1', contrastSummary: 'Score improved from 0.30 to 0.80.' },
    ...overrides,
  };
}

function makeHarness(version: string, instructions = 'Harness instructions.'): HarnessSurface {
  return {
    version,
    instructions,
    guardrails: [`Guardrail for ${version}`],
    toolGuidance: { search: 'Search carefully.' },
    skills: [],
    memory: [],
  };
}

describe('FsImprovementStore', () => {
  let baseDir: string;
  let store: FsImprovementStore;

  beforeEach(async () => {
    baseDir = await mkdtemp(path.join(os.tmpdir(), 'harness2-ts-store-'));
    store = new FsImprovementStore(baseDir);
  });

  afterEach(async () => {
    await rm(baseDir, { recursive: true, force: true });
  });

  it('saves and loads lessons by domain in <baseDir>/<domain>/lessons.jsonl', async () => {
    const supportLesson = makeLesson({ id: 'support-1', domain: 'support' });
    const billingLesson = makeLesson({ id: 'billing-1', domain: 'billing' });

    await store.saveLessons([supportLesson, billingLesson]);

    expect(await store.getLessons('support')).toEqual([supportLesson]);
    expect(await store.getLessons('billing')).toEqual([billingLesson]);
    expect(await store.getLessons('unknown')).toEqual([]);

    const supportFile = await readFile(
      path.join(baseDir, 'support', 'lessons.jsonl'),
      'utf8',
    );
    expect(supportFile.trim().split('\n')).toHaveLength(1);
    expect(JSON.parse(supportFile.trim())).toEqual(supportLesson);

    const billingFile = await readFile(
      path.join(baseDir, 'billing', 'lessons.jsonl'),
      'utf8',
    );
    expect(JSON.parse(billingFile.trim())).toEqual(billingLesson);
  });

  it('deduplicates lessons by id when appending', async () => {
    const first = makeLesson({ id: 'dup-lesson', domain: 'support', summary: 'First version.' });
    const replacement = {
      ...first,
      summary: 'Replacement version that should be ignored.',
    };

    await store.saveLessons([first]);
    await store.saveLessons([replacement, first]);

    const lessons = await store.getLessons('support');
    expect(lessons).toHaveLength(1);
    expect(lessons[0]?.summary).toBe('First version.');

    const file = await readFile(path.join(baseDir, 'support', 'lessons.jsonl'), 'utf8');
    expect(file.trim().split('\n')).toHaveLength(1);
  });

  it('respects the limit parameter and returns the most recent lessons', async () => {
    const lessons = [1, 2, 3].map((index) =>
      makeLesson({ id: `lesson-${index}`, domain: 'support' }),
    );
    await store.saveLessons(lessons);

    expect((await store.getLessons('support')).map((lesson) => lesson.id)).toEqual([
      'lesson-1',
      'lesson-2',
      'lesson-3',
    ]);
    expect((await store.getLessons('support', 2)).map((lesson) => lesson.id)).toEqual([
      'lesson-2',
      'lesson-3',
    ]);
    expect(await store.getLessons('support', 10)).toHaveLength(3);
    expect(await store.getLessons('support', 0)).toEqual([]);
  });

  it('drops lessons missing evidence.taskId or evidence.contrastSummary', async () => {
    const valid = makeLesson({ id: 'valid', domain: 'support' });
    const whitespaceContrast = makeLesson({
      id: 'whitespace-contrast',
      domain: 'support',
      evidence: { taskId: 'task-1', contrastSummary: '   ' },
    });
    const whitespaceTask = makeLesson({
      id: 'whitespace-task',
      domain: 'support',
      evidence: { taskId: '  ', contrastSummary: 'Score improved.' },
    });
    const missingEvidence = {
      id: 'missing-evidence',
      domain: 'support',
      summary: 'No evidence object.',
    } as unknown as Lesson;
    const missingFields = {
      id: 'missing-fields',
      domain: 'support',
      summary: 'Evidence is empty.',
      evidence: {},
    } as unknown as Lesson;

    await store.saveLessons([
      valid,
      whitespaceContrast,
      whitespaceTask,
      missingEvidence,
      missingFields,
    ]);

    expect(await store.getLessons('support')).toEqual([valid]);
    const file = await readFile(path.join(baseDir, 'support', 'lessons.jsonl'), 'utf8');
    expect(file.trim().split('\n')).toHaveLength(1);

    expect(isEvidenceGatedLesson(valid)).toBe(true);
    expect(isEvidenceGatedLesson(whitespaceContrast)).toBe(false);
    expect(isEvidenceGatedLesson(whitespaceTask)).toBe(false);
    expect(isEvidenceGatedLesson(missingEvidence)).toBe(false);
    expect(isEvidenceGatedLesson(missingFields)).toBe(false);

    // Saving only invalid lessons should not create a lessons file.
    await store.saveLessons([whitespaceContrast]);
    await expect(
      readFile(path.join(baseDir, 'support', 'lessons.jsonl'), 'utf8'),
    ).resolves.toContain(valid.id);
  });

  it('saves adopted harnesses to harnesses.jsonl and latest-harness.json and retrieves the latest', async () => {
    expect(await store.getLatestHarness('support')).toBeNull();

    const first = makeHarness('1.0.0', 'First harness.');
    const second = makeHarness('1.0.1', 'Second harness.');

    await store.saveAdoptedHarness('support', 'task-1', first);
    expect(await store.getLatestHarness('support')).toEqual(first);

    const latestAfterFirst = JSON.parse(
      await readFile(path.join(baseDir, 'support', 'latest-harness.json'), 'utf8'),
    ) as HarnessSurface;
    expect(latestAfterFirst).toEqual(first);

    await store.saveAdoptedHarness('support', 'task-2', second);
    expect(await store.getLatestHarness('support')).toEqual(second);

    const latestAfterSecond = JSON.parse(
      await readFile(path.join(baseDir, 'support', 'latest-harness.json'), 'utf8'),
    ) as HarnessSurface;
    expect(latestAfterSecond).toEqual(second);

    const historyLines = (
      await readFile(path.join(baseDir, 'support', 'harnesses.jsonl'), 'utf8')
    )
      .trim()
      .split('\n');
    expect(historyLines).toHaveLength(2);
    expect(JSON.parse(historyLines[0] ?? '')).toEqual({
      domain: 'support',
      taskId: 'task-1',
      harness: first,
    });
    expect(JSON.parse(historyLines[1] ?? '')).toEqual({
      domain: 'support',
      taskId: 'task-2',
      harness: second,
    });

    // Other domains remain isolated.
    expect(await store.getLatestHarness('billing')).toBeNull();
  });

  it('saves and loads standalone harness.json files with validation', async () => {
    const harness = makeHarness('2.0.0', 'Standalone harness instructions.');
    const filePath = path.join(baseDir, 'config', 'nested', 'harness.json');

    await saveHarnessFile(filePath, harness);

    const raw = await readFile(filePath, 'utf8');
    expect(raw.endsWith('\n')).toBe(true);
    expect(raw).toContain('\n  "version": "2.0.0"');
    expect(JSON.parse(raw)).toEqual(harness);
    expect(await loadHarnessFile(filePath)).toEqual(harness);

    const invalidPath = path.join(baseDir, 'invalid-harness.json');
    await writeFile(invalidPath, JSON.stringify({ version: '1.0.0' }), 'utf8');
    await expect(loadHarnessFile(invalidPath)).rejects.toThrow();

    const malformedPath = path.join(baseDir, 'malformed-harness.json');
    await writeFile(malformedPath, '{not valid json', 'utf8');
    await expect(loadHarnessFile(malformedPath)).rejects.toThrow();

    const invalidHarness = { version: '1.0.0' } as unknown as HarnessSurface;
    await expect(
      saveHarnessFile(path.join(baseDir, 'rejected.json'), invalidHarness),
    ).rejects.toThrow();
  });

  it('supports an options object and rejects unsafe domain names', async () => {
    const optionsStore = new FsImprovementStore({ baseDir });
    await optionsStore.saveLessons([makeLesson({ id: 'options-lesson', domain: 'ops' })]);
    expect(await optionsStore.getLessons('ops')).toHaveLength(1);

    await expect(store.getLessons('../escape')).rejects.toThrow(/Invalid domain/);
    await expect(store.saveLessons([makeLesson({ id: 'bad', domain: 'a/b' })])).rejects.toThrow(
      /Invalid domain/,
    );
  });
});
