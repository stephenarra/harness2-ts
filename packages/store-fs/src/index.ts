import { appendFile, mkdir, readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import {
  HarnessSurfaceSchema,
  type HarnessSurface,
  type ImprovementStore,
  type Lesson,
} from '@harness2-ts/core';

export type FsImprovementStoreOptions = {
  baseDir: string;
};

function isObjectRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isNotFoundError(error: unknown): boolean {
  return isObjectRecord(error) && error.code === 'ENOENT';
}

function parseJsonValue(text: string): unknown {
  try {
    return JSON.parse(text) as unknown;
  } catch {
    return null;
  }
}

/** Read and validate a standalone `harness.json` file. */
export async function loadHarnessFile(filePath: string): Promise<HarnessSurface> {
  const content = await readFile(filePath, 'utf8');
  const parsed = JSON.parse(content) as unknown;
  return HarnessSurfaceSchema.parse(parsed);
}

/** Validate and write a pretty-printed standalone `harness.json` file. */
export async function saveHarnessFile(filePath: string, harness: HarnessSurface): Promise<void> {
  const validated = HarnessSurfaceSchema.parse(harness);
  await mkdir(path.dirname(filePath), { recursive: true });
  await writeFile(filePath, `${JSON.stringify(validated, null, 2)}\n`, 'utf8');
}

/**
 * Evidence gate shared by save/load: a lesson must have a non-empty
 * `evidence.taskId` and a non-empty `evidence.contrastSummary`.
 */
export function isEvidenceGatedLesson(lesson: unknown): lesson is Lesson {
  if (!isObjectRecord(lesson)) return false;
  if (typeof lesson.id !== 'string' || lesson.id.trim().length === 0) return false;
  if (typeof lesson.domain !== 'string' || lesson.domain.trim().length === 0) return false;
  const evidence = lesson.evidence;
  if (!isObjectRecord(evidence)) return false;
  const taskId = typeof evidence.taskId === 'string' ? evidence.taskId.trim() : '';
  const contrastSummary =
    typeof evidence.contrastSummary === 'string' ? evidence.contrastSummary.trim() : '';
  return taskId.length > 0 && contrastSummary.length > 0;
}

function assertValidDomain(domain: string): string {
  if (typeof domain !== 'string') {
    throw new TypeError('domain must be a string');
  }
  const trimmed = domain.trim();
  if (trimmed.length === 0) {
    throw new Error('domain must not be empty');
  }
  if (
    trimmed === '.' ||
    trimmed === '..' ||
    trimmed.includes('/') ||
    trimmed.includes('\\') ||
    trimmed.includes('\0') ||
    trimmed.includes('..')
  ) {
    throw new Error(`Invalid domain for filesystem store: ${domain}`);
  }
  return trimmed;
}

export class FsImprovementStore implements ImprovementStore {
  readonly baseDir: string;

  constructor(baseDir: string | FsImprovementStoreOptions) {
    const dir = typeof baseDir === 'string' ? baseDir : baseDir?.baseDir;
    if (typeof dir !== 'string' || dir.trim().length === 0) {
      throw new Error('FsImprovementStore requires a non-empty baseDir');
    }
    this.baseDir = dir;
  }

  private domainDir(domain: string): string {
    return path.join(this.baseDir, assertValidDomain(domain));
  }

  private lessonsPath(domain: string): string {
    return path.join(this.domainDir(domain), 'lessons.jsonl');
  }

  private harnessesPath(domain: string): string {
    return path.join(this.domainDir(domain), 'harnesses.jsonl');
  }

  private latestHarnessPath(domain: string): string {
    return path.join(this.domainDir(domain), 'latest-harness.json');
  }

  private async readLines(filePath: string): Promise<string[]> {
    try {
      const content = await readFile(filePath, 'utf8');
      return content.split(/\r?\n/).filter((line) => line.trim().length > 0);
    } catch (error) {
      if (isNotFoundError(error)) return [];
      throw error;
    }
  }

  async getLessons(domain: string, limit?: number): Promise<Lesson[]> {
    const safeDomain = assertValidDomain(domain);
    const lines = await this.readLines(this.lessonsPath(safeDomain));
    const lessons: Lesson[] = [];
    const seenIds = new Set<string>();

    for (const line of lines) {
      const parsed = parseJsonValue(line);
      if (!isEvidenceGatedLesson(parsed)) continue;
      const id = parsed.id.trim();
      if (seenIds.has(id)) continue;
      seenIds.add(id);
      lessons.push(parsed);
    }

    if (limit === undefined) return lessons;
    if (!Number.isFinite(limit) || limit <= 0) return [];
    const count = Math.floor(limit);
    return lessons.slice(-count);
  }

  async saveLessons(lessons: Lesson[]): Promise<void> {
    if (!Array.isArray(lessons)) {
      throw new TypeError('lessons must be an array');
    }

    // Drop anything missing evidence.taskId or evidence.contrastSummary.
    const gated = lessons.filter((lesson) => isEvidenceGatedLesson(lesson));
    if (gated.length === 0) return;

    const byDomain = new Map<string, Lesson[]>();
    for (const lesson of gated) {
      const domain = assertValidDomain(lesson.domain);
      const list = byDomain.get(domain) ?? [];
      if (!list.some((existing) => existing.id === lesson.id)) {
        list.push(lesson);
      }
      byDomain.set(domain, list);
    }

    for (const [domain, newLessons] of byDomain) {
      const filePath = this.lessonsPath(domain);
      const lines = await this.readLines(filePath);
      const merged: Lesson[] = [];
      const seenIds = new Set<string>();

      for (const line of lines) {
        const parsed = parseJsonValue(line);
        if (!isObjectRecord(parsed)) continue;
        const id = typeof parsed.id === 'string' ? parsed.id : '';
        if (id.length === 0 || seenIds.has(id)) continue;
        seenIds.add(id);
        merged.push(parsed as Lesson);
      }

      for (const lesson of newLessons) {
        if (seenIds.has(lesson.id)) continue;
        seenIds.add(lesson.id);
        merged.push(lesson);
      }

      await mkdir(path.dirname(filePath), { recursive: true });
      const content = merged.map((lesson) => JSON.stringify(lesson)).join('\n');
      await writeFile(filePath, content.length > 0 ? `${content}\n` : '', 'utf8');
    }
  }

  async saveAdoptedHarness(domain: string, taskId: string, harness: HarnessSurface): Promise<void> {
    const safeDomain = assertValidDomain(domain);
    if (!isObjectRecord(harness)) {
      throw new TypeError('harness must be an object');
    }
    const dir = this.domainDir(safeDomain);
    await mkdir(dir, { recursive: true });

    const record = { domain: safeDomain, taskId, harness };
    await appendFile(this.harnessesPath(safeDomain), `${JSON.stringify(record)}\n`, 'utf8');
    await writeFile(
      this.latestHarnessPath(safeDomain),
      `${JSON.stringify(harness, null, 2)}\n`,
      'utf8',
    );
  }

  async getLatestHarness(domain: string): Promise<HarnessSurface | null> {
    const safeDomain = assertValidDomain(domain);
    const latestPath = this.latestHarnessPath(safeDomain);

    let latestRaw = '';
    try {
      latestRaw = await readFile(latestPath, 'utf8');
    } catch (error) {
      if (!isNotFoundError(error)) throw error;
    }
    if (latestRaw.length > 0) {
      const parsed = parseJsonValue(latestRaw);
      if (isObjectRecord(parsed)) return parsed as HarnessSurface;
    }

    // Fallback to the last valid record in harnesses.jsonl.
    const lines = await this.readLines(this.harnessesPath(safeDomain));
    for (let index = lines.length - 1; index >= 0; index -= 1) {
      const line = lines[index];
      if (!line) continue;
      const parsed = parseJsonValue(line);
      if (!isObjectRecord(parsed)) continue;
      if (isObjectRecord(parsed.harness)) return parsed.harness as HarnessSurface;
      if (typeof parsed.version === 'string') return parsed as HarnessSurface;
    }
    return null;
  }
}
