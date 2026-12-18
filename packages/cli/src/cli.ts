#!/usr/bin/env node
import { realpathSync } from 'node:fs';
import { readdir } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { runDeterministicDemo } from '@harness2-ts/core';
import { FsImprovementStore } from '@harness2-ts/store-fs';

export type CliIo = {
  stdout: (line: string) => void;
  stderr?: (line: string) => void;
};

const defaultIo: CliIo = {
  stdout: (line) => console.log(line),
  stderr: (line) => console.error(line),
};

export function formatUsage(): string {
  return [
    'harness2-ts — Propose–Probe–Compose agent harnessing',
    '',
    'Usage:',
    '  harness2-ts demo',
    '      Run the credential-free deterministic Propose -> Probe -> Compose -> Reflect demo.',
    '',
    '  harness2-ts inspect <storeDir> [domain]',
    '      Print persisted lessons and the latest adopted harness from FsImprovementStore.',
    '      When [domain] is omitted, every domain directory in <storeDir> is inspected.',
    '',
    '  harness2-ts --help',
    '      Show this usage message.',
    '',
    'Examples:',
    '  harness2-ts demo',
    '  harness2-ts inspect ./.harness-store incident-triage',
    '  pnpm --filter incident-triage run optimize -- --demo',
  ].join('\n');
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function isNotFoundError(error: unknown): boolean {
  return (
    typeof error === 'object' &&
    error !== null &&
    (error as { code?: unknown }).code === 'ENOENT'
  );
}

async function listDomainDirs(storeDir: string): Promise<string[]> {
  const entries = await readdir(storeDir, { withFileTypes: true });
  return entries
    .filter((entry) => entry.isDirectory() && !entry.name.startsWith('.'))
    .map((entry) => entry.name)
    .sort();
}

export async function inspectStore(
  storeDirInput: string,
  domainArg: string | undefined,
  io: CliIo = defaultIo,
): Promise<number> {
  const storeDir = path.resolve(storeDirInput);
  const store = new FsImprovementStore(storeDir);
  const stderr = io.stderr ?? io.stdout;

  let domains: string[];
  if (domainArg !== undefined && domainArg.trim().length > 0) {
    domains = [domainArg.trim()];
  } else {
    try {
      domains = await listDomainDirs(storeDir);
    } catch (error) {
      if (isNotFoundError(error)) {
        stderr(`Store directory not found: ${storeDir}`);
        return 1;
      }
      stderr(`Failed to read store directory ${storeDir}: ${errorMessage(error)}`);
      return 1;
    }
  }

  io.stdout(`Store: ${storeDir}`);
  if (domains.length === 0) {
    io.stdout('No persisted domains found.');
    return 0;
  }

  for (const domain of domains) {
    let lessons: Awaited<ReturnType<FsImprovementStore['getLessons']>>;
    let latest: Awaited<ReturnType<FsImprovementStore['getLatestHarness']>>;
    try {
      lessons = await store.getLessons(domain);
      latest = await store.getLatestHarness(domain);
    } catch (error) {
      stderr(`Skipping domain "${domain}": ${errorMessage(error)}`);
      continue;
    }

    io.stdout('');
    io.stdout(`=== domain: ${domain} ===`);
    io.stdout(`Lessons (${lessons.length}):`);
    if (lessons.length === 0) {
      io.stdout('  (none)');
    }
    lessons.forEach((lesson, index) => {
      io.stdout(`  ${index + 1}. ${lesson.id}`);
      const summary = lesson.summary ?? lesson.lesson ?? lesson.hypothesis ?? '(no summary)';
      io.stdout(`     summary: ${summary}`);
      io.stdout(
        `     evidence: taskId=${lesson.evidence.taskId} contrast="${lesson.evidence.contrastSummary}"`,
      );
      const meta = [
        lesson.scope ? `scope=${lesson.scope}` : undefined,
        lesson.patchId ? `patch=${lesson.patchId}` : undefined,
        lesson.tags && lesson.tags.length > 0 ? `tags=${lesson.tags.join(',')}` : undefined,
      ]
        .filter((item): item is string => item !== undefined)
        .join(' ');
      if (meta.length > 0) io.stdout(`     ${meta}`);
    });

    if (latest) {
      io.stdout(`Latest adopted harness (version ${latest.version}):`);
      for (const line of JSON.stringify(latest, null, 2).split('\n')) {
        io.stdout(`  ${line}`);
      }
    } else {
      io.stdout('Latest adopted harness: (none)');
    }
  }

  return 0;
}

export async function runCli(
  argv: readonly string[],
  io: CliIo = defaultIo,
): Promise<number> {
  const stderr = io.stderr ?? io.stdout;
  const [command, ...rest] = argv;

  if (!command || command === '--help' || command === '-h' || command === 'help') {
    io.stdout(formatUsage());
    return 0;
  }

  if (command === '--version' || command === '-v') {
    io.stdout('harness2-ts 0.1.0');
    return 0;
  }

  if (command === 'demo') {
    if (rest.includes('--help') || rest.includes('-h')) {
      io.stdout('Usage: harness2-ts demo\n\nRuns the credential-free deterministic harness2-ts demo.');
      return 0;
    }
    try {
      await runDeterministicDemo({ log: (line) => io.stdout(line) });
      return 0;
    } catch (error) {
      stderr(`Demo failed: ${errorMessage(error)}`);
      return 1;
    }
  }

  if (command === 'inspect') {
    if (rest.includes('--help') || rest.includes('-h')) {
      io.stdout(
        'Usage: harness2-ts inspect <storeDir> [domain]\n\nPrints persisted lessons and the latest adopted harness from FsImprovementStore.',
      );
      return 0;
    }
    const storeDir = rest[0];
    if (!storeDir) {
      stderr(`Missing <storeDir> argument.\n\n${formatUsage()}`);
      return 1;
    }
    const domain = rest[1];
    try {
      return await inspectStore(storeDir, domain, io);
    } catch (error) {
      stderr(`Inspect failed: ${errorMessage(error)}`);
      return 1;
    }
  }

  stderr(`Unknown command: ${command}\n\n${formatUsage()}`);
  return 1;
}

function isMainModule(): boolean {
  const entry = process.argv[1];
  if (!entry) return false;
  try {
    return realpathSync(entry) === realpathSync(fileURLToPath(import.meta.url));
  } catch {
    return false;
  }
}

if (isMainModule()) {
  runCli(process.argv.slice(2))
    .then((code) => {
      if (code !== 0) process.exitCode = code;
    })
    .catch((error: unknown) => {
      console.error(errorMessage(error));
      process.exitCode = 1;
    });
}
