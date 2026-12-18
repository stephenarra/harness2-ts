import { createHash } from 'node:crypto';
import { AsyncLocalStorage } from 'node:async_hooks';
import {
  copyFile,
  mkdir,
  mkdtemp,
  readdir,
  readFile,
  readlink,
  rm,
  symlink,
} from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import type {
  ExecutionContext,
  ExecutionPhase,
  ProbeIsolation,
  ProbeIsolationMeta,
  ProbeIsolationRunContext,
  ToolExecutor,
} from './types';

/* -------------------------------------------------------------------------- */
/*                             Canonical arguments                            */
/* -------------------------------------------------------------------------- */

function isPlainObject(value: unknown): value is Record<string, unknown> {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return false;
  const prototype = Object.getPrototypeOf(value);
  return prototype === Object.prototype || prototype === null;
}

function canonicalValue(value: unknown, seen: WeakSet<object>): unknown {
  if (value === null) return null;

  const valueType = typeof value;
  if (valueType === 'string' || valueType === 'boolean') return value;
  if (valueType === 'number') return Number.isFinite(value as number) ? value : String(value);
  if (valueType === 'bigint') return (value as bigint).toString();
  if (valueType === 'undefined') return { $undefined: true };
  if (valueType === 'function') return { $function: (value as { name?: string }).name ?? '' };
  if (valueType === 'symbol') return { $symbol: String(value) };

  const objectValue = value as object;
  if (seen.has(objectValue)) return '[Circular]';
  seen.add(objectValue);

  try {
    if (Array.isArray(objectValue)) {
      return objectValue.map((item) => canonicalValue(item, seen));
    }
    if (objectValue instanceof Date) {
      return { $date: objectValue.toISOString() };
    }
    if (objectValue instanceof RegExp) {
      return { $regexp: objectValue.toString() };
    }
    if (objectValue instanceof Map) {
      const entries = [...objectValue.entries()].map(([key, entryValue]) => [
        canonicalValue(key, seen),
        canonicalValue(entryValue, seen),
      ]);
      entries.sort((left, right) => JSON.stringify(left[0]).localeCompare(JSON.stringify(right[0])));
      return { $map: entries };
    }
    if (objectValue instanceof Set) {
      const values = [...objectValue.values()].map((entry) => canonicalValue(entry, seen));
      values.sort((left, right) => JSON.stringify(left).localeCompare(JSON.stringify(right)));
      return { $set: values };
    }
    if (isPlainObject(objectValue)) {
      const sorted: Record<string, unknown> = {};
      const keys = Object.keys(objectValue).sort();
      for (const key of keys) {
        sorted[key] = canonicalValue(objectValue[key], seen);
      }
      return sorted;
    }
    // Fall back to sorted own enumerable properties for other object types.
    const sorted: Record<string, unknown> = {};
    const keys = Object.keys(objectValue as Record<string, unknown>).sort();
    for (const key of keys) {
      sorted[key] = canonicalValue((objectValue as Record<string, unknown>)[key], seen);
    }
    return sorted;
  } finally {
    seen.delete(objectValue);
  }
}

/**
 * Serialize tool arguments into a stable string with recursively sorted object
 * keys so equivalent call shapes produce identical cache keys.
 */
export function canonicalizeArgs(args: unknown): string {
  try {
    const normalized = args === undefined ? {} : canonicalValue(args, new WeakSet<object>());
    return JSON.stringify(normalized);
  } catch {
    return String(args);
  }
}

export const canonicalizeArguments = canonicalizeArgs;
export const stableStringify = canonicalizeArgs;

function cacheKey(toolName: string, args: unknown): string {
  return `${toolName}\u0000${canonicalizeArgs(args)}`;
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

function cloneValue<T>(value: T): T {
  if (value === null || typeof value !== 'object') return value;
  try {
    return structuredClone(value);
  } catch {
    try {
      return JSON.parse(JSON.stringify(value)) as T;
    } catch {
      return value;
    }
  }
}

function inferPhase(meta: Partial<ProbeIsolationMeta> | undefined): ExecutionPhase {
  if (meta?.phase === 'reference' || meta?.phase === 'probe') return meta.phase;
  if (meta?.patchId === 'reference' || meta?.patchId === 'baseline') return 'reference';
  return 'probe';
}

/* -------------------------------------------------------------------------- */
/*                            ToolReplayIsolation                             */
/* -------------------------------------------------------------------------- */

export type ToolReplayIsolationOptions = {
  /** Tools that are safe to replay/call live during probes. */
  readOnlyTools?: string[];
  /** Tools that must be intercepted by dryRun during probes. */
  mutatingTools?: string[];
  /** Custom predicate returning true when a tool mutates external state. */
  isMutating?: (toolName: string) => boolean;
  /** Replay cached reference responses during probes. Defaults to true. */
  replayReadOnly?: boolean;
  /** Handler invoked for mutating tools during probe runs. */
  dryRun?: (toolName: string, args: unknown) => Promise<unknown> | unknown;
};

export type RecordedToolCall = {
  toolName: string;
  tool: string;
  args: unknown;
  arguments: unknown;
  canonicalArgs: string;
  result?: unknown;
  error?: string;
  phase: ExecutionPhase;
  patchId?: string;
  taskId?: string;
  iteration?: number;
  index?: number;
};

export type InterceptedDryRun = {
  toolName: string;
  tool: string;
  args: unknown;
  arguments: unknown;
  canonicalArgs: string;
  result: unknown;
  patchId?: string;
  taskId?: string;
  iteration?: number;
  index?: number;
};

export type ReplayedToolCall = {
  toolName: string;
  tool: string;
  args: unknown;
  arguments: unknown;
  canonicalArgs: string;
  result?: unknown;
  error?: string;
  patchId?: string;
  taskId?: string;
  iteration?: number;
  index?: number;
};

type CacheEntry = {
  result?: unknown;
  error?: string;
};

type ReplayStore = {
  phase: ExecutionPhase;
  meta: ProbeIsolationMeta;
  probeCache: Map<string, CacheEntry>;
};

/**
 * Probe isolation that records real tool calls during the reference run and
 * either replays read-only responses or dry-runs mutating tools during probes.
 */
export class ToolReplayIsolation implements ProbeIsolation {
  readonly name = 'tool-replay';

  private readonly readOnlyTools: Set<string> | undefined;
  private readonly mutatingTools: Set<string> | undefined;
  private readonly isMutatingPredicate: ((toolName: string) => boolean) | undefined;
  private readonly replayReadOnly: boolean;
  private readonly dryRunHandler: (toolName: string, args: unknown) => Promise<unknown> | unknown;

  private readonly cache = new Map<string, CacheEntry>();
  private readonly recordedCalls: RecordedToolCall[] = [];
  private readonly interceptedDryRuns: InterceptedDryRun[] = [];
  private readonly replayedCalls: ReplayedToolCall[] = [];
  private readonly storage = new AsyncLocalStorage<ReplayStore>();

  constructor(options: ToolReplayIsolationOptions = {}) {
    this.readOnlyTools = options.readOnlyTools ? new Set(options.readOnlyTools) : undefined;
    this.mutatingTools = options.mutatingTools ? new Set(options.mutatingTools) : undefined;
    this.isMutatingPredicate = options.isMutating;
    this.replayReadOnly = options.replayReadOnly ?? true;
    this.dryRunHandler =
      options.dryRun ??
      ((toolName, args) => ({
        dryRun: true,
        toolName,
        args,
      }));
  }

  /** True when the named tool should be intercepted during probe runs. */
  isMutating(toolName: string): boolean {
    if (this.isMutatingPredicate) return Boolean(this.isMutatingPredicate(toolName));
    if (this.mutatingTools?.has(toolName)) return true;
    if (this.readOnlyTools?.has(toolName)) return false;
    if (this.mutatingTools) return false;
    if (this.readOnlyTools) return true;
    return false;
  }

  private resolvePhase(meta: ProbeIsolationMeta | undefined, store: ReplayStore | undefined): ExecutionPhase {
    if (meta?.phase === 'reference' || meta?.phase === 'probe') return meta.phase;
    if (store) return store.phase;
    if (!meta) return 'reference';
    return inferPhase(meta);
  }

  /**
   * Run a block of work under isolation. Supports both run-level invocations
   * (no `meta.toolName`) and tool-level invocations (when `meta.toolName` is
   * provided, `work` is treated as the real tool execution).
   */
  async run<T>(
    work: (context: ProbeIsolationRunContext) => Promise<T> | T,
    meta: ProbeIsolationMeta,
  ): Promise<T> {
    const rawMeta = meta as ProbeIsolationMeta & {
      tool?: unknown;
      arguments?: unknown;
      input?: unknown;
    };
    const toolName =
      typeof rawMeta.toolName === 'string'
        ? rawMeta.toolName
        : typeof rawMeta.tool === 'string'
          ? rawMeta.tool
          : undefined;
    if (toolName) {
      const args =
        rawMeta.args !== undefined
          ? rawMeta.args
          : rawMeta.arguments !== undefined
            ? rawMeta.arguments
            : rawMeta.input;
      const toolContext: ProbeIsolationRunContext = {
        meta,
        phase: this.resolvePhase(meta, this.storage.getStore()),
        context: meta.context,
        workspaceDir: meta.workspaceDir,
      };
      return this.executeInternal(toolName, args, () => work(toolContext), meta);
    }

    const phase = inferPhase(meta);
    const store: ReplayStore = {
      phase,
      meta,
      probeCache: new Map<string, CacheEntry>(),
    };
    const executeTool: ToolExecutor = (toolName, args, execute) =>
      this.executeInternal(toolName, args, execute, meta);
    const context: ProbeIsolationRunContext = {
      meta,
      phase,
      context: meta.context,
      workspaceDir: meta.workspaceDir,
      executeTool,
      runTool: executeTool,
      callTool: executeTool,
      invokeTool: executeTool,
    };
    return this.storage.run(store, async () => await work(context));
  }

  private async executeInternal<T>(
    toolName: string,
    args: unknown,
    execute: () => Promise<T> | T,
    meta?: ProbeIsolationMeta,
  ): Promise<T> {
    const store = this.storage.getStore();
    const phase = this.resolvePhase(meta, store);
    const effectiveMeta: ProbeIsolationMeta =
      meta ??
      store?.meta ?? {
        taskId: '',
        patchId: phase === 'reference' ? 'reference' : 'probe',
        iteration: 0,
        index: 0,
        phase,
      };
    const canonicalArgs = canonicalizeArgs(args);
    const key = `${toolName}\u0000${canonicalArgs}`;

    if (phase === 'reference') {
      const record: RecordedToolCall = {
        toolName,
        tool: toolName,
        args,
        arguments: args,
        canonicalArgs,
        phase,
        patchId: effectiveMeta.patchId,
        taskId: effectiveMeta.taskId,
        iteration: effectiveMeta.iteration,
        index: effectiveMeta.index,
      };
      this.recordedCalls.push(record);
      try {
        const result = await execute();
        record.result = result;
        this.cache.set(key, { result: cloneValue(result) });
        return result;
      } catch (error) {
        const message = errorMessage(error);
        record.error = message;
        this.cache.set(key, { error: message });
        throw error;
      }
    }

    if (this.isMutating(toolName)) {
      const result = await this.dryRunHandler(toolName, args);
      this.interceptedDryRuns.push({
        toolName,
        tool: toolName,
        args,
        arguments: args,
        canonicalArgs,
        result,
        patchId: effectiveMeta.patchId,
        taskId: effectiveMeta.taskId,
        iteration: effectiveMeta.iteration,
        index: effectiveMeta.index,
      });
      return result as T;
    }

    if (this.replayReadOnly) {
      const cached = store?.probeCache.get(key) ?? this.cache.get(key);
      if (cached) {
        if (cached.error !== undefined) {
          const replayError = new Error(cached.error);
          this.replayedCalls.push({
            toolName,
            tool: toolName,
            args,
            arguments: args,
            canonicalArgs,
            error: cached.error,
            patchId: effectiveMeta.patchId,
            taskId: effectiveMeta.taskId,
            iteration: effectiveMeta.iteration,
            index: effectiveMeta.index,
          });
          throw replayError;
        }
        const replayed = cloneValue(cached.result);
        this.replayedCalls.push({
          toolName,
          tool: toolName,
          args,
          arguments: args,
          canonicalArgs,
          result: replayed,
          patchId: effectiveMeta.patchId,
          taskId: effectiveMeta.taskId,
          iteration: effectiveMeta.iteration,
          index: effectiveMeta.index,
        });
        return replayed as T;
      }
    }

    const result = await execute();
    if (this.replayReadOnly && store) {
      // Cache only within this probe so candidates never mutate the shared cache.
      store.probeCache.set(key, { result: cloneValue(result) });
    }
    return result;
  }

  /** Execute a tool through record/replay/dry-run logic. */
  async executeTool<T>(
    toolName: string,
    args: unknown,
    execute: () => Promise<T> | T,
    meta?: ProbeIsolationMeta,
  ): Promise<T> {
    return this.executeInternal(toolName, args, execute, meta);
  }

  async execute<T>(
    toolName: string,
    args: unknown,
    execute: () => Promise<T> | T,
    meta?: ProbeIsolationMeta,
  ): Promise<T> {
    return this.executeInternal(toolName, args, execute, meta);
  }

  async runTool<T>(
    toolName: string,
    args: unknown,
    execute: () => Promise<T> | T,
    meta?: ProbeIsolationMeta,
  ): Promise<T> {
    return this.executeInternal(toolName, args, execute, meta);
  }

  async callTool<T>(
    toolName: string,
    args: unknown,
    execute: () => Promise<T> | T,
    meta?: ProbeIsolationMeta,
  ): Promise<T> {
    return this.executeInternal(toolName, args, execute, meta);
  }

  async invokeTool<T>(
    toolName: string,
    args: unknown,
    execute: () => Promise<T> | T,
    meta?: ProbeIsolationMeta,
  ): Promise<T> {
    return this.executeInternal(toolName, args, execute, meta);
  }

  async invoke<T>(
    toolName: string,
    args: unknown,
    execute: () => Promise<T> | T,
    meta?: ProbeIsolationMeta,
  ): Promise<T> {
    return this.executeInternal(toolName, args, execute, meta);
  }

  /** Wrap a tool execute function so all calls flow through isolation. */
  wrapTool<TArgs = unknown, TResult = unknown>(
    toolName: string,
    execute: (args: TArgs, ...rest: any[]) => Promise<TResult> | TResult,
  ): (args: TArgs, ...rest: any[]) => Promise<TResult> {
    return (args: TArgs, ...rest: any[]) =>
      this.executeInternal(toolName, args, () => execute(args, ...rest));
  }

  wrap<TArgs = unknown, TResult = unknown>(
    toolName: string,
    execute: (args: TArgs, ...rest: any[]) => Promise<TResult> | TResult,
  ): (args: TArgs, ...rest: any[]) => Promise<TResult> {
    return this.wrapTool(toolName, execute);
  }

  /** Wrap every tool's `execute` function in a tool map/object. */
  wrapTools<T extends Record<string, any>>(tools: T): T {
    if (!tools || typeof tools !== 'object') return tools;
    const wrapped: Record<string, any> = {};
    for (const [toolName, tool] of Object.entries(tools)) {
      if (tool && typeof tool === 'object' && typeof tool.execute === 'function') {
        wrapped[toolName] = {
          ...tool,
          execute: this.wrapTool(toolName, tool.execute.bind(tool)),
        };
      } else {
        wrapped[toolName] = tool;
      }
    }
    return wrapped as T;
  }

  /** All tool calls observed and recorded during reference runs. */
  getRecordedCalls(): RecordedToolCall[] {
    return [...this.recordedCalls];
  }

  /** Mutating tool calls intercepted by dryRun during probe runs. */
  getInterceptedDryRuns(): InterceptedDryRun[] {
    return [...this.interceptedDryRuns];
  }

  /** Read-only probe calls satisfied from the recorded reference cache. */
  getReplayedCalls(): ReplayedToolCall[] {
    return [...this.replayedCalls];
  }

  /** Look up the most recently recorded entry for a tool/args pair. */
  getCachedResult(toolName: string, args: unknown): CacheEntry | undefined {
    const entry = this.cache.get(cacheKey(toolName, args));
    return entry ? { ...entry, result: cloneValue(entry.result) } : undefined;
  }

  /** Remove all recorded calls, cached responses, replays, and dry runs. */
  reset(): void {
    this.cache.clear();
    this.recordedCalls.length = 0;
    this.interceptedDryRuns.length = 0;
    this.replayedCalls.length = 0;
  }
}

/* -------------------------------------------------------------------------- */
/*                            WorkspaceIsolation                              */
/* -------------------------------------------------------------------------- */

export type WorkspaceIsolationOptions = {
  /** Source workspace directory to copy for isolated probe executions. */
  sourceDir: string;
  /** Prefix passed to mkdtemp. Defaults to `harness-probe-`. */
  tempPrefix?: string;
  /** Path segments/globs to skip while copying/snapshotting. */
  ignore?: string[];
};

export type FileDiffSummary = {
  created: string[];
  modified: string[];
  deleted: string[];
};

export type WorkspaceDiff = FileDiffSummary;

const DEFAULT_IGNORE = ['node_modules', '.git'];

function escapeRegExp(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function globToRegExp(pattern: string): RegExp {
  let regex = '';
  for (let index = 0; index < pattern.length; index += 1) {
    const char = pattern[index] as string;
    if (char === '*') {
      if (pattern[index + 1] === '*') {
        regex += '.*';
        index += 1;
      } else {
        regex += '[^/]*';
      }
    } else if (char === '?') {
      regex += '[^/]';
    } else {
      regex += escapeRegExp(char);
    }
  }
  return new RegExp(`^${regex}$`);
}

function createIgnoreMatcher(patterns: readonly string[]): (relativePath: string, name: string) => boolean {
  const normalized = patterns
    .map((pattern) => pattern.trim().replace(/\\/g, '/').replace(/^\.?\//, '').replace(/\/+$/, ''))
    .filter((pattern) => pattern.length > 0);
  if (normalized.length === 0) return () => false;

  const rules = normalized.map((pattern) => ({
    pattern,
    hasGlob: /[*?]/.test(pattern),
    hasSlash: pattern.includes('/'),
    regex: globToRegExp(pattern),
  }));

  return (relativePath: string, name: string): boolean => {
    for (const rule of rules) {
      if (rule.hasGlob) {
        if (rule.hasSlash) {
          if (rule.regex.test(relativePath)) return true;
        } else if (rule.regex.test(name)) {
          return true;
        }
        continue;
      }
      if (rule.hasSlash) {
        if (relativePath === rule.pattern || relativePath.startsWith(`${rule.pattern}/`)) return true;
      } else if (name === rule.pattern || relativePath.split('/').includes(rule.pattern)) {
        return true;
      }
    }
    return false;
  };
}

async function copyDirectoryContents(
  sourceRoot: string,
  destinationRoot: string,
  isIgnored: (relativePath: string, name: string) => boolean,
): Promise<void> {
  const walk = async (sourceDir: string, destinationDir: string, relativeBase: string): Promise<void> => {
    const entries = await readdir(sourceDir, { withFileTypes: true });
    for (const entry of entries) {
      const relativePath = relativeBase ? `${relativeBase}/${entry.name}` : entry.name;
      if (isIgnored(relativePath, entry.name)) continue;
      const sourcePath = path.join(sourceDir, entry.name);
      const destinationPath = path.join(destinationDir, entry.name);
      if (entry.isDirectory()) {
        await mkdir(destinationPath, { recursive: true });
        await walk(sourcePath, destinationPath, relativePath);
      } else if (entry.isSymbolicLink()) {
        const target = await readlink(sourcePath);
        await symlink(target, destinationPath);
      } else if (entry.isFile()) {
        await copyFile(sourcePath, destinationPath);
      }
    }
  };

  await mkdir(destinationRoot, { recursive: true });
  await walk(sourceRoot, destinationRoot, '');
}

async function snapshotDirectory(
  rootDir: string,
  isIgnored: (relativePath: string, name: string) => boolean,
): Promise<Map<string, string>> {
  const snapshot = new Map<string, string>();

  const walk = async (dir: string, relativeBase: string): Promise<void> => {
    const entries = await readdir(dir, { withFileTypes: true });
    entries.sort((left, right) => left.name.localeCompare(right.name));
    for (const entry of entries) {
      const relativePath = relativeBase ? `${relativeBase}/${entry.name}` : entry.name;
      if (isIgnored(relativePath, entry.name)) continue;
      const fullPath = path.join(dir, entry.name);
      if (entry.isDirectory()) {
        await walk(fullPath, relativePath);
      } else if (entry.isSymbolicLink()) {
        const target = await readlink(fullPath);
        snapshot.set(relativePath, `symlink:${target}`);
      } else if (entry.isFile()) {
        const contents = await readFile(fullPath);
        snapshot.set(relativePath, createHash('sha256').update(contents).digest('hex'));
      }
    }
  };

  await walk(rootDir, '');
  return snapshot;
}

function diffSnapshots(
  before: Map<string, string>,
  after: Map<string, string>,
): FileDiffSummary {
  const created: string[] = [];
  const modified: string[] = [];
  const deleted: string[] = [];

  for (const [filePath, hash] of after) {
    const previous = before.get(filePath);
    if (previous === undefined) {
      created.push(filePath);
    } else if (previous !== hash) {
      modified.push(filePath);
    }
  }
  for (const filePath of before.keys()) {
    if (!after.has(filePath)) deleted.push(filePath);
  }

  created.sort();
  modified.sort();
  deleted.sort();
  return { created, modified, deleted };
}

/**
 * Probe isolation that gives every probe its own copied workspace directory,
 * captures file diffs relative to the source workspace, and always removes the
 * temporary directory afterwards.
 */
export class WorkspaceIsolation implements ProbeIsolation {
  readonly name = 'workspace';

  private readonly sourceDir: string;
  private readonly tempPrefix: string;
  private readonly isIgnored: (relativePath: string, name: string) => boolean;
  private readonly probeDiffs = new Map<string, FileDiffSummary>();
  private readonly probeWorkspaceDirs = new Map<string, string>();

  constructor(options: WorkspaceIsolationOptions) {
    if (!options || typeof options.sourceDir !== 'string' || options.sourceDir.length === 0) {
      throw new TypeError('WorkspaceIsolation requires a sourceDir');
    }
    this.sourceDir = path.resolve(options.sourceDir);
    this.tempPrefix = options.tempPrefix ?? 'harness-probe-';
    this.isIgnored = createIgnoreMatcher(options.ignore ?? DEFAULT_IGNORE);
  }

  async run<T>(
    work: (context: ProbeIsolationRunContext) => Promise<T> | T,
    meta: ProbeIsolationMeta,
  ): Promise<T> {
    // Tool-level invocations (e.g. from an adapter) happen *inside* an active
    // workspace-isolated run and should not allocate a second workspace.
    if (meta && typeof meta.toolName === 'string') {
      const toolContext: ProbeIsolationRunContext = {
        meta,
        phase: inferPhase(meta),
        workspaceDir: meta.workspaceDir,
        context: meta.context,
      };
      return await work(toolContext);
    }

    const phase = inferPhase(meta);
    const contextLike =
      meta.context ?? ((meta as ProbeIsolationMeta & { ctx?: ExecutionContext }).ctx ?? undefined);
    const basePrefix = path.isAbsolute(this.tempPrefix)
      ? this.tempPrefix
      : path.join(os.tmpdir(), this.tempPrefix);
    const workspaceDir = await mkdtemp(basePrefix);

    const previousWorkspaceDir = contextLike?.workspaceDir;
    meta.workspaceDir = workspaceDir;
    if (contextLike) contextLike.workspaceDir = workspaceDir;

    try {
      await copyDirectoryContents(this.sourceDir, workspaceDir, this.isIgnored);
      const before = await snapshotDirectory(workspaceDir, this.isIgnored);

      const context: ProbeIsolationRunContext = {
        meta,
        phase,
        workspaceDir,
        context: contextLike,
      };

      try {
        return await work(context);
      } finally {
        try {
          if (phase !== 'reference') {
            const after = await snapshotDirectory(workspaceDir, this.isIgnored);
            const diff = diffSnapshots(before, after);
            const key =
              typeof meta.patchId === 'string' && meta.patchId.length > 0
                ? meta.patchId
                : meta.probeId ?? meta.runId ?? `${meta.taskId}-${meta.iteration}-${meta.index}`;
            this.probeDiffs.set(key, diff);
            this.probeWorkspaceDirs.set(key, workspaceDir);
          }
        } catch {
          // Diff capture must never mask the probe result/error.
        }
      }
    } finally {
      if (contextLike && previousWorkspaceDir !== undefined) {
        contextLike.workspaceDir = previousWorkspaceDir;
      }
      await rm(workspaceDir, { recursive: true, force: true });
    }
  }

  /** Map of probe id (or patch id) to its captured file diff summary. */
  getProbeDiffs(): Map<string, FileDiffSummary> {
    const copy = new Map<string, FileDiffSummary>();
    for (const [key, diff] of this.probeDiffs) {
      copy.set(key, {
        created: [...diff.created],
        modified: [...diff.modified],
        deleted: [...diff.deleted],
      });
    }
    return copy;
  }

  /** Get the diff for a specific probe/patch id. */
  getProbeDiff(id: string): FileDiffSummary | undefined {
    return this.getProbeDiffs().get(id);
  }

  /** The temporary workspace path assigned to a probe (already removed after run). */
  getProbeWorkspaceDir(id: string): string | undefined {
    return this.probeWorkspaceDirs.get(id);
  }

  /** Clear captured diffs between independent optimization runs. */
  reset(): void {
    this.probeDiffs.clear();
    this.probeWorkspaceDirs.clear();
  }
}

/** Convenience helper for creating an engine-compatible tool executor. */
export function createIsolatedToolExecutor(
  isolation: ProbeIsolation,
  meta: ProbeIsolationMeta,
): ToolExecutor {
  return async (toolName, args, execute) => {
    if (typeof isolation.executeTool === 'function') {
      return isolation.executeTool(toolName, args, execute, meta);
    }
    return execute();
  };
}

export type { ExecutionContext };
