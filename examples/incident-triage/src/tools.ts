import { readdir, readFile, stat } from 'node:fs/promises';
import path from 'node:path';
import { tool } from 'ai';
import { z } from 'zod';

export const READ_ONLY_TOOL_NAMES = [
  'listFiles',
  'searchLogs',
  'getMetrics',
  'readDeployHistory',
] as const;

export type ReadOnlyToolName = (typeof READ_ONLY_TOOL_NAMES)[number];

export type LogEntry = {
  timestamp: string;
  service: string;
  level: string;
  message: string;
  [key: string]: unknown;
};

export type MetricPoint = {
  timestamp: string;
  value: number;
};

export type MetricSeries = {
  service: string;
  metric: string;
  unit?: string;
  description?: string;
  points: MetricPoint[];
  [key: string]: unknown;
};

export type MetricsFile = {
  incidentId?: string;
  window?: { start: string; end: string };
  series: MetricSeries[];
  [key: string]: unknown;
};

export type Deployment = {
  id: string;
  service: string;
  timestamp: string;
  commit?: string;
  author?: string;
  environment?: string;
  summary?: string;
  configDiff?: string;
  [key: string]: unknown;
};

export type DeployHistoryFile = {
  incidentId?: string;
  deployments: Deployment[];
  [key: string]: unknown;
};

export type ListedFile = {
  path: string;
  bytes: number;
};

export type ListFilesResult = {
  incidentId: string;
  files: ListedFile[];
};

export type SearchLogsResult = {
  incidentId: string;
  totalMatches: number;
  returned: number;
  logs: LogEntry[];
};

export type GetMetricsResult = {
  incidentId: string;
  window?: { start: string; end: string };
  series: MetricSeries[];
};

export type ReadDeployHistoryResult = {
  incidentId: string;
  deployments: Deployment[];
};

export type IncidentTools = ReturnType<typeof createIncidentTools>;

export type ExecutableTool = {
  execute?: (input: any, options?: any) => any;
};

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

async function readJsonFile<T>(incidentDir: string, fileName: string): Promise<T> {
  const filePath = path.join(incidentDir, fileName);
  const raw = await readFile(filePath, 'utf8');
  try {
    return JSON.parse(raw) as T;
  } catch (error) {
    throw new Error(`Failed to parse ${fileName}: ${errorMessage(error)}`);
  }
}

async function readJsonLinesFile<T>(incidentDir: string, fileName: string): Promise<T[]> {
  const filePath = path.join(incidentDir, fileName);
  const raw = await readFile(filePath, 'utf8');
  const entries: T[] = [];
  const lines = raw.split(/\r?\n/);
  for (let index = 0; index < lines.length; index += 1) {
    const line = lines[index]?.trim();
    if (!line) continue;
    try {
      entries.push(JSON.parse(line) as T);
    } catch (error) {
      throw new Error(`Failed to parse ${fileName} line ${index + 1}: ${errorMessage(error)}`);
    }
  }
  return entries;
}

async function listFilesRecursive(rootDir: string, currentDir = rootDir): Promise<ListedFile[]> {
  const entries = await readdir(currentDir, { withFileTypes: true });
  entries.sort((left, right) => left.name.localeCompare(right.name));
  const files: ListedFile[] = [];
  for (const entry of entries) {
    const fullPath = path.join(currentDir, entry.name);
    if (entry.isDirectory()) {
      files.push(...(await listFilesRecursive(rootDir, fullPath)));
    } else if (entry.isFile()) {
      const info = await stat(fullPath);
      files.push({
        path: path.relative(rootDir, fullPath).split(path.sep).join('/'),
        bytes: info.size,
      });
    }
  }
  return files;
}

function parseTimestamp(value: string, label: string): number {
  const parsed = Date.parse(value);
  if (Number.isNaN(parsed)) {
    throw new Error(`Invalid ${label} timestamp: ${value}`);
  }
  return parsed;
}

function matchesFilter(value: string | undefined, filter: string | undefined): boolean {
  if (filter === undefined) return true;
  const needle = filter.trim().toLowerCase();
  if (needle.length === 0) return true;
  return (value ?? '').toLowerCase().includes(needle);
}

/**
 * Create the four read-only local filesystem tools for a single incident
 * fixture directory. Each tool validates its input with Zod and is wrapped
 * with the Vercel AI SDK `tool()` helper so it can be passed to models or
 * invoked directly through `invokeTool`.
 */
export function createIncidentTools(incidentDirInput: string) {
  const incidentDir = path.resolve(incidentDirInput);
  const incidentId = path.basename(incidentDir);

  const listFiles = tool({
    description:
      'List the fixture files available for this incident directory, including relative paths and byte sizes.',
    inputSchema: z.object({}),
    execute: async (): Promise<ListFilesResult> => ({
      incidentId,
      files: await listFilesRecursive(incidentDir),
    }),
  });

  const searchLogs = tool({
    description:
      'Search JSONL service logs for this incident. Supports optional service, level, since/until ISO timestamps, a case-insensitive text query, and a result limit.',
    inputSchema: z.object({
      service: z.string().optional().describe('Filter logs by service name (case-insensitive substring).'),
      level: z.string().optional().describe('Filter logs by level, e.g. info, warn, error, fatal.'),
      since: z.string().optional().describe('Include logs at or after this ISO-8601 timestamp.'),
      until: z.string().optional().describe('Include logs at or before this ISO-8601 timestamp.'),
      query: z.string().optional().describe('Case-insensitive substring to match in the log message.'),
      limit: z
        .number()
        .int()
        .min(1)
        .max(500)
        .optional()
        .describe('Maximum number of matching log entries to return (default 50).'),
    }),
    execute: async (args): Promise<SearchLogsResult> => {
      const entries = await readJsonLinesFile<LogEntry>(incidentDir, 'logs.jsonl');
      const sinceMs =
        args.since && args.since.trim().length > 0
          ? parseTimestamp(args.since, 'since')
          : undefined;
      const untilMs =
        args.until && args.until.trim().length > 0
          ? parseTimestamp(args.until, 'until')
          : undefined;
      const query = args.query?.trim().toLowerCase();
      const limit = args.limit ?? 50;

      const matches = entries.filter((entry) => {
        if (!matchesFilter(entry.service, args.service)) return false;
        if (!matchesFilter(entry.level, args.level)) return false;
        const entryMs = Date.parse(entry.timestamp);
        if (sinceMs !== undefined && (Number.isNaN(entryMs) || entryMs < sinceMs)) return false;
        if (untilMs !== undefined && (Number.isNaN(entryMs) || entryMs > untilMs)) return false;
        if (query && query.length > 0 && !entry.message.toLowerCase().includes(query)) {
          return false;
        }
        return true;
      });

      matches.sort((left, right) => {
        const leftMs = Date.parse(left.timestamp);
        const rightMs = Date.parse(right.timestamp);
        if (Number.isNaN(leftMs) || Number.isNaN(rightMs)) {
          return left.timestamp.localeCompare(right.timestamp);
        }
        return leftMs - rightMs;
      });

      const limited = matches.slice(0, limit);
      return {
        incidentId,
        totalMatches: matches.length,
        returned: limited.length,
        logs: limited,
      };
    },
  });

  const getMetrics = tool({
    description:
      'Read time-series metrics for this incident. Optionally filter by service and/or metric name (case-insensitive substring).',
    inputSchema: z.object({
      service: z.string().optional().describe('Filter metric series by service name.'),
      metric: z.string().optional().describe('Filter metric series by metric name.'),
    }),
    execute: async (args): Promise<GetMetricsResult> => {
      const metrics = await readJsonFile<MetricsFile>(incidentDir, 'metrics.json');
      const series = (metrics.series ?? []).filter(
        (entry) => matchesFilter(entry.service, args.service) && matchesFilter(entry.metric, args.metric),
      );
      return {
        incidentId,
        ...(metrics.window ? { window: metrics.window } : {}),
        series,
      };
    },
  });

  const readDeployHistory = tool({
    description:
      'Read recent deployments with timestamps, commits, services, and config diffs. Optionally filter by service name.',
    inputSchema: z.object({
      service: z.string().optional().describe('Filter deployments by service name.'),
    }),
    execute: async (args): Promise<ReadDeployHistoryResult> => {
      const history = await readJsonFile<DeployHistoryFile>(incidentDir, 'deploy-history.json');
      const deployments = (history.deployments ?? [])
        .filter((deployment) => matchesFilter(deployment.service, args.service))
        .sort((left, right) => left.timestamp.localeCompare(right.timestamp));
      return {
        incidentId,
        deployments,
      };
    },
  });

  return {
    listFiles,
    searchLogs,
    getMetrics,
    readDeployHistory,
  };
}

/** Invoke one of the AI SDK tool definitions directly with validated input. */
export async function invokeTool<T = unknown>(
  toolDefinition: ExecutableTool,
  input: unknown,
): Promise<T> {
  if (typeof toolDefinition.execute !== 'function') {
    throw new Error('Tool definition does not expose an execute function');
  }
  const result = await toolDefinition.execute(input, {
    toolCallId: 'harness2-ts-incident-tools',
    messages: [],
  });
  return result as T;
}
