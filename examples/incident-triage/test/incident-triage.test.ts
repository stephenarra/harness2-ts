import { mkdtemp, readFile, rm } from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import { FsImprovementStore } from '@harness2-ts/store-fs';
import {
  INCIDENTS,
  INCIDENTS_DIR,
  parseOptimizeArgs,
  runDeterministicOptimization,
} from '../src/optimize';
import {
  createIncidentTools,
  invokeTool,
  type GetMetricsResult,
  type ListFilesResult,
  type ReadDeployHistoryResult,
  type SearchLogsResult,
} from '../src/tools';

const INCIDENT_IDS = ['inc-001', 'inc-002', 'inc-003', 'inc-004', 'inc-005'];
const tempDirs: string[] = [];

async function makeTempDir(): Promise<string> {
  const dir = await mkdtemp(path.join(os.tmpdir(), 'harness2-ts-incident-'));
  tempDirs.push(dir);
  return dir;
}

afterEach(async () => {
  await Promise.all(
    tempDirs.splice(0).map((dir) => rm(dir, { recursive: true, force: true })),
  );
});

describe('incident fixtures', () => {
  it('ships five distinct, parseable incident fixture directories', async () => {
    expect(INCIDENTS.map((incident) => incident.id)).toEqual(INCIDENT_IDS);

    for (const incidentId of INCIDENT_IDS) {
      const dir = path.join(INCIDENTS_DIR, incidentId);

      const logLines = (await readFile(path.join(dir, 'logs.jsonl'), 'utf8'))
        .trim()
        .split('\n');
      expect(logLines.length).toBeGreaterThanOrEqual(20);
      for (const line of logLines) {
        const parsed = JSON.parse(line) as Record<string, unknown>;
        expect(typeof parsed.timestamp).toBe('string');
        expect(typeof parsed.service).toBe('string');
        expect(typeof parsed.level).toBe('string');
        expect(typeof parsed.message).toBe('string');
      }

      const metrics = JSON.parse(
        await readFile(path.join(dir, 'metrics.json'), 'utf8'),
      ) as { incidentId: string; window: { start: string; end: string }; series: unknown[] };
      expect(metrics.incidentId).toBe(incidentId);
      expect(metrics.window.start).toBeTruthy();
      expect(metrics.window.end).toBeTruthy();
      expect(metrics.series.length).toBeGreaterThanOrEqual(3);

      const deployments = JSON.parse(
        await readFile(path.join(dir, 'deploy-history.json'), 'utf8'),
      ) as { incidentId: string; deployments: unknown[] };
      expect(deployments.incidentId).toBe(incidentId);
      expect(deployments.deployments.length).toBeGreaterThanOrEqual(2);

      const services = JSON.parse(
        await readFile(path.join(dir, 'services.json'), 'utf8'),
      ) as { incidentId: string; services: Record<string, unknown> };
      expect(services.incidentId).toBe(incidentId);
      expect(Object.keys(services.services).length).toBeGreaterThanOrEqual(2);
    }
  });
});

describe('incident fixture tools', () => {
  it('lists fixture files', async () => {
    const tools = createIncidentTools(path.join(INCIDENTS_DIR, 'inc-001'));
    const result = await invokeTool<ListFilesResult>(tools.listFiles, {});
    expect(result.incidentId).toBe('inc-001');
    expect(result.files.map((file) => file.path)).toEqual([
      'deploy-history.json',
      'logs.jsonl',
      'metrics.json',
      'services.json',
    ]);
    expect(result.files.every((file) => file.bytes > 0)).toBe(true);
  });

  it('filters logs by service, level, timestamp range, query, and limit', async () => {
    const tools = createIncidentTools(path.join(INCIDENTS_DIR, 'inc-001'));
    const result = await invokeTool<SearchLogsResult>(tools.searchLogs, {
      service: 'checkout-api',
      level: 'error',
      since: '2026-02-11T14:07:00Z',
      until: '2026-02-11T14:10:00Z',
      query: 'pool exhausted',
      limit: 2,
    });

    expect(result.totalMatches).toBeGreaterThanOrEqual(3);
    expect(result.returned).toBe(2);
    expect(result.logs).toHaveLength(2);
    for (const entry of result.logs) {
      expect(entry.service).toBe('checkout-api');
      expect(entry.level).toBe('error');
      expect(entry.message.toLowerCase()).toContain('pool exhausted');
      const timestamp = Date.parse(entry.timestamp);
      expect(timestamp).toBeGreaterThanOrEqual(Date.parse('2026-02-11T14:07:00Z'));
      expect(timestamp).toBeLessThanOrEqual(Date.parse('2026-02-11T14:10:00Z'));
    }
  });

  it('filters metrics by service and metric and exposes the onset spike', async () => {
    const tools = createIncidentTools(path.join(INCIDENTS_DIR, 'inc-001'));
    const result = await invokeTool<GetMetricsResult>(tools.getMetrics, {
      service: 'checkout-api',
      metric: '503',
    });

    expect(result.incidentId).toBe('inc-001');
    expect(result.series).toHaveLength(1);
    const series = result.series[0];
    expect(series?.metric).toBe('http_503_rate');
    const onsetPoint = series?.points.find(
      (point) => point.timestamp === '2026-02-11T14:07:00Z',
    );
    expect(onsetPoint?.value).toBeGreaterThan(0.3);

    const none = await invokeTool<GetMetricsResult>(tools.getMetrics, {
      metric: 'does-not-exist',
    });
    expect(none.series).toEqual([]);
  });

  it('filters deploy history by service', async () => {
    const tools = createIncidentTools(path.join(INCIDENTS_DIR, 'inc-001'));
    const result = await invokeTool<ReadDeployHistoryResult>(tools.readDeployHistory, {
      service: 'checkout-api',
    });

    expect(result.deployments).toHaveLength(1);
    expect(result.deployments[0]?.commit).toBe('b7f3c2a');
    expect(result.deployments[0]?.configDiff).toContain('DB_POOL_MAX');
    expect(result.deployments[0]?.configDiff).toContain('20');
    expect(result.deployments[0]?.configDiff).toContain('4');
  });

  it('filters the affected service for every incident fixture', async () => {
    for (const incident of INCIDENTS) {
      const tools = createIncidentTools(path.join(INCIDENTS_DIR, incident.id));
      const metrics = await invokeTool<GetMetricsResult>(tools.getMetrics, {
        service: incident.service,
      });
      const deployments = await invokeTool<ReadDeployHistoryResult>(
        tools.readDeployHistory,
        { service: incident.service },
      );
      const logs = await invokeTool<SearchLogsResult>(tools.searchLogs, {
        service: incident.service,
        limit: 5,
      });
      expect(metrics.series.length).toBeGreaterThan(0);
      expect(deployments.deployments.length).toBeGreaterThan(0);
      expect(logs.totalMatches).toBeGreaterThan(0);
    }
  });
});

describe('deterministic optimize flow', () => {
  it('runs end-to-end across all fixtures and persists lessons to a temp store', async () => {
    const storeDir = await makeTempDir();
    const logs: string[] = [];

    const result = await runDeterministicOptimization({
      storeDir,
      incidentsDir: INCIDENTS_DIR,
      log: (line) => logs.push(line),
      env: {},
    });

    expect(result.mode).toBe('demo');
    expect(result.domain).toBe('incident-triage');
    expect(result.incidents).toHaveLength(5);
    expect(result.incidents.map((entry) => entry.incident.id)).toEqual(INCIDENT_IDS);

    for (const summary of result.incidents) {
      expect(summary.result.adopted).toBe(true);
      expect(summary.result.decision).toBe('adopt');
      expect(summary.result.probes.length).toBe(2);
      expect(summary.result.contrasts.some((contrast) => contrast.improved)).toBe(true);
      const bestProbeScore = Math.max(
        ...summary.result.probes.map((probe) => probe.trajectory.score),
      );
      expect(summary.result.referenceTrajectory.score).toBeLessThan(bestProbeScore);
      expect(summary.isolation.recorded).toBe(4);
      expect(summary.isolation.replayed).toBe(8);
      expect(summary.isolation.dryRuns).toBe(0);
    }

    expect(result.lessons.length).toBeGreaterThanOrEqual(5);
    for (const lesson of result.lessons) {
      expect(lesson.domain).toBe('incident-triage');
      expect(lesson.evidence.taskId.length).toBeGreaterThan(0);
      expect(lesson.evidence.contrastSummary.length).toBeGreaterThan(0);
    }

    const output = logs.join('\n');
    expect(output).toContain('Behavioral contrast summary');
    expect(output).toContain('Baseline -> composed harness surface diff');
    expect(output).toContain('--- harness 1.0.0');
    expect(output).toContain('+++ harness');
    expect(output).toContain('Persisted harness state');
    expect(output).toContain(`Store directory: ${storeDir}`);

    const store = new FsImprovementStore(storeDir);
    const persistedLessons = await store.getLessons('incident-triage');
    expect(persistedLessons).toHaveLength(result.lessons.length);
    expect(persistedLessons.length).toBeGreaterThanOrEqual(5);

    const latestHarness = await store.getLatestHarness('incident-triage');
    expect(latestHarness).not.toBeNull();
    expect(latestHarness?.version).not.toBe('1.0.0');
    expect(latestHarness?.guardrails.length).toBeGreaterThan(0);
    expect(latestHarness?.instructions).not.toBe(
      'You are a helpful on-call assistant. Respond to the request.',
    );

    const lessonsRaw = await readFile(
      path.join(storeDir, 'incident-triage', 'lessons.jsonl'),
      'utf8',
    );
    expect(lessonsRaw.trim().split('\n')).toHaveLength(persistedLessons.length);
    const latestRaw = await readFile(
      path.join(storeDir, 'incident-triage', 'latest-harness.json'),
      'utf8',
    );
    expect(JSON.parse(latestRaw)).toEqual(latestHarness);
  });

  it('parses CLI arguments for demo mode, store directory, and incident filters', () => {
    const parsed = parseOptimizeArgs([
      '--demo',
      '--store',
      '/tmp/store',
      '--incident',
      'inc-001,inc-002',
      '--incident=inc-003',
    ]);
    expect(parsed).toEqual({
      demo: true,
      help: false,
      storeDir: '/tmp/store',
      incidentIds: ['inc-001', 'inc-002', 'inc-003'],
    });
    expect(parseOptimizeArgs(['--help']).help).toBe(true);
    expect(() => parseOptimizeArgs(['--unknown'])).toThrow(/Unknown argument/);
  });
});
