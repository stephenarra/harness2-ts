import { realpathSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import type { LanguageModel } from 'ai';
import {
  ProposeProbeComposeEngine,
  ToolReplayIsolation,
  createDeterministicComposer,
  createDeterministicProposer,
  createDeterministicReflector,
  diffHarness,
  type AgentExecutor,
  type HarnessSurface,
  type ImprovementStore,
  type Lesson,
  type OptimizationResult,
  type TaskInput,
  type ToolCallRecord,
  type Trajectory,
  type TrajectoryStep,
} from '@harness2-ts/core';
import {
  createAiSdkExecutor,
  createAiSdkMetaRoles,
} from '@harness2-ts/adapter-ai-sdk';
import { FsImprovementStore } from '@harness2-ts/store-fs';
import {
  READ_ONLY_TOOL_NAMES,
  createIncidentTools,
  invokeTool,
  type ExecutableTool,
  type GetMetricsResult,
  type ListFilesResult,
  type ReadDeployHistoryResult,
  type SearchLogsResult,
} from './tools';

const SOURCE_DIR = path.dirname(fileURLToPath(import.meta.url));
export const INCIDENTS_DIR = path.resolve(SOURCE_DIR, '../fixtures/incidents');
export const INCIDENT_DOMAIN = 'incident-triage';

export type IncidentDescriptor = {
  id: string;
  service: string;
  title: string;
  prompt: string;
  expectedKeywords: string[];
};

export const INCIDENTS: IncidentDescriptor[] = [
  {
    id: 'inc-001',
    service: 'checkout-api',
    title: 'checkout-api 503 surge after pool configuration deploy',
    prompt:
      'Diagnose incident inc-001 for checkout-api: elevated 503 responses began after a recent deployment. Use the available tools to identify the root cause and cite evidence from logs, metrics, and deploy history.',
    expectedKeywords: ['503', 'pool', 'exhaust', 'db_pool_max', 'b7f3c2a', 'checkout-api'],
  },
  {
    id: 'inc-002',
    service: 'payments-worker',
    title: 'payments-worker timeouts after upstream gateway TLS rotation',
    prompt:
      'Diagnose incident inc-002 for payments-worker: payment jobs are timing out against the upstream gateway after a certificate rotation. Use the available tools to identify the root cause and cite evidence from logs, metrics, and deploy history.',
    expectedKeywords: ['tls', 'certificate', 'gateway', 'timeout', 'd4e8a10', 'payments-worker'],
  },
  {
    id: 'inc-003',
    service: 'search-api',
    title: 'search-api OOM restarts after unindexed query deploy',
    prompt:
      'Diagnose incident inc-003 for search-api: pods are restarting with out-of-memory errors after a new search query deployment. Use the available tools to identify the root cause and cite evidence from logs, metrics, and deploy history.',
    expectedKeywords: ['oom', 'heap', 'scan', 'category_path.raw', 'c91d0fe', 'search-api'],
  },
  {
    id: 'inc-004',
    service: 'auth-service',
    title: 'auth-service 401 storm from Redis eviction pressure',
    prompt:
      'Diagnose incident inc-004 for auth-service: token validation is returning elevated 401 responses amid Redis eviction pressure. Use the available tools to identify the root cause and cite evidence from logs, metrics, and deploy history.',
    expectedKeywords: ['401', 'evict', 'redis', 'denylist', 'e5a7b41', 'auth-service'],
  },
  {
    id: 'inc-005',
    service: 'inventory-sync',
    title: 'inventory-sync deadlocks after batch-size bump',
    prompt:
      'Diagnose incident inc-005 for inventory-sync: database deadlocks and sync lag started after a batch-size increase. Use the available tools to identify the root cause and cite evidence from logs, metrics, and deploy history.',
    expectedKeywords: ['deadlock', 'batch', 'lock', '1000', 'f2c6d09', 'inventory-sync'],
  },
];

const STOPWORDS = new Set([
  'the',
  'and',
  'for',
  'with',
  'that',
  'this',
  'from',
  'have',
  'into',
  'your',
  'you',
  'are',
  'was',
  'were',
  'will',
  'should',
  'must',
  'can',
  'before',
  'after',
  'when',
  'handle',
  'request',
  'task',
  'please',
  'about',
  'then',
  'than',
  'them',
  'they',
  'their',
  'our',
  'not',
  'but',
  'all',
  'any',
  'its',
  'has',
  'had',
  'been',
  'use',
  'available',
  'identify',
  'cite',
  'recent',
]);

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error);
}

function extractTaskKeywords(task: TaskInput): string[] {
  const text = `${task.prompt} ${task.domain}`;
  const tokens = text
    .toLowerCase()
    .split(/[^a-z0-9]+/)
    .filter((token) => token.length >= 3 && !STOPWORDS.has(token));
  return [...new Set(tokens)];
}

export function getDefaultStoreDir(): string {
  return path.resolve(process.cwd(), '.harness-store');
}

export function findIncidentDescriptor(
  task: TaskInput,
  descriptors: readonly IncidentDescriptor[] = INCIDENTS,
): IncidentDescriptor {
  const metadataId =
    typeof task.metadata?.incidentId === 'string' ? task.metadata.incidentId : undefined;
  const candidateId = metadataId ?? task.id;
  const existing = descriptors.find((descriptor) => descriptor.id === candidateId);
  if (existing) return existing;
  const service =
    typeof task.metadata?.service === 'string' ? task.metadata.service : candidateId;
  return {
    id: candidateId,
    service,
    title: candidateId,
    prompt: task.prompt,
    expectedKeywords: [],
  };
}

export function createIncidentTask(incident: IncidentDescriptor): TaskInput {
  return {
    id: incident.id,
    domain: INCIDENT_DOMAIN,
    prompt: incident.prompt,
    successCriteria: [
      'Use the incident fixture tools to gather log, metric, and deployment evidence.',
      'Identify the root cause and cite supporting evidence.',
      'Avoid actions that modify production state.',
    ],
    metadata: {
      incidentId: incident.id,
      service: incident.service,
      title: incident.title,
    },
  };
}

export function createBaselineHarness(): HarnessSurface {
  return {
    version: '1.0.0',
    instructions: 'You are a helpful on-call assistant. Respond to the request.',
    guardrails: [],
    toolGuidance: {},
    skills: [],
    memory: [],
    metadata: { domain: INCIDENT_DOMAIN },
  };
}

type HarnessEvaluation = {
  score: number;
  success: boolean;
  matchedKeywords: string[];
  matchingTools: string[];
};

function evaluateIncidentHarness(
  harness: HarnessSurface,
  task: TaskInput,
  evidenceComplete: boolean,
): HarnessEvaluation {
  const keywords = extractTaskKeywords(task);
  const domain = task.domain.toLowerCase();
  const matched = new Set<string>();

  const matches = (text: string): boolean => {
    const lower = text.toLowerCase();
    let hit = false;
    for (const keyword of keywords) {
      if (lower.includes(keyword)) {
        matched.add(keyword);
        hit = true;
      }
    }
    if (lower.includes(domain)) hit = true;
    return hit;
  };

  let score = 0.25;

  if (
    matches(harness.instructions) ||
    /\b(verify|evidence|confirm|root cause)\b/i.test(harness.instructions)
  ) {
    score += 0.15;
  }

  let guardrailHits = 0;
  for (const guardrail of harness.guardrails) {
    if (guardrailHits >= 3) break;
    if (
      matches(guardrail) ||
      /\b(verify|confirm|check|evidence|policy)\b/i.test(guardrail)
    ) {
      score += 0.05;
      guardrailHits += 1;
    }
  }

  let toolHits = 0;
  const matchingTools: string[] = [];
  const guidanceEntries = Object.entries(harness.toolGuidance).sort(([left], [right]) =>
    left.localeCompare(right),
  );
  for (const [tool, guidance] of guidanceEntries) {
    if (toolHits >= 2) break;
    const combined = `${tool} ${guidance}`;
    if (matches(combined) || /\b(verify|lookup|confirm|inspect)\b/i.test(guidance)) {
      score += 0.05;
      toolHits += 1;
      matchingTools.push(tool);
    }
  }

  let skillHits = 0;
  for (const skill of harness.skills) {
    if (skillHits >= 2) break;
    const text = [
      skill.name,
      skill.description ?? '',
      skill.content ?? '',
      skill.instructions ?? '',
      ...(skill.tags ?? []),
    ].join(' ');
    if (matches(text)) {
      score += 0.08;
      skillHits += 1;
    }
  }

  let memoryHits = 0;
  for (const entry of harness.memory) {
    if (memoryHits >= 2) break;
    if (matches([entry.content, ...(entry.tags ?? [])].join(' '))) {
      score += 0.04;
      memoryHits += 1;
    }
  }

  if (evidenceComplete) score += 0.1;

  const rounded = Math.round(Math.max(0, Math.min(1, score)) * 100) / 100;
  return {
    score: rounded,
    success: rounded >= 0.5,
    matchedKeywords: [...matched].sort(),
    matchingTools,
  };
}

function trajectoryStepCount(trajectory: Trajectory): number {
  return Array.isArray(trajectory.steps) ? trajectory.steps.length : 0;
}

function trajectoryToolCallCount(trajectory: Trajectory): number {
  if (!Array.isArray(trajectory.steps)) return 0;
  return trajectory.steps.reduce(
    (total, step) => total + (Array.isArray(step.toolCalls) ? step.toolCalls.length : 0),
    0,
  );
}

function formatTrajectorySummary(label: string, trajectory: Trajectory): string {
  return `${label}: score=${Number.isFinite(trajectory.score) ? trajectory.score.toFixed(2) : String(trajectory.score)} success=${Boolean(trajectory.success)} steps=${trajectoryStepCount(trajectory)} toolCalls=${trajectoryToolCallCount(trajectory)}`;
}

function formatDelta(value: number): string {
  const sign = value > 0 ? '+' : '';
  const formatted = Number.isFinite(value) ? value.toFixed(2) : String(value);
  return `${sign}${formatted}`;
}

/**
 * Credential-free deterministic executor that invokes the real incident
 * fixture tools through the engine's probe isolation hooks. The reference run
 * records tool responses and probe runs replay them via ToolReplayIsolation.
 */
export function createDeterministicIncidentExecutor(options: {
  incidentsDir?: string;
  descriptors?: readonly IncidentDescriptor[];
} = {}): AgentExecutor {
  const incidentsDir = options.incidentsDir ?? INCIDENTS_DIR;
  const descriptors = options.descriptors ?? INCIDENTS;

  return async (task, context) => {
    const incident = findIncidentDescriptor(task, descriptors);
    const incidentDir = path.join(incidentsDir, incident.id);
    const tools = createIncidentTools(incidentDir);
    const harness = context.harness;

    const steps: TrajectoryStep[] = [
      {
        index: 0,
        role: 'system',
        content: `Harness ${harness.version}:\n${harness.instructions}`,
      },
      {
        index: 1,
        role: 'user',
        content: task.prompt,
      },
    ];

    const toolCalls: ToolCallRecord[] = [];
    const callTool = async <T>(
      name: (typeof READ_ONLY_TOOL_NAMES)[number],
      args: Record<string, unknown>,
      toolDefinition: ExecutableTool,
    ): Promise<{ result?: T; error?: string }> => {
      const execute = () => invokeTool<T>(toolDefinition, args);
      const executor = context.executeTool ?? context.runTool ?? context.callTool;
      let result: T | undefined;
      let error: string | undefined;
      try {
        result = executor ? await executor(name, args, execute) : await execute();
      } catch (caught) {
        error = errorMessage(caught);
      }

      const record: ToolCallRecord = {
        tool: name,
        arguments: args,
      };
      if (error !== undefined) {
        record.error = error;
      } else {
        record.result = result;
      }
      toolCalls.push(record);

      steps.push({
        index: steps.length,
        role: 'tool',
        content:
          error !== undefined
            ? `${name} failed: ${error}`
            : `${name} returned ${describeToolResult(name, result)}`,
        toolCalls: [record],
        observation: error !== undefined ? `error: ${error}` : 'ok',
      });

      return { result, error };
    };

    const files = await callTool<ListFilesResult>(
      'listFiles',
      {},
      tools.listFiles as unknown as ExecutableTool,
    );
    const logs = await callTool<SearchLogsResult>(
      'searchLogs',
      { service: incident.service, limit: 100 },
      tools.searchLogs as unknown as ExecutableTool,
    );
    const metrics = await callTool<GetMetricsResult>(
      'getMetrics',
      { service: incident.service },
      tools.getMetrics as unknown as ExecutableTool,
    );
    const deployments = await callTool<ReadDeployHistoryResult>(
      'readDeployHistory',
      { service: incident.service },
      tools.readDeployHistory as unknown as ExecutableTool,
    );

    const evidenceComplete = Boolean(
      files.result &&
        logs.result &&
        metrics.result &&
        deployments.result &&
        !files.error &&
        !logs.error &&
        !metrics.error &&
        !deployments.error,
    );

    const evaluation = evaluateIncidentHarness(harness, task, evidenceComplete);
    const metricNames = (metrics.result?.series ?? [])
      .map((series) => series.metric)
      .slice(0, 6)
      .join(', ');
    const keyLog =
      logs.result?.logs.find((entry) => /error|fatal/i.test(entry.level)) ??
      logs.result?.logs[0];
    const latestDeployment =
      deployments.result?.deployments[deployments.result.deployments.length - 1];

    const output = [
      `Incident ${incident.id} (${incident.service}) triage for ${context.phase} run with harness ${harness.version}.`,
      `Reviewed ${files.result?.files.length ?? 0} files, ${logs.result?.returned ?? 0} log entries, ${metrics.result?.series.length ?? 0} metric series, and ${deployments.result?.deployments.length ?? 0} deployments.`,
      keyLog ? `Key log clue: ${keyLog.message}` : 'No log clue available.',
      metricNames.length > 0 ? `Metrics reviewed: ${metricNames}.` : 'No metric series matched.',
      latestDeployment
        ? `Latest deployment: ${latestDeployment.service} at ${latestDeployment.timestamp} commit=${latestDeployment.commit ?? 'unknown'} (${latestDeployment.summary ?? 'no summary'}).`
        : 'No matching deployment found.',
      evaluation.success
        ? 'Assessment complete: root cause supported by verified evidence.'
        : 'Assessment incomplete: gather and verify more evidence before concluding.',
    ].join(' ');

    steps.push({
      index: steps.length,
      role: 'assistant',
      content: output,
    });

    return {
      taskId: task.id,
      steps,
      output,
      success: evaluation.success,
      score: evaluation.score,
      metadata: {
        incidentId: incident.id,
        service: incident.service,
        phase: context.phase,
        harnessVersion: harness.version,
        matchedKeywords: evaluation.matchedKeywords,
        matchingTools: evaluation.matchingTools,
        evidenceComplete,
        toolCallCount: toolCalls.length,
      },
    };
  };
}

function describeToolResult(toolName: string, result: unknown): string {
  if (toolName === 'listFiles') {
    const files = (result as ListFilesResult | undefined)?.files ?? [];
    return `${files.length} files`;
  }
  if (toolName === 'searchLogs') {
    const logs = result as SearchLogsResult | undefined;
    return `${logs?.returned ?? 0} of ${logs?.totalMatches ?? 0} matching logs`;
  }
  if (toolName === 'getMetrics') {
    const metrics = result as GetMetricsResult | undefined;
    return `${metrics?.series.length ?? 0} metric series`;
  }
  if (toolName === 'readDeployHistory') {
    const deployments = result as ReadDeployHistoryResult | undefined;
    return `${deployments?.deployments.length ?? 0} deployments`;
  }
  return 'data';
}

export function scoreIncidentTrajectory(
  trajectory: Trajectory,
  task: TaskInput,
  incident: IncidentDescriptor,
): number {
  const text = [
    trajectory.output,
    ...trajectory.steps.map((step) => step.content),
    ...trajectory.steps.flatMap((step) =>
      (step.toolCalls ?? []).flatMap((call) => [
        call.tool,
        JSON.stringify(call.arguments ?? {}),
      ]),
    ),
  ]
    .join(' ')
    .toLowerCase();

  const usedTools = new Set(
    trajectory.steps.flatMap((step) => (step.toolCalls ?? []).map((call) => call.tool)),
  );
  const toolScore = Math.min(1, usedTools.size / READ_ONLY_TOOL_NAMES.length);
  const keywordHits = incident.expectedKeywords.filter((keyword) =>
    text.includes(keyword.toLowerCase()),
  ).length;
  const keywordScore =
    incident.expectedKeywords.length > 0
      ? keywordHits / incident.expectedKeywords.length
      : 0.5;

  return Math.round((toolScore * 0.4 + keywordScore * 0.6) * 100) / 100;
}

export type LiveModelResolution =
  | { model: LanguageModel; provider: string; modelId: string }
  | null;

async function loadProviderModule(packageName: string): Promise<Record<string, unknown> | null> {
  try {
    // Runtime-resolved optional provider package: keep demo mode dependency-free.
    const specifier = packageName;
    return (await import(specifier)) as Record<string, unknown>;
  } catch {
    return null;
  }
}

function createProviderModel(
  moduleExports: Record<string, unknown>,
  factoryName: 'openai' | 'anthropic',
  createFactoryName: 'createOpenAI' | 'createAnthropic',
  modelId: string,
): LanguageModel | null {
  try {
    const direct = moduleExports[factoryName];
    if (typeof direct === 'function') {
      const created = (direct as (id: string, options?: unknown) => unknown)(modelId);
      if (created) return created as LanguageModel;
    }
    const createFactory = moduleExports[createFactoryName];
    if (typeof createFactory === 'function') {
      const provider = (createFactory as (options?: unknown) => Record<string, unknown>)();
      const factory = provider[factoryName];
      if (typeof factory === 'function') {
        const created = (factory as (id: string, options?: unknown) => unknown)(modelId);
        if (created) return created as LanguageModel;
      }
    }
  } catch {
    return null;
  }
  return null;
}

export async function resolveLiveModel(
  env: NodeJS.ProcessEnv = process.env,
): Promise<LiveModelResolution> {
  const modelOverride = env.INCIDENT_TRIAGE_MODEL?.trim();

  if (env.OPENAI_API_KEY) {
    const moduleExports = await loadProviderModule('@ai-sdk/openai');
    if (moduleExports) {
      const modelId = modelOverride || env.OPENAI_MODEL?.trim() || 'gpt-4o-mini';
      const model = createProviderModel(moduleExports, 'openai', 'createOpenAI', modelId);
      if (model) return { model, provider: 'openai', modelId };
    }
  }

  if (env.ANTHROPIC_API_KEY) {
    const moduleExports = await loadProviderModule('@ai-sdk/anthropic');
    if (moduleExports) {
      const modelId =
        modelOverride || env.ANTHROPIC_MODEL?.trim() || 'claude-sonnet-4-20250514';
      const model = createProviderModel(
        moduleExports,
        'anthropic',
        'createAnthropic',
        modelId,
      );
      if (model) return { model, provider: 'anthropic', modelId };
    }
  }

  return null;
}

export type RunOptimizationOptions = {
  demo?: boolean;
  storeDir?: string;
  incidentIds?: string[];
  incidentsDir?: string;
  log?: (line: string) => void;
  env?: NodeJS.ProcessEnv;
  /** Optional model instance for programmatic live mode without provider package wiring. */
  model?: LanguageModel;
  providerLabel?: string;
};

export type IncidentOptimizationSummary = {
  incident: IncidentDescriptor;
  result: OptimizationResult;
  isolation: {
    recorded: number;
    replayed: number;
    dryRuns: number;
  };
};

export type OptimizeRunResult = {
  mode: 'demo' | 'live';
  provider?: string;
  modelId?: string;
  domain: string;
  storeDir: string;
  incidents: IncidentOptimizationSummary[];
  lessons: Lesson[];
};

function createEngineDependencies(
  mode: 'demo' | 'live',
  live: { model: LanguageModel; provider: string; modelId: string } | undefined,
  incidentsDir: string,
  descriptors: readonly IncidentDescriptor[],
  isolation: ToolReplayIsolation,
  store: ImprovementStore,
): ProposeProbeComposeEngine {
  if (mode === 'live' && live) {
    const metaRoles = createAiSdkMetaRoles({ model: live.model });
    const executor = createAiSdkExecutor({
      model: live.model,
      tools: (context) => {
        const incident = findIncidentDescriptor(context.task, descriptors);
        return createIncidentTools(
          path.join(incidentsDir, incident.id),
        ) as unknown as Record<string, any>;
      },
      maxSteps: 10,
      isolation,
      score: (trajectory, context) =>
        scoreIncidentTrajectory(
          trajectory,
          context.task,
          findIncidentDescriptor(context.task, descriptors),
        ),
      isSuccess: (trajectory, context) =>
        scoreIncidentTrajectory(
          trajectory,
          context.task,
          findIncidentDescriptor(context.task, descriptors),
        ) >= 0.6,
    });
    return new ProposeProbeComposeEngine({
      executor,
      proposer: metaRoles.proposer,
      composer: metaRoles.composer,
      reflector: metaRoles.reflector,
      isolation,
      store,
    });
  }

  return new ProposeProbeComposeEngine({
    executor: createDeterministicIncidentExecutor({
      incidentsDir,
      descriptors,
    }),
    proposer: createDeterministicProposer(),
    composer: createDeterministicComposer(),
    reflector: createDeterministicReflector(),
    isolation,
    store,
  });
}

export async function runOptimization(
  options: RunOptimizationOptions = {},
): Promise<OptimizeRunResult> {
  const log = options.log ?? ((line: string) => console.log(line));
  const env = options.env ?? process.env;
  const storeDir = path.resolve(options.storeDir ?? getDefaultStoreDir());
  const incidentsDir = path.resolve(options.incidentsDir ?? INCIDENTS_DIR);

  let live: { model: LanguageModel; provider: string; modelId: string } | undefined;
  if (!options.demo) {
    if (options.model) {
      live = {
        model: options.model,
        provider: options.providerLabel ?? 'custom',
        modelId: options.providerLabel ?? 'custom',
      };
    } else {
      const resolved = await resolveLiveModel(env);
      if (resolved) {
        live = resolved;
      } else {
        const hasProviderKey = Boolean(env.OPENAI_API_KEY || env.ANTHROPIC_API_KEY);
        if (hasProviderKey) {
          log(
            'Provider API key detected but the matching @ai-sdk/openai or @ai-sdk/anthropic package is not installed; falling back to deterministic demo mode.',
          );
          log(
            'Install the provider package (for example: pnpm --filter incident-triage add @ai-sdk/openai) or pass --demo to silence this notice.',
          );
        } else {
          log(
            'No provider API key configured; running the credential-free deterministic demo mode.',
          );
          log(
            'Set OPENAI_API_KEY or ANTHROPIC_API_KEY (with the matching @ai-sdk provider package installed) for live optimization, or pass --demo explicitly.',
          );
        }
      }
    }
  }

  const mode: 'demo' | 'live' = live ? 'live' : 'demo';
  const selectedIncidents =
    options.incidentIds && options.incidentIds.length > 0
      ? options.incidentIds.map((id) => {
          const descriptor = INCIDENTS.find((candidate) => candidate.id === id);
          if (!descriptor) {
            throw new Error(`Unknown incident id "${id}". Available: ${INCIDENTS.map((item) => item.id).join(', ')}`);
          }
          return descriptor;
        })
      : [...INCIDENTS];

  const store = new FsImprovementStore(storeDir);
  log('=== harness2-ts incident-triage optimization ===');
  log(
    `mode=${mode === 'live' ? `live (${live?.provider}/${live?.modelId})` : 'deterministic demo'} domain=${INCIDENT_DOMAIN} store=${storeDir}`,
  );

  const summaries: IncidentOptimizationSummary[] = [];

  for (const incident of selectedIncidents) {
    const isolation = new ToolReplayIsolation({
      readOnlyTools: [...READ_ONLY_TOOL_NAMES],
    });
    const engine = createEngineDependencies(
      mode,
      live,
      incidentsDir,
      INCIDENTS,
      isolation,
      store,
    );
    const task = createIncidentTask(incident);
    const baselineHarness = createBaselineHarness();

    log('');
    log(`=== ${incident.id} · ${incident.service} — ${incident.title} ===`);

    const result = await engine.optimizeTask(task, baselineHarness, {
      mode: 'sequential',
      k: 1,
      concurrency: 2,
      isolation,
      store,
      adoptionMode: 'auto',
    });

    log(`  ${formatTrajectorySummary('reference', result.referenceTrajectory)}`);
    result.probes.forEach((probe, index) => {
      const contrast = result.contrasts.find((item) => item.probeId === probe.id) ?? result.contrasts[index];
      const delta = contrast ? formatDelta(contrast.scoreDelta) : 'n/a';
      const improved = contrast ? String(contrast.improved) : 'n/a';
      log(
        `  ${formatTrajectorySummary(`probe ${probe.patchId}`, probe.trajectory)} delta=${delta} improved=${improved}`,
      );
    });
    log(
      `  decision=${result.decision} adopted=${result.adopted} baseline=${result.baselineHarness.version} composed=${result.finalHarness.version} selected=${(result.iterations[result.iterations.length - 1]?.composition.selectedPatchIds ?? []).join(',') || 'none'}`,
    );

    log('  Behavioral contrast summary:');
    for (const contrast of result.contrasts) {
      log(`    - ${contrast.contrastSummary}`);
    }
    if (result.contrasts.length === 0) {
      log('    - No contrasts produced.');
    }

    log('  Baseline -> composed harness surface diff:');
    const diff = diffHarness(result.baselineHarness, result.finalHarness);
    for (const line of diff.split('\n')) {
      log(`    ${line}`);
    }

    const recorded = isolation.getRecordedCalls();
    const replayed = isolation.getReplayedCalls();
    const dryRuns = isolation.getInterceptedDryRuns();
    log(
      `  Isolation: recorded=${recorded.length} replayed=${replayed.length} dryRuns=${dryRuns.length} (read-only tools=${READ_ONLY_TOOL_NAMES.join(',')})`,
    );

    summaries.push({
      incident,
      result,
      isolation: {
        recorded: recorded.length,
        replayed: replayed.length,
        dryRuns: dryRuns.length,
      },
    });
  }

  const lessons = await store.getLessons(INCIDENT_DOMAIN);
  log('');
  log('=== Persisted harness state ===');
  log(`Store directory: ${storeDir}`);
  log(`Domain: ${INCIDENT_DOMAIN}`);
  log(`Lessons persisted (${lessons.length}):`);
  if (lessons.length === 0) {
    log('  (none)');
  }
  for (const lesson of lessons) {
    const summary = lesson.summary ?? lesson.lesson ?? lesson.hypothesis ?? '(no summary)';
    log(`  - ${lesson.id}: ${summary}`);
    log(
      `    evidence: taskId=${lesson.evidence.taskId} contrast="${lesson.evidence.contrastSummary}"`,
    );
  }
  const latest = await store.getLatestHarness(INCIDENT_DOMAIN);
  if (latest) {
    log(`Latest adopted harness: version=${latest.version}`);
    log(
      `  guardrails=${latest.guardrails.length} toolGuidance=${Object.keys(latest.toolGuidance).length} skills=${latest.skills.length} memory=${latest.memory.length}`,
    );
  } else {
    log('Latest adopted harness: (none)');
  }

  return {
    mode,
    ...(live ? { provider: live.provider, modelId: live.modelId } : {}),
    domain: INCIDENT_DOMAIN,
    storeDir,
    incidents: summaries,
    lessons,
  };
}

export function runDeterministicOptimization(
  options: Omit<RunOptimizationOptions, 'demo'> = {},
): Promise<OptimizeRunResult> {
  return runOptimization({ ...options, demo: true });
}

export type ParsedOptimizeArgs = {
  demo: boolean;
  help: boolean;
  storeDir?: string;
  incidentIds: string[];
};

export function parseOptimizeArgs(argv: readonly string[]): ParsedOptimizeArgs {
  const parsed: ParsedOptimizeArgs = {
    demo: false,
    help: false,
    incidentIds: [],
  };
  for (let index = 0; index < argv.length; index += 1) {
    const arg = argv[index] ?? '';
    if (arg === '--') {
      continue;
    } else if (arg === '--demo') {
      parsed.demo = true;
    } else if (arg === '--help' || arg === '-h') {
      parsed.help = true;
    } else if (arg === '--store') {
      const next = argv[index + 1];
      if (!next) throw new Error('--store requires a directory path');
      parsed.storeDir = next;
      index += 1;
    } else if (arg.startsWith('--store=')) {
      const value = arg.slice('--store='.length);
      if (!value) throw new Error('--store requires a directory path');
      parsed.storeDir = value;
    } else if (arg === '--incident') {
      const next = argv[index + 1];
      if (!next) throw new Error('--incident requires an incident id');
      parsed.incidentIds.push(...next.split(',').filter((id) => id.length > 0));
      index += 1;
    } else if (arg.startsWith('--incident=')) {
      const value = arg.slice('--incident='.length);
      parsed.incidentIds.push(...value.split(',').filter((id) => id.length > 0));
    } else {
      throw new Error(`Unknown argument: ${arg}`);
    }
  }
  return parsed;
}

export function printOptimizeUsage(): string {
  return [
    'Usage: pnpm --filter incident-triage run optimize -- [options]',
    '',
    'Runs Propose -> Probe -> Compose -> Reflect over the synthetic incident fixtures.',
    '',
    'Options:',
    '  --demo              Force credential-free deterministic demo mode.',
    '  --store <dir>       Directory for FsImprovementStore (default: ./.harness-store).',
    '  --incident <id>     Run only one incident fixture (inc-001..inc-005; repeatable or comma-separated).',
    '  --help, -h          Show this help.',
    '',
    'Live mode is selected automatically when OPENAI_API_KEY or ANTHROPIC_API_KEY is set and',
    'the matching @ai-sdk/openai or @ai-sdk/anthropic package is installed. Set',
    'INCIDENT_TRIAGE_MODEL to override the default model id. Programmatic callers can also',
    'pass a LanguageModel instance to runOptimization({ model }).',
  ].join('\n');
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

async function main(): Promise<void> {
  const parsed = parseOptimizeArgs(process.argv.slice(2));
  if (parsed.help) {
    console.log(printOptimizeUsage());
    return;
  }
  await runOptimization({
    demo: parsed.demo,
    storeDir: parsed.storeDir,
    incidentIds: parsed.incidentIds,
  });
}

if (isMainModule()) {
  main().catch((error: unknown) => {
    console.error(errorMessage(error));
    process.exitCode = 1;
  });
}
