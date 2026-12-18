import type {
  BehavioralContrast,
  CompositionDecision,
  CompositionResult,
  HarnessPatch,
  HarnessSurface,
  Lesson,
  ProposalScope,
} from './schemas';

export type ToolCallRecord = {
  tool: string;
  arguments: Record<string, unknown>;
  result?: unknown;
  error?: string;
};

export type TrajectoryStep = {
  index: number;
  role: 'system' | 'user' | 'assistant' | 'tool';
  content: string;
  toolCalls?: ToolCallRecord[];
  observation?: string;
};

export type Trajectory = {
  taskId: string;
  steps: TrajectoryStep[];
  output: string;
  success: boolean;
  score: number;
  metadata?: Record<string, unknown>;
};

export type TaskInput = {
  id: string;
  domain: string;
  prompt: string;
  successCriteria?: string[];
  metadata?: Record<string, unknown>;
};

export type ExecutionPhase = 'reference' | 'probe';

export type ToolExecutor = <T = unknown>(
  toolName: string,
  args: unknown,
  execute: () => Promise<T> | T,
) => Promise<T>;

export type ExecutionContext = {
  harness: HarnessSurface;
  task: TaskInput;
  phase: ExecutionPhase;
  patch?: HarnessPatch;
  iteration?: number;
  /** Isolated workspace directory for this execution, when workspace isolation is active. */
  workspaceDir?: string;
  /** Execute a tool through the active probe isolation layer. */
  executeTool?: ToolExecutor;
  /** Aliases for executeTool. */
  runTool?: ToolExecutor;
  callTool?: ToolExecutor;
};

export type AgentExecutor = (task: TaskInput, context: ExecutionContext) => Promise<Trajectory>;

export type ProposeInput = {
  task: TaskInput;
  harness: HarnessSurface;
  referenceTrajectory: Trajectory;
  lessons: Lesson[];
  scope: ProposalScope;
  count: number;
  iteration: number;
};

export interface Proposer {
  propose(input: ProposeInput): Promise<HarnessPatch[]>;
}

export type ProbeRecord = {
  id: string;
  taskId: string;
  patchId: string;
  patchIds: string[];
  scope: ProposalScope;
  iteration: number;
  harness: HarnessSurface;
  trajectory: Trajectory;
  patch?: HarnessPatch;
};

export type ComposeInput = {
  task: TaskInput;
  baseHarness: HarnessSurface;
  referenceTrajectory: Trajectory;
  patches: HarnessPatch[];
  probes: ProbeRecord[];
  contrasts: BehavioralContrast[];
  iteration: number;
};

export interface Composer {
  compose(input: ComposeInput): Promise<CompositionResult>;
}

export type IterationRecord = {
  iteration: number;
  baseHarness: HarnessSurface;
  patches: HarnessPatch[];
  probes: ProbeRecord[];
  contrasts: BehavioralContrast[];
  composition: CompositionResult;
  adopted: boolean;
  finalHarness: HarnessSurface;
};

export type ReflectInput = {
  task: TaskInput;
  baselineHarness: HarnessSurface;
  finalHarness: HarnessSurface;
  adopted: boolean;
  decision: CompositionDecision;
  referenceTrajectory: Trajectory;
  probes: ProbeRecord[];
  contrasts: BehavioralContrast[];
  iterations: IterationRecord[];
  existingLessons: Lesson[];
};

export interface Reflector {
  reflect(input: ReflectInput): Promise<Lesson[]>;
}

export interface ImprovementStore {
  getLessons(domain: string, limit?: number): Promise<Lesson[]>;
  saveLessons(lessons: Lesson[]): Promise<void>;
  saveAdoptedHarness(domain: string, taskId: string, harness: HarnessSurface): Promise<void>;
  getLatestHarness(domain: string): Promise<HarnessSurface | null>;
}

export type ProbeIsolationMeta = {
  taskId: string;
  patchId: string;
  iteration: number;
  index: number;
  /** Execution phase for this run. */
  phase?: ExecutionPhase;
  /** Execution context for this run, when invoked by the engine. */
  context?: ExecutionContext;
  /** Isolated workspace directory for this run, when workspace isolation is active. */
  workspaceDir?: string;
  /** Probe identifier, when available. */
  probeId?: string;
  /** Run identifier, when available. */
  runId?: string;
  /** Tool name when this invocation wraps a single tool call. */
  toolName?: string;
  /** Tool arguments when this invocation wraps a single tool call. */
  args?: unknown;
};

export type ProbeIsolationRunContext = {
  meta: ProbeIsolationMeta;
  phase?: ExecutionPhase;
  workspaceDir?: string;
  context?: ExecutionContext;
  executeTool?: ToolExecutor;
  runTool?: ToolExecutor;
  callTool?: ToolExecutor;
  invokeTool?: ToolExecutor;
};

export interface ProbeIsolation {
  readonly name?: string;
  run<T>(work: () => Promise<T>, meta: ProbeIsolationMeta): Promise<T>;
  executeTool?<T>(
    toolName: string,
    args: unknown,
    execute: () => Promise<T> | T,
    meta?: ProbeIsolationMeta,
  ): Promise<T>;
}

export type OptimizeMode = 'parallel' | 'sequential';

export type AdoptionMode = 'propose' | 'auto';

export type BudgetConfig = {
  maxTokens?: number;
  maxCostUsd?: number;
  costPer1kInputTokens?: number;
  costPer1kOutputTokens?: number;
};

export type BudgetUsage = {
  inputTokens: number;
  outputTokens: number;
  totalTokens: number;
  estimatedCostUsd: number;
};

export type EngineEvent =
  | { type: 'configure'; task: TaskInput; mode: OptimizeMode; k: number; concurrency: number }
  | { type: 'reference'; trajectory: Trajectory; harness: HarnessSurface }
  | { type: 'lessons'; domain: string; lessons: Lesson[] }
  | { type: 'propose'; iteration: number; scope: ProposalScope; patches: HarnessPatch[] }
  | { type: 'probe'; iteration: number; probe: ProbeRecord; contrast: BehavioralContrast }
  | {
      type: 'compose';
      iteration: number;
      composition: CompositionResult;
      harness: HarnessSurface;
      adopted: boolean;
    }
  | { type: 'reflect'; adopted: boolean; rawLessonCount: number; lessons: Lesson[] }
  | { type: 'persist'; adopted: boolean; harnessSaved: boolean; lessonsSaved: number }
  | { type: 'budget_exceeded'; usage: BudgetUsage; budget: BudgetConfig };

export type OptimizeOptions = {
  mode?: OptimizeMode;
  k?: number;
  concurrency?: number;
  isolation?: ProbeIsolation;
  store?: ImprovementStore;
  lessonLimit?: number;
  budget?: BudgetConfig;
  /** Defaults to `'propose'`: return the proposal without mutating the store. */
  adoptionMode?: AdoptionMode;
  onEvent?: (event: EngineEvent) => void;
};

export type CommitResult = {
  harnessSaved: boolean;
  lessonsSaved: number;
};

export type OptimizationResult = {
  adopted: boolean;
  decision: CompositionDecision;
  domain: string;
  taskId: string;
  baselineHarness: HarnessSurface;
  finalHarness: HarnessSurface;
  referenceTrajectory: Trajectory;
  probes: ProbeRecord[];
  contrasts: BehavioralContrast[];
  lessons: Lesson[];
  iterations: IterationRecord[];
  mode: OptimizeMode;
  k: number;
  adoptionMode: AdoptionMode;
  budgetExceeded: boolean;
  budgetUsage: BudgetUsage;
  /** Persist `finalHarness` and evidence-gated `lessons` to the store (idempotent). */
  commit: () => Promise<CommitResult>;
};

export type EngineDependencies = {
  executor: AgentExecutor;
  proposer: Proposer;
  composer: Composer;
  reflector: Reflector;
  isolation?: ProbeIsolation;
  store?: ImprovementStore;
};
