import { z } from 'zod';

export const ProposalScopeSchema = z.enum(['invariant', 'domain']);
export type ProposalScope = z.infer<typeof ProposalScopeSchema>;

export const CompositionDecisionSchema = z.enum(['adopt', 'keep_baseline']);
export type CompositionDecision = z.infer<typeof CompositionDecisionSchema>;

export const SkillSchema = z
  .object({
    name: z.string().min(1),
    description: z.string().optional(),
    content: z.string().optional(),
    instructions: z.string().optional(),
    tags: z.array(z.string()).optional(),
  })
  .passthrough();
export type Skill = z.infer<typeof SkillSchema>;

export const MemoryEntrySchema = z
  .object({
    id: z.string().min(1).optional(),
    content: z.string().min(1),
    tags: z.array(z.string()).optional(),
  })
  .passthrough();
export type MemoryEntry = z.infer<typeof MemoryEntrySchema>;

export const HarnessSurfaceSchema = z
  .object({
    version: z.string().min(1),
    instructions: z.string(),
    guardrails: z.array(z.string()),
    toolGuidance: z.record(z.string(), z.string()),
    skills: z.array(SkillSchema),
    memory: z.array(MemoryEntrySchema),
    metadata: z.record(z.string(), z.unknown()).optional(),
  })
  .passthrough();
export type HarnessSurface = z.infer<typeof HarnessSurfaceSchema>;

export const ReplaceInstructionsOpSchema = z
  .object({
    op: z.literal('replace_instructions'),
    instructions: z.string(),
  })
  .passthrough();

export const AddGuardrailOpSchema = z
  .object({
    op: z.literal('add_guardrail'),
    guardrail: z.string(),
  })
  .passthrough();

export const RemoveGuardrailOpSchema = z
  .object({
    op: z.literal('remove_guardrail'),
    index: z.number().int(),
  })
  .passthrough();

export const SetToolGuidanceOpSchema = z
  .object({
    op: z.literal('set_tool_guidance'),
    tool: z.string().min(1),
    guidance: z.string(),
  })
  .passthrough();

export const UpsertSkillOpSchema = z
  .object({
    op: z.literal('upsert_skill'),
    skill: SkillSchema,
  })
  .passthrough();

export const AddMemoryOpSchema = z
  .object({
    op: z.literal('add_memory'),
    memory: MemoryEntrySchema,
  })
  .passthrough();

export const PatchOpSchema = z.discriminatedUnion('op', [
  ReplaceInstructionsOpSchema,
  AddGuardrailOpSchema,
  RemoveGuardrailOpSchema,
  SetToolGuidanceOpSchema,
  UpsertSkillOpSchema,
  AddMemoryOpSchema,
]);
export type PatchOp = z.infer<typeof PatchOpSchema>;

export const HarnessPatchSchema = z
  .object({
    id: z.string().min(1),
    scope: ProposalScopeSchema,
    hypothesis: z.string().min(1),
    ops: z.array(PatchOpSchema).min(1),
  })
  .passthrough();
export type HarnessPatch = z.infer<typeof HarnessPatchSchema>;

export const BehavioralContrastSchema = z
  .object({
    probeId: z.string().optional(),
    taskId: z.string().min(1),
    patchId: z.string().optional(),
    patchIds: z.array(z.string()).optional(),
    scope: ProposalScopeSchema.optional(),
    referenceScore: z.number(),
    probeScore: z.number(),
    scoreDelta: z.number(),
    referenceSuccess: z.boolean(),
    probeSuccess: z.boolean(),
    improved: z.boolean(),
    referenceSummary: z.string(),
    probeSummary: z.string(),
    contrastSummary: z.string(),
    metadata: z.record(z.string(), z.unknown()).optional(),
  })
  .passthrough();
export type BehavioralContrast = z.infer<typeof BehavioralContrastSchema>;

export const CompositionResultSchema = z
  .object({
    decision: CompositionDecisionSchema,
    harness: HarnessSurfaceSchema.nullable().optional(),
    rationale: z.string().default(''),
    selectedPatchIds: z.array(z.string()).optional(),
  })
  .passthrough();
export type CompositionResult = z.infer<typeof CompositionResultSchema>;

export const LessonEvidenceSchema = z
  .object({
    taskId: z.string(),
    contrastSummary: z.string(),
    referenceScore: z.number().optional(),
    probeScore: z.number().optional(),
    probeId: z.string().optional(),
    patchId: z.string().optional(),
  })
  .passthrough();
export type LessonEvidence = z.infer<typeof LessonEvidenceSchema>;

export const LessonSchema = z
  .object({
    id: z.string().min(1),
    domain: z.string().min(1),
    scope: ProposalScopeSchema.optional(),
    patchId: z.string().optional(),
    hypothesis: z.string().optional(),
    summary: z.string().optional(),
    lesson: z.string().optional(),
    evidence: LessonEvidenceSchema,
    tags: z.array(z.string()).optional(),
    createdAt: z.string().optional(),
  })
  .passthrough();
export type Lesson = z.infer<typeof LessonSchema>;
