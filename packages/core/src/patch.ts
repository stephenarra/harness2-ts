import {
  HarnessPatchSchema,
  HarnessSurfaceSchema,
  type HarnessPatch,
  type HarnessSurface,
  type MemoryEntry,
  type Skill,
} from './schemas';

function createMemoryId(existing: readonly MemoryEntry[], patchId: string): string {
  const base = `memory-${patchId.replace(/[^a-zA-Z0-9._-]+/g, '-')}`;
  const ids = new Set(
    existing
      .map((entry) => entry.id)
      .filter((id): id is string => typeof id === 'string' && id.length > 0),
  );
  if (!ids.has(base)) return base;
  let counter = 2;
  while (ids.has(`${base}-${counter}`)) counter += 1;
  return `${base}-${counter}`;
}

/**
 * Bump a harness version string after a patch is applied.
 *
 * - Semver strings bump the patch segment: 1.0.0 -> 1.0.1.
 * - `vN` and plain integer strings increment: v1 -> v2, 1 -> 2.
 * - Any other string is annotated with the patch id.
 */
export function bumpHarnessVersion(version: string, patchId: string): string {
  const trimmed = version.trim();
  const semver = /^(\d+)\.(\d+)\.(\d+)$/.exec(trimmed);
  if (semver) {
    const major = Number(semver[1]);
    const minor = Number(semver[2]);
    const patch = Number(semver[3]);
    return `${major}.${minor}.${patch + 1}`;
  }
  const vNumber = /^v(\d+)$/.exec(trimmed);
  if (vNumber) return `v${Number(vNumber[1]) + 1}`;
  const number = /^(\d+)$/.exec(trimmed);
  if (number) return `${Number(number[1]) + 1}`;
  const safePatchId = patchId.replace(/[^a-zA-Z0-9._-]+/g, '-') || 'patch';
  return `${version}+${safePatchId}`;
}

/**
 * Apply a patch to a harness surface without mutating the input.
 *
 * Both the surface and the patch are validated with their Zod schemas. The
 * returned surface is a fresh object graph and carries a bumped version.
 * `remove_guardrail` ignores out-of-bounds indexes instead of throwing.
 */
export function applyPatch(surface: HarnessSurface, patch: HarnessPatch): HarnessSurface {
  const current = HarnessSurfaceSchema.parse(surface);
  const validatedPatch = HarnessPatchSchema.parse(patch);

  let instructions = current.instructions;
  const guardrails = [...current.guardrails];
  const toolGuidance: Record<string, string> = { ...current.toolGuidance };
  const skills: Skill[] = current.skills.map((skill) => ({ ...skill }));
  const memory: MemoryEntry[] = current.memory.map((entry) => ({ ...entry }));

  for (const op of validatedPatch.ops) {
    switch (op.op) {
      case 'replace_instructions': {
        instructions = op.instructions;
        break;
      }
      case 'add_guardrail': {
        guardrails.push(op.guardrail);
        break;
      }
      case 'remove_guardrail': {
        if (Number.isInteger(op.index) && op.index >= 0 && op.index < guardrails.length) {
          guardrails.splice(op.index, 1);
        }
        break;
      }
      case 'set_tool_guidance': {
        toolGuidance[op.tool] = op.guidance;
        break;
      }
      case 'upsert_skill': {
        const nextSkill: Skill = { ...op.skill };
        const existingIndex = skills.findIndex((skill) => skill.name === nextSkill.name);
        if (existingIndex >= 0) {
          skills[existingIndex] = nextSkill;
        } else {
          skills.push(nextSkill);
        }
        break;
      }
      case 'add_memory': {
        const nextMemory: MemoryEntry = { ...op.memory };
        if (!nextMemory.id) {
          nextMemory.id = createMemoryId(memory, validatedPatch.id);
        }
        memory.push(nextMemory);
        break;
      }
      default: {
        const exhaustive: never = op;
        void exhaustive;
      }
    }
  }

  const next: HarnessSurface = {
    ...current,
    version: bumpHarnessVersion(current.version, validatedPatch.id),
    instructions,
    guardrails,
    toolGuidance,
    skills,
    memory,
    ...(current.metadata !== undefined ? { metadata: { ...current.metadata } } : {}),
  };

  return HarnessSurfaceSchema.parse(next);
}

/** Apply a sequence of patches in order, returning a fresh surface. */
export function composePatches(surface: HarnessSurface, patches: HarnessPatch[]): HarnessSurface {
  if (!Array.isArray(patches)) {
    throw new TypeError('patches must be an array');
  }
  let current = HarnessSurfaceSchema.parse(surface);
  for (const patch of patches) {
    current = applyPatch(current, patch);
  }
  return current;
}

function stableStringify(value: unknown): string {
  if (value === null || typeof value !== 'object') {
    return JSON.stringify(value) ?? String(value);
  }
  if (Array.isArray(value)) {
    return `[${value.map((item) => stableStringify(item)).join(',')}]`;
  }
  const entries = Object.entries(value as Record<string, unknown>)
    .filter(([, entryValue]) => entryValue !== undefined)
    .sort(([left], [right]) => left.localeCompare(right));
  return `{${entries.map(([key, entryValue]) => `${JSON.stringify(key)}:${stableStringify(entryValue)}`).join(',')}}`;
}

function diffStringArrays(
  before: readonly string[],
  after: readonly string[],
): { removed: string[]; added: string[] } {
  const counts = new Map<string, number>();
  for (const item of before) {
    counts.set(item, (counts.get(item) ?? 0) + 1);
  }
  const added: string[] = [];
  for (const item of after) {
    const count = counts.get(item) ?? 0;
    if (count > 0) {
      counts.set(item, count - 1);
    } else {
      added.push(item);
    }
  }
  const removed: string[] = [];
  for (const item of before) {
    const count = counts.get(item) ?? 0;
    if (count > 0) {
      removed.push(item);
      counts.set(item, count - 1);
    }
  }
  return { removed, added };
}

/** Produce a human-readable line diff between two harness surfaces. */
export function diffHarness(before: HarnessSurface, after: HarnessSurface): string {
  const a = HarnessSurfaceSchema.parse(before);
  const b = HarnessSurfaceSchema.parse(after);

  if (stableStringify(a) === stableStringify(b)) {
    return `No changes between harness ${a.version} and ${b.version}.`;
  }

  const lines: string[] = [`--- harness ${a.version}`, `+++ harness ${b.version}`];

  if (a.version !== b.version) {
    lines.push(`~ version: ${a.version} -> ${b.version}`);
  }

  if (a.instructions !== b.instructions) {
    lines.push('~ instructions');
    for (const line of a.instructions.split('\n')) lines.push(`- ${line}`);
    for (const line of b.instructions.split('\n')) lines.push(`+ ${line}`);
  }

  const guardrailDiff = diffStringArrays(a.guardrails, b.guardrails);
  if (guardrailDiff.removed.length > 0 || guardrailDiff.added.length > 0) {
    lines.push('~ guardrails');
    for (const guardrail of guardrailDiff.removed) lines.push(`- ${guardrail}`);
    for (const guardrail of guardrailDiff.added) lines.push(`+ ${guardrail}`);
  }

  const tools = [...new Set([...Object.keys(a.toolGuidance), ...Object.keys(b.toolGuidance)])].sort();
  for (const tool of tools) {
    const previous = a.toolGuidance[tool];
    const next = b.toolGuidance[tool];
    if (previous === next) continue;
    if (previous === undefined) {
      lines.push(`+ toolGuidance.${tool}: ${next}`);
    } else if (next === undefined) {
      lines.push(`- toolGuidance.${tool}: ${previous}`);
    } else {
      lines.push(`- toolGuidance.${tool}: ${previous}`);
      lines.push(`+ toolGuidance.${tool}: ${next}`);
    }
  }

  const beforeSkills = new Map(a.skills.map((skill) => [skill.name, skill]));
  const afterSkills = new Map(b.skills.map((skill) => [skill.name, skill]));
  const skillNames = [...new Set([...beforeSkills.keys(), ...afterSkills.keys()])].sort();
  for (const name of skillNames) {
    const previous = beforeSkills.get(name);
    const next = afterSkills.get(name);
    if (previous && next && stableStringify(previous) === stableStringify(next)) continue;
    if (!previous) {
      lines.push(`+ skill ${name}: ${stableStringify(next)}`);
    } else if (!next) {
      lines.push(`- skill ${name}: ${stableStringify(previous)}`);
    } else {
      lines.push(`- skill ${name}: ${stableStringify(previous)}`);
      lines.push(`+ skill ${name}: ${stableStringify(next)}`);
    }
  }

  const memoryKey = (entry: MemoryEntry, index: number): string => entry.id ?? `#${index}`;
  const beforeMemory = new Map(a.memory.map((entry, index) => [memoryKey(entry, index), entry]));
  const afterMemory = new Map(b.memory.map((entry, index) => [memoryKey(entry, index), entry]));
  const memoryKeys = [...new Set([...beforeMemory.keys(), ...afterMemory.keys()])].sort();
  for (const key of memoryKeys) {
    const previous = beforeMemory.get(key);
    const next = afterMemory.get(key);
    if (previous && next && stableStringify(previous) === stableStringify(next)) continue;
    if (!previous) {
      lines.push(`+ memory ${key}: ${stableStringify(next)}`);
    } else if (!next) {
      lines.push(`- memory ${key}: ${stableStringify(previous)}`);
    } else {
      lines.push(`- memory ${key}: ${stableStringify(previous)}`);
      lines.push(`+ memory ${key}: ${stableStringify(next)}`);
    }
  }

  if (stableStringify(a.metadata ?? null) !== stableStringify(b.metadata ?? null)) {
    lines.push('~ metadata');
    lines.push(`- ${stableStringify(a.metadata ?? null)}`);
    lines.push(`+ ${stableStringify(b.metadata ?? null)}`);
  }

  return lines.join('\n');
}
