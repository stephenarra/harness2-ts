import { describe, expect, it } from 'vitest';
import {
  applyPatch,
  composePatches,
  diffHarness,
  HarnessPatchSchema,
  HarnessSurfaceSchema,
  type HarnessPatch,
  type HarnessSurface,
} from '../src/index';

function makeSurface(overrides: Partial<HarnessSurface> = {}): HarnessSurface {
  return {
    version: '1.0.0',
    instructions: 'Base instructions.',
    guardrails: ['First guardrail', 'Second guardrail'],
    toolGuidance: { search: 'Search carefully.' },
    skills: [{ name: 'existing-skill', description: 'Existing skill', content: 'Existing content' }],
    memory: [{ id: 'memory-existing', content: 'Existing memory' }],
    ...overrides,
  };
}

function makePatch(overrides: Partial<HarnessPatch> & Pick<HarnessPatch, 'ops'>): HarnessPatch {
  return {
    id: 'patch-1',
    scope: 'domain',
    hypothesis: 'Test hypothesis.',
    ...overrides,
  };
}

describe('applyPatch', () => {
  it('replaces instructions, bumps the version, and leaves the original untouched', () => {
    const surface = makeSurface();
    const snapshot = structuredClone(surface);

    const result = applyPatch(
      surface,
      makePatch({ ops: [{ op: 'replace_instructions', instructions: 'New instructions.' }] }),
    );

    expect(result.instructions).toBe('New instructions.');
    expect(result.version).toBe('1.0.1');
    expect(result).not.toBe(surface);
    expect(surface).toEqual(snapshot);

    // Returned nested structures must not alias the input.
    result.guardrails.push('Mutated');
    expect(surface).toEqual(snapshot);
  });

  it('appends guardrails without mutating the original array', () => {
    const surface = makeSurface();
    const snapshot = structuredClone(surface);

    const result = applyPatch(
      surface,
      makePatch({ ops: [{ op: 'add_guardrail', guardrail: 'New guardrail' }] }),
    );

    expect(result.guardrails).toEqual(['First guardrail', 'Second guardrail', 'New guardrail']);
    expect(surface.guardrails).toEqual(snapshot.guardrails);
    expect(result.guardrails).not.toBe(surface.guardrails);
  });

  it('removes a guardrail by index and safely ignores out-of-bounds indexes', () => {
    const surface = makeSurface();

    const removed = applyPatch(
      surface,
      makePatch({ ops: [{ op: 'remove_guardrail', index: 1 }] }),
    );
    expect(removed.guardrails).toEqual(['First guardrail']);

    const tooHigh = applyPatch(
      surface,
      makePatch({ id: 'patch-high', ops: [{ op: 'remove_guardrail', index: 99 }] }),
    );
    expect(tooHigh.guardrails).toEqual(['First guardrail', 'Second guardrail']);

    const tooLow = applyPatch(
      surface,
      makePatch({ id: 'patch-low', ops: [{ op: 'remove_guardrail', index: -1 }] }),
    );
    expect(tooLow.guardrails).toEqual(['First guardrail', 'Second guardrail']);
    expect(surface.guardrails).toEqual(['First guardrail', 'Second guardrail']);
  });

  it('sets tool guidance by adding new tools and updating existing ones immutably', () => {
    const surface = makeSurface();
    const snapshot = structuredClone(surface);

    const result = applyPatch(
      surface,
      makePatch({
        ops: [
          { op: 'set_tool_guidance', tool: 'search', guidance: 'Updated search guidance.' },
          { op: 'set_tool_guidance', tool: 'refund', guidance: 'Verify order first.' },
        ],
      }),
    );

    expect(result.toolGuidance).toEqual({
      search: 'Updated search guidance.',
      refund: 'Verify order first.',
    });
    expect(result.toolGuidance).not.toBe(surface.toolGuidance);
    expect(surface).toEqual(snapshot);
  });

  it('upserts skills by name without mutating the original skills', () => {
    const surface = makeSurface();
    const snapshot = structuredClone(surface);

    const added = applyPatch(
      surface,
      makePatch({
        ops: [
          {
            op: 'upsert_skill',
            skill: { name: 'new-skill', description: 'New', content: 'New content' },
          },
        ],
      }),
    );
    expect(added.skills).toHaveLength(2);
    expect(added.skills[1]?.name).toBe('new-skill');

    const updated = applyPatch(
      surface,
      makePatch({
        id: 'patch-update',
        ops: [
          {
            op: 'upsert_skill',
            skill: { name: 'existing-skill', description: 'Updated', content: 'Updated content' },
          },
        ],
      }),
    );
    expect(updated.skills).toHaveLength(1);
    expect(updated.skills[0]?.description).toBe('Updated');
    expect(updated.skills[0]?.content).toBe('Updated content');
    expect(surface).toEqual(snapshot);
  });

  it('adds memory entries and generates an id when omitted', () => {
    const surface = makeSurface();
    const snapshot = structuredClone(surface);

    const result = applyPatch(
      surface,
      makePatch({
        id: 'patch-memory',
        ops: [
          { op: 'add_memory', memory: { id: 'memory-explicit', content: 'Explicit memory.' } },
          { op: 'add_memory', memory: { content: 'Generated id memory.' } },
        ],
      }),
    );

    expect(result.memory).toHaveLength(3);
    expect(result.memory[1]).toMatchObject({ id: 'memory-explicit', content: 'Explicit memory.' });
    expect(result.memory[2]?.content).toBe('Generated id memory.');
    expect(result.memory[2]?.id).toBe('memory-patch-memory');
    expect(surface.memory).toEqual(snapshot.memory);
  });

  it('handles every op in one patch without mutating the input surface', () => {
    const surface = makeSurface();
    const snapshot = structuredClone(surface);

    const result = applyPatch(
      surface,
      makePatch({
        ops: [
          { op: 'replace_instructions', instructions: 'Combined instructions.' },
          { op: 'add_guardrail', guardrail: 'Combined guardrail' },
          { op: 'remove_guardrail', index: 0 },
          { op: 'set_tool_guidance', tool: 'refund', guidance: 'Refund guidance.' },
          {
            op: 'upsert_skill',
            skill: { name: 'combined-skill', description: 'Combined', content: 'Combined' },
          },
          { op: 'add_memory', memory: { content: 'Combined memory.' } },
        ],
      }),
    );

    expect(result.instructions).toBe('Combined instructions.');
    expect(result.guardrails).toEqual(['Second guardrail', 'Combined guardrail']);
    expect(result.toolGuidance.refund).toBe('Refund guidance.');
    expect(result.skills.some((skill) => skill.name === 'combined-skill')).toBe(true);
    expect(result.memory.some((entry) => entry.content === 'Combined memory.')).toBe(true);
    expect(surface).toEqual(snapshot);
  });

  it('validates patches and surfaces', () => {
    const surface = makeSurface();

    expect(() =>
      applyPatch(surface, {
        id: 'bad',
        scope: 'domain',
        hypothesis: 'No ops',
        ops: [],
      } as unknown as HarnessPatch),
    ).toThrow();

    expect(() =>
      applyPatch(surface, {
        id: 'bad',
        scope: 'invalid-scope',
        hypothesis: 'Bad scope',
        ops: [{ op: 'add_guardrail', guardrail: 'x' }],
      } as unknown as HarnessPatch),
    ).toThrow();

    expect(() =>
      applyPatch(surface, {
        id: 'bad',
        scope: 'domain',
        hypothesis: 'Unknown op',
        ops: [{ op: 'unknown_op' }],
      } as unknown as HarnessPatch),
    ).toThrow();

    expect(() =>
      applyPatch({ ...surface, version: '' }, makePatch({ ops: [{ op: 'add_guardrail', guardrail: 'x' }] })),
    ).toThrow();
  });
});

describe('composePatches', () => {
  it('applies patches in order and returns a fresh surface', () => {
    const surface = makeSurface();
    const snapshot = structuredClone(surface);

    const result = composePatches(surface, [
      makePatch({ id: 'patch-a', ops: [{ op: 'replace_instructions', instructions: 'First.' }] }),
      makePatch({ id: 'patch-b', ops: [{ op: 'add_guardrail', guardrail: 'Second.' }] }),
    ]);

    expect(result.instructions).toBe('First.');
    expect(result.guardrails).toEqual(['First guardrail', 'Second guardrail', 'Second.']);
    expect(result.version).toBe('1.0.2');
    expect(surface).toEqual(snapshot);

    const empty = composePatches(surface, []);
    expect(empty).toEqual(surface);
    expect(empty).not.toBe(surface);
  });

  it('returns an object that matches the schema', () => {
    const result = composePatches(makeSurface(), []);
    expect(HarnessSurfaceSchema.parse(result)).toEqual(result);
    expect(HarnessPatchSchema.safeParse({ id: '', scope: 'domain', hypothesis: 'x', ops: [] }).success).toBe(false);
  });
});

describe('diffHarness', () => {
  it('reports no changes for identical harnesses', () => {
    const surface = makeSurface();
    expect(diffHarness(surface, structuredClone(surface))).toBe(
      'No changes between harness 1.0.0 and 1.0.0.',
    );
  });

  it('produces a readable diff for instructions, guardrails, tools, skills, and memory', () => {
    const before = makeSurface();
    const after = applyPatch(
      before,
      makePatch({
        id: 'patch-diff',
        ops: [
          { op: 'replace_instructions', instructions: 'Updated instructions.' },
          { op: 'remove_guardrail', index: 0 },
          { op: 'add_guardrail', guardrail: 'Added guardrail' },
          { op: 'set_tool_guidance', tool: 'search', guidance: 'Updated search guidance.' },
          {
            op: 'upsert_skill',
            skill: { name: 'existing-skill', description: 'Changed', content: 'Changed' },
          },
          { op: 'add_memory', memory: { id: 'memory-new', content: 'New memory.' } },
        ],
      }),
    );

    const diff = diffHarness(before, after);
    expect(diff).toContain('--- harness 1.0.0');
    expect(diff).toContain('+++ harness 1.0.1');
    expect(diff).toContain('- Base instructions.');
    expect(diff).toContain('+ Updated instructions.');
    expect(diff).toContain('- First guardrail');
    expect(diff).toContain('+ Added guardrail');
    expect(diff).toContain('- toolGuidance.search: Search carefully.');
    expect(diff).toContain('+ toolGuidance.search: Updated search guidance.');
    expect(diff).toContain('- skill existing-skill:');
    expect(diff).toContain('+ skill existing-skill:');
    expect(diff).toContain('+ memory memory-new:');
  });
});
