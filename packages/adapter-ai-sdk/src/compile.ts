import type { HarnessSurface, MemoryEntry, Skill } from '@harness2-ts/core';

function normalizeText(value: string | undefined): string {
  return typeof value === 'string' ? value.trim() : '';
}

function formatSkill(skill: Skill): string {
  const lines: string[] = [`### ${skill.name}`];
  const description = normalizeText(skill.description);
  if (description.length > 0) lines.push(description);

  const instructions = normalizeText(skill.instructions);
  if (instructions.length > 0) lines.push(instructions);

  const content = normalizeText(skill.content);
  if (content.length > 0) lines.push(content);

  const tags = (skill.tags ?? []).map((tag) => tag.trim()).filter((tag) => tag.length > 0);
  if (tags.length > 0) lines.push(`Tags: ${tags.join(', ')}`);

  return lines.join('\n');
}

function formatMemoryEntry(entry: MemoryEntry): string {
  const content = normalizeText(entry.content);
  const tags = (entry.tags ?? []).map((tag) => tag.trim()).filter((tag) => tag.length > 0);
  const suffix = tags.length > 0 ? ` (tags: ${tags.join(', ')})` : '';
  return `- ${content}${suffix}`;
}

/**
 * Compile a HarnessSurface into a structured system prompt containing its
 * instructions, guardrails, skills, and memory. Tool guidance is applied to
 * individual tool descriptions via `augmentToolsWithHarness`.
 */
export function compileHarnessInstructions(harness: HarnessSurface): string {
  const sections: string[] = [];

  const instructions = normalizeText(harness.instructions);
  sections.push(
    ['# Instructions', instructions.length > 0 ? instructions : 'Follow the task carefully.'].join(
      '\n\n',
    ),
  );

  const guardrails = (harness.guardrails ?? [])
    .map((guardrail) => guardrail.trim())
    .filter((guardrail) => guardrail.length > 0);
  if (guardrails.length > 0) {
    sections.push(['# Guardrails', ...guardrails.map((guardrail) => `- ${guardrail}`)].join('\n'));
  }

  const skills = harness.skills ?? [];
  if (skills.length > 0) {
    sections.push(['# Skills', ...skills.map((skill) => formatSkill(skill))].join('\n\n'));
  }

  const memory = harness.memory ?? [];
  if (memory.length > 0) {
    sections.push(['# Memory', ...memory.map((entry) => formatMemoryEntry(entry))].join('\n'));
  }

  return sections.join('\n\n').trim();
}

export type ToolExecute = (input: any, options?: any) => any;

export type WrapTool = (toolName: string, execute: ToolExecute) => ToolExecute;

export type HarnessAugmentableTool = {
  description?: string;
  execute?: ToolExecute;
  [key: string]: unknown;
};

function prefersExecuteFirst(wrapTool: WrapTool): boolean {
  let source = '';
  try {
    source = Function.prototype.toString.call(wrapTool).trim();
  } catch {
    return false;
  }
  let firstParam = '';
  const parenthesized = /^(?:async\s+)?(?:function[^(]*)?\(([^)]*)\)/.exec(source);
  if (parenthesized) {
    firstParam = (parenthesized[1] ?? '').split(',')[0]?.trim() ?? '';
  } else {
    const single = /^(?:async\s+)?([A-Za-z0-9_$]+)\s*=>/.exec(source);
    if (single) firstParam = single[1] ?? '';
  }
  if (firstParam.length === 0) return false;
  return /^(execute|exec|fn|handler|originalExecute|toolExecute)$/i.test(firstParam);
}

function invokeWrapTool(
  wrapTool: WrapTool,
  toolName: string,
  execute: ToolExecute,
): ToolExecute {
  const fn = wrapTool as unknown as (...args: unknown[]) => unknown;
  if (fn.length === 1) return fn(execute) as ToolExecute;
  const executeFirst = prefersExecuteFirst(wrapTool);
  try {
    const wrapped = executeFirst ? fn(execute, toolName) : fn(toolName, execute);
    if (typeof wrapped === 'function') return wrapped as ToolExecute;
  } catch {
    // Fall through and support the reversed argument order.
  }
  const wrapped = executeFirst ? fn(toolName, execute) : fn(execute, toolName);
  if (typeof wrapped !== 'function') {
    throw new TypeError(`wrapTool must return a function for tool "${toolName}"`);
  }
  return wrapped as ToolExecute;
}

/**
 * Augment tool descriptions with `harness.toolGuidance` and optionally wrap
 * each tool's `execute` function (e.g. for probe isolation). Inputs are not
 * mutated.
 */
export function augmentToolsWithHarness<T extends Record<string, any>>(
  tools: T,
  harness: HarnessSurface,
  wrapTool?: WrapTool,
): T {
  if (!tools || typeof tools !== 'object') return tools;

  const augmented: Record<string, any> = {};
  for (const [toolName, tool] of Object.entries(tools)) {
    if (!tool || typeof tool !== 'object') {
      augmented[toolName] = tool;
      continue;
    }

    const next: Record<string, unknown> = { ...(tool as Record<string, unknown>) };
    const guidance = normalizeText(harness.toolGuidance?.[toolName]);
    if (guidance.length > 0) {
      const existing =
        typeof (tool as HarnessAugmentableTool).description === 'string'
          ? (tool as HarnessAugmentableTool).description?.trim() ?? ''
          : '';
      next.description =
        existing.length > 0 ? `${existing}\n\nHarness guidance: ${guidance}` : guidance;
    }

    const execute = (tool as HarnessAugmentableTool).execute;
    if (wrapTool && typeof execute === 'function') {
      next.execute = invokeWrapTool(wrapTool, toolName, execute);
    }

    augmented[toolName] = next;
  }

  return augmented as T;
}
