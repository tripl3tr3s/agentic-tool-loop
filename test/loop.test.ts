import type Anthropic from '@anthropic-ai/sdk';
import { describe, expect, it, vi } from 'vitest';

import { runAgentLoop } from '../src/index.js';
import type { AgentEvent, AgentLoopConfig, ToolOutcome } from '../src/index.js';
import { MockAnthropic } from './mock-client.js';
import { endTurn, maxTokens, nullStop, refusal, toolUse, toolUseBlock } from './fixtures.js';

const TOOL: Anthropic.Tool = {
  name: 'add',
  description: 'Add two numbers',
  input_schema: { type: 'object', properties: {} },
};

function baseConfig(client: MockAnthropic, over: Partial<AgentLoopConfig> = {}): AgentLoopConfig {
  return {
    client,
    model: 'claude-test',
    system: 'You are a test agent.',
    messages: [{ role: 'user', content: 'hi' }],
    tools: [TOOL],
    executeTool: (): Promise<ToolOutcome> => Promise.resolve({ ok: true, result: { done: true } }),
    ...over,
  };
}

// Read the tool_result blocks the loop appended for the previous turn.
function toolResultsOf(
  body: Anthropic.MessageStreamParams
): Array<{ type: string; tool_use_id: string; content: string; is_error?: boolean }> {
  const last = body.messages[body.messages.length - 1];
  return last?.content as unknown as Array<{
    type: string;
    tool_use_id: string;
    content: string;
    is_error?: boolean;
  }>;
}

describe('runAgentLoop', () => {
  it('1. resolves completed on an immediate end_turn with no tools', async () => {
    const client = new MockAnthropic([{ text: 'hello there', message: endTurn('hello there') }]);
    const result = await runAgentLoop(baseConfig(client, { tools: [] }));

    expect(result).toEqual({
      status: 'completed',
      text: 'hello there',
      iterations: 1,
      toolCalls: [],
    });
    // Empty tools array must be omitted from the request body.
    expect(client.calls[0]?.tools).toBeUndefined();
  });

  it('2. executes a single tool then completes on the next turn', async () => {
    const client = new MockAnthropic([
      { message: toolUse(toolUseBlock('t1', 'add', { a: 1, b: 2 })) },
      { text: 'sum is 3', message: endTurn('sum is 3') },
    ]);
    const executeTool = vi.fn<AgentLoopConfig['executeTool']>(() =>
      Promise.resolve({ ok: true, result: { sum: 3 } })
    );

    const result = await runAgentLoop(baseConfig(client, { executeTool }));

    expect(result.status).toBe('completed');
    expect(executeTool).toHaveBeenCalledExactlyOnceWith('add', { a: 1, b: 2 });
    if (result.status === 'completed') {
      expect(result.text).toBe('sum is 3');
      expect(result.iterations).toBe(2);
      expect(result.toolCalls).toEqual([
        { id: 't1', name: 'add', input: { a: 1, b: 2 }, ok: true },
      ]);
    }
  });

  it('3. executes multiple tool_use blocks from one turn in parallel', async () => {
    const client = new MockAnthropic([
      {
        message: toolUse(toolUseBlock('t1', 'add', { a: 1 }), toolUseBlock('t2', 'mul', { a: 2 })),
      },
      { message: endTurn('done') },
    ]);
    const executeTool = vi.fn<AgentLoopConfig['executeTool']>(() =>
      Promise.resolve({ ok: true, result: {} })
    );

    const result = await runAgentLoop(baseConfig(client, { executeTool }));

    expect(result.status).toBe('completed');
    expect(executeTool).toHaveBeenCalledTimes(2);
    if (result.status === 'completed') {
      expect(result.toolCalls.map((c) => c.name)).toEqual(['add', 'mul']);
    }
  });

  it('11. returns a matching tool_result for every tool_use id (no orphans)', async () => {
    const client = new MockAnthropic([
      {
        message: toolUse(
          toolUseBlock('t1', 'add', {}),
          toolUseBlock('t2', 'mul', {}),
          toolUseBlock('t3', 'sub', {})
        ),
      },
      { message: endTurn('done') },
    ]);

    await runAgentLoop(baseConfig(client));

    // The second request must carry a tool_result for each of t1, t2, t3.
    const results = toolResultsOf(client.calls[1]!);
    expect(results.every((r) => r.type === 'tool_result')).toBe(true);
    expect(new Set(results.map((r) => r.tool_use_id))).toEqual(new Set(['t1', 't2', 't3']));
  });

  it('6. resolves refused on stop_reason refusal', async () => {
    const client = new MockAnthropic([{ message: refusal() }]);
    const result = await runAgentLoop(baseConfig(client));
    expect(result).toEqual({ status: 'refused', iterations: 1 });
  });

  it('7. resolves incomplete on an unexpected stop_reason (max_tokens)', async () => {
    const client = new MockAnthropic([{ message: maxTokens() }]);
    const result = await runAgentLoop(baseConfig(client));
    expect(result).toEqual({ status: 'incomplete', reason: 'max_tokens', iterations: 1 });
  });

  it('7b. reports reason "unknown" when stop_reason is null', async () => {
    const client = new MockAnthropic([{ message: nullStop() }]);
    const result = await runAgentLoop(baseConfig(client));
    expect(result).toEqual({ status: 'incomplete', reason: 'unknown', iterations: 1 });
  });

  it('8. resolves max_iterations when the model never finishes', async () => {
    const client = new MockAnthropic([
      { message: toolUse(toolUseBlock('t1', 'add', {})) },
      { message: toolUse(toolUseBlock('t2', 'add', {})) },
      { message: toolUse(toolUseBlock('t3', 'add', {})) },
    ]);
    const result = await runAgentLoop(baseConfig(client, { maxIterations: 3 }));
    expect(result).toEqual({ status: 'max_iterations', iterations: 3 });
  });

  it('12. respects a custom maxIterations of 1', async () => {
    const client = new MockAnthropic([{ message: toolUse(toolUseBlock('t1', 'add', {})) }]);
    const result = await runAgentLoop(baseConfig(client, { maxIterations: 1 }));
    expect(result).toEqual({ status: 'max_iterations', iterations: 1 });
  });

  it('9. applies transformToolInput before the executor sees the input', async () => {
    const client = new MockAnthropic([
      { message: toolUse(toolUseBlock('t1', 'add', { a: 1 })) },
      { message: endTurn('ok') },
    ]);
    const executeTool = vi.fn<AgentLoopConfig['executeTool']>(() =>
      Promise.resolve({ ok: true, result: {} })
    );
    const transformToolInput = (_name: string, input: Record<string, unknown>) => ({
      ...input,
      orgId: 'tenant-42',
    });

    const result = await runAgentLoop(baseConfig(client, { executeTool, transformToolInput }));

    expect(executeTool).toHaveBeenCalledExactlyOnceWith('add', { a: 1, orgId: 'tenant-42' });
    if (result.status === 'completed') {
      expect(result.toolCalls[0]?.input).toEqual({ a: 1, orgId: 'tenant-42' });
    }
  });

  it('10. emits ordered streaming events', async () => {
    const client = new MockAnthropic([
      { message: toolUse(toolUseBlock('t1', 'add', {})) },
      { text: 'final answer', message: endTurn('final answer') },
    ]);
    const events: AgentEvent[] = [];

    await runAgentLoop(baseConfig(client, { onEvent: (e) => events.push(e) }));

    const types = events.map((e) => e.type);
    expect(types[0]).toBe('iteration');
    // A tool_call is emitted before its matching tool_result.
    expect(types.indexOf('tool_call')).toBeLessThan(types.indexOf('tool_result'));
    // Text deltas only stream on the final (second) iteration.
    expect(types.lastIndexOf('iteration')).toBeLessThan(types.indexOf('text_delta'));
    expect(
      events
        .filter((e) => e.type === 'text_delta')
        .map((e) => e.text)
        .join('')
    ).toBe('final answer');
  });

  it('serializes an ok outcome with no result as an empty object', async () => {
    const client = new MockAnthropic([
      { message: toolUse(toolUseBlock('t1', 'add', {})) },
      { message: endTurn('done') },
    ]);
    await runAgentLoop(baseConfig(client, { executeTool: () => Promise.resolve({ ok: true }) }));
    expect(toolResultsOf(client.calls[1]!)[0]?.content).toBe('{}');
  });

  it('falls back to a default message when a failed outcome has no error text', async () => {
    const client = new MockAnthropic([
      { message: toolUse(toolUseBlock('t1', 'add', {})) },
      { message: endTurn('done') },
    ]);
    await runAgentLoop(baseConfig(client, { executeTool: () => Promise.resolve({ ok: false }) }));
    const r = toolResultsOf(client.calls[1]!)[0];
    expect(r?.is_error).toBe(true);
    expect(r?.content).toBe('Unknown tool error');
  });

  it('passes thinking config through to the request when provided', async () => {
    const client = new MockAnthropic([{ message: endTurn('ok') }]);
    await runAgentLoop(baseConfig(client, { thinking: { type: 'enabled', budget_tokens: 1024 } }));
    expect(client.calls[0]?.thinking).toEqual({ type: 'enabled', budget_tokens: 1024 });
  });

  it('does not mutate the caller-provided messages array', async () => {
    const client = new MockAnthropic([
      { message: toolUse(toolUseBlock('t1', 'add', {})) },
      { message: endTurn('done') },
    ]);
    const messages: Anthropic.MessageParam[] = [{ role: 'user', content: 'hi' }];
    await runAgentLoop(baseConfig(client, { messages }));
    expect(messages).toHaveLength(1);
  });
});
