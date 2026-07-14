import type Anthropic from '@anthropic-ai/sdk';
import { describe, expect, it } from 'vitest';

import { runAgentLoop } from '../src/index.js';
import type { AgentLoopConfig, ToolOutcome } from '../src/index.js';
import { MockAnthropic } from './mock-client.js';
import { endTurn, toolUse, toolUseBlock } from './fixtures.js';

const TOOL: Anthropic.Tool = {
  name: 'add',
  description: 'Add two numbers',
  input_schema: { type: 'object', properties: {} },
};

function baseConfig(
  client: MockAnthropic,
  executeTool: AgentLoopConfig['executeTool']
): AgentLoopConfig {
  return {
    client,
    model: 'claude-test',
    system: 'You are a test agent.',
    messages: [{ role: 'user', content: 'add the numbers' }],
    tools: [TOOL],
    executeTool,
  };
}

function toolResultsOf(
  body: Anthropic.MessageStreamParams
): Array<{ tool_use_id: string; content: string; is_error?: boolean }> {
  const last = body.messages[body.messages.length - 1];
  return last?.content as unknown as Array<{
    tool_use_id: string;
    content: string;
    is_error?: boolean;
  }>;
}

describe('self-correction', () => {
  it('4. feeds a tool failure back as is_error and lets the model retry to success', async () => {
    const client = new MockAnthropic([
      { message: toolUse(toolUseBlock('t1', 'add', { a: 1 })) },
      { message: toolUse(toolUseBlock('t2', 'add', { a: 1, b: 2 })) },
      { message: endTurn('fixed it') },
    ]);

    let call = 0;
    const executeTool = (): Promise<ToolOutcome> => {
      call += 1;
      return Promise.resolve(
        call === 1 ? { ok: false, error: 'missing operand b' } : { ok: true, result: { sum: 3 } }
      );
    };

    const result = await runAgentLoop(baseConfig(client, executeTool));

    expect(result.status).toBe('completed');
    // The second model call must carry the failure as an is_error tool_result.
    const firstFeedback = toolResultsOf(client.calls[1]!)[0];
    expect(firstFeedback?.is_error).toBe(true);
    expect(firstFeedback?.content).toBe('missing operand b');
    if (result.status === 'completed') {
      expect(result.toolCalls.map((c) => c.ok)).toEqual([false, true]);
    }
  });

  it('5. catches a thrown executor and feeds the message back for self-correction', async () => {
    const client = new MockAnthropic([
      { message: toolUse(toolUseBlock('t1', 'add', {})) },
      { message: toolUse(toolUseBlock('t2', 'add', { a: 1, b: 2 })) },
      { message: endTurn('recovered') },
    ]);

    let call = 0;
    const executeTool = (): Promise<ToolOutcome> => {
      call += 1;
      if (call === 1) throw new Error('boom');
      return Promise.resolve({ ok: true, result: { sum: 3 } });
    };

    const result = await runAgentLoop(baseConfig(client, executeTool));

    expect(result.status).toBe('completed');
    const firstFeedback = toolResultsOf(client.calls[1]!)[0];
    expect(firstFeedback?.is_error).toBe(true);
    expect(firstFeedback?.content).toContain('boom');
  });
});
