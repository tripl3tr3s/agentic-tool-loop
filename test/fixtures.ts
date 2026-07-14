import type Anthropic from '@anthropic-ai/sdk';

// Minimal usage object; the loop never reads it, so the exact shape is irrelevant.
const USAGE = { input_tokens: 10, output_tokens: 5 } as unknown as Anthropic.Usage;

function makeMessage(
  stopReason: Anthropic.Message['stop_reason'],
  content: Anthropic.ContentBlock[]
): Anthropic.Message {
  return {
    id: 'msg_test',
    type: 'message',
    role: 'assistant',
    model: 'claude-test',
    content,
    stop_reason: stopReason,
    stop_sequence: null,
    usage: USAGE,
  } as Anthropic.Message;
}

export function textBlock(text: string): Anthropic.TextBlock {
  return { type: 'text', text, citations: null } as unknown as Anthropic.TextBlock;
}

export function toolUseBlock(
  id: string,
  name: string,
  input: Record<string, unknown>
): Anthropic.ToolUseBlock {
  return { type: 'tool_use', id, name, input } as unknown as Anthropic.ToolUseBlock;
}

export function endTurn(text: string): Anthropic.Message {
  return makeMessage('end_turn', [textBlock(text)]);
}

export function toolUse(...blocks: Anthropic.ToolUseBlock[]): Anthropic.Message {
  return makeMessage('tool_use', blocks);
}

export function refusal(): Anthropic.Message {
  return makeMessage('refusal', []);
}

export function maxTokens(text = ''): Anthropic.Message {
  return makeMessage('max_tokens', text ? [textBlock(text)] : []);
}

export function nullStop(): Anthropic.Message {
  return makeMessage(null, []);
}
