import type Anthropic from '@anthropic-ai/sdk';

import type { ToolOutcome } from './index.js';

/**
 * Concatenate all text blocks in an assistant message. Tool-use iterations
 * usually carry no text; the final `end_turn` message is where the model
 * writes its answer.
 */
export function extractText(content: Anthropic.ContentBlock[]): string {
  return content
    .filter((b): b is Anthropic.TextBlock => b.type === 'text')
    .map((b) => b.text)
    .join('');
}

/**
 * Map a tool execution outcome to the `tool_result` block the API expects
 * back. Successes are serialized as JSON; failures are returned with
 * `is_error: true` so the model can read the failure reason and self-correct
 * on the next iteration instead of the loop aborting.
 */
export function toToolResultBlock(
  toolUseId: string,
  outcome: ToolOutcome
): Anthropic.ToolResultBlockParam {
  if (outcome.ok) {
    return {
      type: 'tool_result',
      tool_use_id: toolUseId,
      content: JSON.stringify(outcome.result ?? {}),
    };
  }
  return {
    type: 'tool_result',
    tool_use_id: toolUseId,
    content: outcome.error ?? 'Unknown tool error',
    is_error: true,
  };
}
