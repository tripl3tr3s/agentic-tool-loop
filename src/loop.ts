import type Anthropic from '@anthropic-ai/sdk';

import type { AgentLoopConfig, AgentResult, ToolCallRecord, ToolOutcome } from './index.js';
import { extractText, toToolResultBlock } from './tool-results.js';

const DEFAULT_MAX_ITERATIONS = 6;
const DEFAULT_MAX_TOKENS = 8192;

/**
 * Run a bounded, self-correcting agentic tool-use loop against the Anthropic
 * Messages API.
 *
 * Each iteration streams one model turn and branches on `stop_reason`:
 *
 *   - `end_turn`  the model is done -> resolves `completed` with its text.
 *   - `tool_use`  execute every requested tool in parallel, feed each result
 *                 back as a `tool_result` (failures carry `is_error: true` so
 *                 the model can self-correct), then continue the loop.
 *   - `refusal`   the model declined for policy reasons -> resolves `refused`.
 *   - anything else (e.g. `max_tokens`) -> resolves `incomplete`.
 *
 * If the model never reaches `end_turn` within `maxIterations`, the loop
 * resolves `max_iterations` rather than running forever.
 *
 * The loop owns none of your domain logic: tool execution is injected via
 * `executeTool`, and tool inputs may be rewritten via `transformToolInput`.
 */
export async function runAgentLoop(config: AgentLoopConfig): Promise<AgentResult> {
  const { client, model, system, tools, executeTool, transformToolInput, onEvent, thinking } =
    config;
  const maxIterations = config.maxIterations ?? DEFAULT_MAX_ITERATIONS;
  const maxTokens = config.maxTokens ?? DEFAULT_MAX_TOKENS;

  let messages: Anthropic.MessageParam[] = [...config.messages];
  const toolCalls: ToolCallRecord[] = [];

  for (let iteration = 0; iteration < maxIterations; iteration++) {
    onEvent?.({ type: 'iteration', iteration });

    // Stream the turn so text deltas reach the caller in real time. Tool-use
    // turns emit no text; only the final end_turn turn produces text_delta.
    const stream = client.messages.stream({
      model,
      max_tokens: maxTokens,
      system,
      messages,
      ...(tools.length > 0 ? { tools } : {}),
      ...(thinking ? { thinking } : {}),
    });

    for await (const chunk of stream) {
      if (chunk.type === 'content_block_delta' && chunk.delta.type === 'text_delta') {
        onEvent?.({ type: 'text_delta', text: chunk.delta.text });
      }
    }

    const response = await stream.finalMessage();
    // Echo the full assistant turn back (thinking blocks included) as the API
    // requires the prior assistant content to be present on the next request.
    messages = [...messages, { role: 'assistant', content: response.content }];

    if (response.stop_reason === 'end_turn') {
      return {
        status: 'completed',
        text: extractText(response.content),
        iterations: iteration + 1,
        toolCalls,
      };
    }

    if (response.stop_reason === 'tool_use') {
      const toolUseBlocks = response.content.filter(
        (b): b is Anthropic.ToolUseBlock => b.type === 'tool_use'
      );

      for (const block of toolUseBlocks) {
        onEvent?.({
          type: 'tool_call',
          id: block.id,
          name: block.name,
          input: block.input as Record<string, unknown>,
        });
      }

      // Execute every requested tool in parallel. A thrown executor is caught
      // and folded into the same failure path so one bad tool cannot crash the
      // loop; the model sees the error and can retry.
      const results = await Promise.all(
        toolUseBlocks.map(async (block) => {
          const rawInput = block.input as Record<string, unknown>;
          const input = transformToolInput ? transformToolInput(block.name, rawInput) : rawInput;

          let outcome: ToolOutcome;
          try {
            outcome = await executeTool(block.name, input);
          } catch (err) {
            outcome = { ok: false, error: err instanceof Error ? err.message : String(err) };
          }

          toolCalls.push({ id: block.id, name: block.name, input, ok: outcome.ok });
          onEvent?.({ type: 'tool_result', id: block.id, name: block.name, ok: outcome.ok });
          return { id: block.id, outcome };
        })
      );

      // Every tool_use id MUST get a matching tool_result or the API rejects the
      // next request. Mapping over the blocks guarantees a 1:1 correspondence.
      const toolResults = results.map((r) => toToolResultBlock(r.id, r.outcome));
      messages = [...messages, { role: 'user', content: toolResults }];
      continue;
    }

    if (response.stop_reason === 'refusal') {
      return { status: 'refused', iterations: iteration + 1 };
    }

    // Unexpected terminal reason (max_tokens, pause_turn, or null).
    return {
      status: 'incomplete',
      reason: response.stop_reason ?? 'unknown',
      iterations: iteration + 1,
    };
  }

  return { status: 'max_iterations', iterations: maxIterations };
}
