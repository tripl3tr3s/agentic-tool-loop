/**
 * Runnable demo: a two-tool calculator agent.
 *
 * It is driven by a small SCRIPTED, offline client so it runs with
 * `pnpm example` and NO API key. To drive it with the real model instead,
 * replace `scriptedClient` with `new Anthropic()` and delete the script.
 *
 *   The scripted model plan:
 *     turn 1 -> call add(2, 3)
 *     turn 2 -> call multiply(<result>, 4)
 *     turn 3 -> end_turn with the final sentence
 */
import type Anthropic from '@anthropic-ai/sdk';

import { runAgentLoop } from '../src/index.js';
import type { AnthropicClientLike, MessageStreamLike, ToolOutcome } from '../src/index.js';

// --- scripted offline client -------------------------------------------------

function message(
  stopReason: Anthropic.Message['stop_reason'],
  content: unknown[]
): Anthropic.Message {
  return {
    id: 'msg',
    type: 'message',
    role: 'assistant',
    model: 'scripted',
    content,
    stop_reason: stopReason,
    stop_sequence: null,
    usage: { input_tokens: 0, output_tokens: 0 },
  } as unknown as Anthropic.Message;
}

const script: Anthropic.Message[] = [
  message('tool_use', [{ type: 'tool_use', id: 'a', name: 'add', input: { x: 2, y: 3 } }]),
  message('tool_use', [{ type: 'tool_use', id: 'b', name: 'multiply', input: { x: 5, y: 4 } }]),
  message('end_turn', [{ type: 'text', text: '(2 + 3) x 4 = 20', citations: null }]),
];

let turn = 0;
const scriptedClient: AnthropicClientLike = {
  messages: {
    stream: (): MessageStreamLike => {
      const final = script[turn++]!;
      return {
        [Symbol.asyncIterator]: async function* () {
          for (const block of final.content) {
            if (block.type === 'text') {
              yield {
                type: 'content_block_delta',
                index: 0,
                delta: { type: 'text_delta', text: block.text },
              } as unknown as Anthropic.MessageStreamEvent;
            }
          }
        },
        finalMessage: () => Promise.resolve(final),
      };
    },
  },
};

// --- the actual agent --------------------------------------------------------

async function executeTool(name: string, input: Record<string, unknown>): Promise<ToolOutcome> {
  const x = Number(input.x);
  const y = Number(input.y);
  switch (name) {
    case 'add':
      return { ok: true, result: { value: x + y } };
    case 'multiply':
      return { ok: true, result: { value: x * y } };
    default:
      return { ok: false, error: `unknown tool: ${name}` };
  }
}

const tools: Anthropic.Tool[] = [
  { name: 'add', description: 'Add x and y', input_schema: { type: 'object', properties: {} } },
  {
    name: 'multiply',
    description: 'Multiply x and y',
    input_schema: { type: 'object', properties: {} },
  },
];

async function main(): Promise<void> {
  const result = await runAgentLoop({
    client: scriptedClient,
    model: 'claude-sonnet-4-6',
    system: 'You are a calculator agent.',
    messages: [{ role: 'user', content: 'What is (2 + 3) x 4?' }],
    tools,
    executeTool,
    onEvent: (e) => {
      if (e.type === 'tool_call') console.log(`  -> tool_call: ${e.name}(${JSON.stringify(e.input)})`);
      if (e.type === 'tool_result') console.log(`  <- tool_result: ${e.name} ok=${e.ok}`);
    },
  });

  console.log('\nresult:', JSON.stringify(result, null, 2));
}

void main();
