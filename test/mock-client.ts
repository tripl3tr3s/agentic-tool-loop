import type Anthropic from '@anthropic-ai/sdk';

import type { AnthropicClientLike, MessageStreamLike } from '../src/index.js';

export interface ScriptedTurn {
  /** Text streamed as `text_delta` chunks before `finalMessage()` resolves. */
  text?: string;
  /** The final message the model "returns" for this turn. */
  message: Anthropic.Message;
}

// Split text into small chunks so streaming (multiple text_delta events) is exercised.
function splitChunks(text: string, size = 4): string[] {
  const chunks: string[] = [];
  for (let i = 0; i < text.length; i += size) chunks.push(text.slice(i, i + size));
  return chunks;
}

/**
 * A scripted, zero-dependency stand-in for the Anthropic SDK. Each call to
 * `messages.stream()` consumes the next scripted turn: it replays the turn's
 * text as `text_delta` events, then `finalMessage()` resolves the turn's
 * message. Every request body is recorded on `calls` for assertions.
 */
export class MockAnthropic implements AnthropicClientLike {
  readonly calls: Anthropic.MessageStreamParams[] = [];
  private readonly turns: ScriptedTurn[];

  constructor(turns: ScriptedTurn[]) {
    this.turns = [...turns];
  }

  messages = {
    stream: (body: Anthropic.MessageStreamParams): MessageStreamLike => {
      this.calls.push(body);
      const turn = this.turns.shift();
      if (!turn) {
        throw new Error('MockAnthropic: no scripted turn left for this call');
      }
      const chunks = turn.text ? splitChunks(turn.text) : [];
      const iterator = async function* (): AsyncGenerator<Anthropic.MessageStreamEvent> {
        for (const text of chunks) {
          yield {
            type: 'content_block_delta',
            index: 0,
            delta: { type: 'text_delta', text },
          } as unknown as Anthropic.MessageStreamEvent;
        }
      };
      return {
        [Symbol.asyncIterator]: iterator,
        finalMessage: () => Promise.resolve(turn.message),
      };
    },
  };
}
