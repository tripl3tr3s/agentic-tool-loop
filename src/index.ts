import type Anthropic from '@anthropic-ai/sdk';

import type { AgentEvent } from './events.js';

export type { AgentEvent } from './events.js';
export { runAgentLoop } from './loop.js';

/**
 * The subset of the Anthropic SDK this loop depends on. A real
 * `new Anthropic()` instance satisfies it structurally, and tests can supply a
 * tiny scripted mock - so the loop is fully exercisable with no API key.
 */
export interface MessageStreamLike extends AsyncIterable<Anthropic.MessageStreamEvent> {
  finalMessage(): Promise<Anthropic.Message>;
}

export interface AnthropicClientLike {
  messages: {
    stream(body: Anthropic.MessageStreamParams): MessageStreamLike;
  };
}

/**
 * The result of executing one tool. Returned by the caller-supplied
 * `executeTool`; the loop translates it into a `tool_result` block.
 */
export interface ToolOutcome {
  /** `true` -> `result` is fed back as JSON. `false` -> `error` is fed back with `is_error: true`. */
  ok: boolean;
  /** Serialized to JSON and returned to the model on success. */
  result?: unknown;
  /** Human-readable failure reason returned to the model so it can self-correct. */
  error?: string;
}

/** A record of one tool the model invoked during the loop. */
export interface ToolCallRecord {
  id: string;
  name: string;
  input: Record<string, unknown>;
  ok: boolean;
}

export interface AgentLoopConfig {
  /** Anthropic client (or a structural mock). */
  client: AnthropicClientLike;
  /** Model id, e.g. `claude-sonnet-4-6`. */
  model: string;
  /** System prompt: a string or cacheable text blocks. */
  system: string | Anthropic.TextBlockParam[];
  /** Conversation so far. The loop appends to a copy; your array is not mutated. */
  messages: Anthropic.MessageParam[];
  /** Tools the model may call. Pass an empty array for a tool-free single turn. */
  tools: Anthropic.Tool[];
  /** Hard cap on model turns before resolving `max_iterations`. Default: 6. */
  maxIterations?: number;
  /** `max_tokens` per turn. Default: 8192 (headroom for thinking). */
  maxTokens?: number;
  /** Optional adaptive-thinking passthrough. */
  thinking?: Anthropic.ThinkingConfigParam;
  /**
   * The one required seam: run a tool the model requested and report the
   * outcome. Keep your domain logic (auth, persistence, external calls) here;
   * the loop stays generic.
   */
  executeTool: (name: string, input: Record<string, unknown>) => Promise<ToolOutcome>;
  /**
   * Optional: rewrite a tool's input before execution - e.g. stamp a trusted
   * tenant id from the session so it can never be set from model output.
   */
  transformToolInput?: (name: string, input: Record<string, unknown>) => Record<string, unknown>;
  /** Optional streaming callback for text deltas, tool calls, and iteration boundaries. */
  onEvent?: (event: AgentEvent) => void;
}

export type AgentResult =
  /** The model reached `end_turn`. */
  | { status: 'completed'; text: string; iterations: number; toolCalls: ToolCallRecord[] }
  /** The model declined for policy reasons (`stop_reason === 'refusal'`). */
  | { status: 'refused'; iterations: number }
  /** The loop hit `maxIterations` without the model finishing. */
  | { status: 'max_iterations'; iterations: number }
  /** An unexpected terminal `stop_reason` (e.g. `max_tokens`). */
  | { status: 'incomplete'; reason: string; iterations: number };
