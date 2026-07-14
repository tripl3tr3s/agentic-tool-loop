/**
 * Streaming events emitted by {@link runAgentLoop} through the optional
 * `onEvent` callback. They let a caller render the agent's progress in
 * real time (token streaming, tool calls, per-iteration boundaries) without
 * coupling the loop to any particular UI or transport.
 */
export type AgentEvent =
  | { type: 'iteration'; iteration: number }
  | { type: 'text_delta'; text: string }
  | { type: 'tool_call'; id: string; name: string; input: Record<string, unknown> }
  | { type: 'tool_result'; id: string; name: string; ok: boolean };
