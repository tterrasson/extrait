import type { DecisionRequest, DecisionResult } from "./decision";
import type { StructuredDebugOptions, StructuredTimeoutOptions } from "./structured";

export type HTTPHeaders = Record<string, string>;

export interface MCPToolSchema {
  type?: string;
  properties?: Record<string, unknown>;
  required?: string[];
  [key: string]: unknown;
}

export interface MCPToolDescriptor {
  name: string;
  description?: string;
  inputSchema?: MCPToolSchema;
}

export interface MCPListToolsResult {
  tools: MCPToolDescriptor[];
  nextCursor?: string;
}

export interface MCPCallToolParams {
  name: string;
  arguments?: Record<string, unknown>;
  _meta?: Record<string, unknown>;
}

export interface MCPCallToolOptions {
  /** The request's signal: aborted when the caller cancels or the request times out. */
  signal?: AbortSignal;
}

export interface MCPToolClient {
  id: string;
  listTools(params?: { cursor?: string }): Promise<MCPListToolsResult>;
  callTool(params: MCPCallToolParams, options?: MCPCallToolOptions): Promise<unknown>;
  close?(): Promise<void>;
}

export interface LLMTextContent {
  type: "text";
  text: string;
}

export interface LLMImageContent {
  type: "image_url";
  image_url: { url: string };
}

export type LLMMessageContent = string | (LLMTextContent | LLMImageContent)[];

export interface LLMToolCallRef {
  id: string;
  type: "function";
  function: { name: string; arguments: string };
}

export interface ReasoningBlock {
  turnIndex: number;
  text: string;
}

export interface StreamTurnTransition {
  turnIndex: number;
  kind: "reasoningComplete" | "toolCallsEmit" | "toolResultsReceived" | "streamEnd";
  reasoningText?: string;
  toolCalls?: LLMToolCall[];
}

export interface LLMMessage {
  role: "system" | "user" | "assistant" | "tool";
  content: LLMMessageContent;
  [key: string]: unknown;
}

/**
 * Provider-independent reasoning effort, ordered from least to most. Each
 * adapter maps this onto its own vendor scale (see `providers/reasoning-effort`):
 * OpenAI has no `max` and receives `xhigh` for it; Anthropic has neither `none`
 * nor `minimal` and receives disabled thinking and `low` respectively.
 */
export type LLMReasoningEffort = "none" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max";

export interface LLMRequest {
  prompt?: string;
  systemPrompt?: string;
  messages?: LLMMessage[];
  temperature?: number;
  reasoningEffort?: LLMReasoningEffort;
  maxTokens?: number;
  /** Number of most likely tokens to return with each generated token (0-20). */
  topLogprobs?: number;
  /**
   * Sent as `prompt_cache_key` by both OpenAI adapters. On OpenAI models
   * before GPT-5.6, a stable key can improve cache routing for shared prefixes.
   * On GPT-5.6 and later, routing is automatic and the key can separate cache
   * accounting by group. The Anthropic adapter ignores this option.
   */
  promptCacheKey?: string;
  mcpClients?: MCPToolClient[];
  toolChoice?: LLMToolChoice;
  parallelToolCalls?: boolean;
  maxToolRounds?: number;
  onToolExecution?: (execution: LLMToolExecution) => void;
  transformToolOutput?: LLMToolOutputTransformer;
  transformToolArguments?: LLMToolArgumentsTransformer;
  transformToolCallParams?: LLMToolCallParamsTransformer;
  unknownToolError?: (toolName: string) => string;
  toolDebug?: boolean | LLMToolDebugOptions;
  onTurnTransition?: (transition: StreamTurnTransition) => void;
  body?: Record<string, unknown>;
  signal?: AbortSignal;
}

export interface LLMUsage {
  /**
   * Prompt tokens billed, summed over every provider call the request made:
   * each tool round re-sends the whole conversation, so this grows far past
   * what any single call actually put in the context window. It answers "what
   * did this cost", not "how full is the window" - see {@link LLMUsage.contextTokens}.
   */
  inputTokens?: number;
  outputTokens?: number;
  totalTokens?: number;
  cost?: number;
  /**
   * The largest prompt any single provider call in this request carried, i.e.
   * the high-water mark of context occupancy. Unlike `inputTokens` it is a
   * maximum rather than a sum, so it stays comparable to the model's context
   * window across tool rounds and retries.
   */
  contextTokens?: number;
}

/** One alternative token considered at a position, with its log probability. */
export interface LLMTopLogprob {
  token: string;
  logprob: number;
  bytes?: number[] | null;
}

/** The chosen token at a position, plus (optionally) the top alternatives. */
export interface LLMTokenLogprob extends LLMTopLogprob {
  top_logprobs?: LLMTopLogprob[];
}

/**
 * Provider-independent token log probabilities. Populated only when requested
 * through `topLogprobs` (or a provider-specific body option).
 */
export interface LLMLogprobs {
  content?: LLMTokenLogprob[] | null;
  refusal?: LLMTokenLogprob[] | null;
}

export interface LLMResponse {
  text: string;
  reasoning?: string;
  reasoningBlocks?: ReasoningBlock[];
  raw?: unknown;
  usage?: LLMUsage;
  finishReason?: string;
  logprobs?: LLMLogprobs;
  toolCalls?: LLMToolCall[];
  toolExecutions?: LLMToolExecution[];
}

export interface LLMStreamChunk {
  textDelta: string;
  reasoningDelta?: string;
  turnIndex?: number;
  toolCalls?: LLMToolCall[];
  raw?: unknown;
  done?: boolean;
  usage?: LLMUsage;
  finishReason?: string;
  logprobs?: LLMLogprobs;
}

export interface LLMStreamCallbacks {
  onStart?: () => void;
  onToken?: (token: string) => void;
  onChunk?: (chunk: LLMStreamChunk) => void;
  onComplete?: (response: LLMResponse) => void;
}

export interface EmbeddingRequest {
  input: string | string[];
  model?: string;
  dimensions?: number;
  body?: Record<string, unknown>;
  signal?: AbortSignal;
}

export interface EmbeddingResult {
  embeddings: number[][];
  model: string;
  usage?: LLMUsage;
  raw?: unknown;
}

export interface LLMAdapter {
  provider?: string;
  model?: string;
  complete(request: LLMRequest): Promise<LLMResponse>;
  stream?(request: LLMRequest, callbacks?: LLMStreamCallbacks): Promise<LLMResponse>;
  embed?(request: EmbeddingRequest): Promise<EmbeddingResult>;
  /** Scores the given options with a decision model (llama.cpp `/v1/systemone`). */
  decide?(request: DecisionRequest): Promise<DecisionResult>;
}

export interface LLMToolCall {
  id: string;
  type: string;
  name?: string;
  arguments?: unknown;
  output?: unknown;
  error?: string;
}

export interface LLMToolExecution {
  callId: string;
  type: string;
  name?: string;
  clientId?: string;
  remoteName?: string;
  arguments?: unknown;
  output?: unknown;
  error?: string;
  round?: number;
  provider?: string;
  model?: string;
  handledLocally: boolean;
  startedAt: string;
  durationMs?: number;
}

export type LLMToolOutputTransformer = (
  output: unknown,
  execution: Omit<LLMToolExecution, "output" | "durationMs">,
) => unknown | Promise<unknown>;

export type LLMToolArgumentsTransformer = (
  args: Record<string, unknown>,
  context: { name: string; remoteName: string; clientId: string },
) => Record<string, unknown> | Promise<Record<string, unknown>>;

export type LLMToolCallParamsTransformer = (
  params: MCPCallToolParams,
  context: { name: string; remoteName: string; clientId: string },
) => MCPCallToolParams | Promise<MCPCallToolParams>;

export interface LLMToolDebugOptions {
  enabled?: boolean;
  logger?: (line: string) => void;
  includeRequest?: boolean;
  includeResult?: boolean;
  includeResultOnError?: boolean;
  pretty?: boolean;
}

export type LLMToolChoice =
  | "none"
  | "auto"
  | "required"
  | {
      type: "function";
      function: {
        name: string;
      };
    }
  | Record<string, unknown>;

export interface GenerateTraceEvent {
  stage: "llm.request" | "llm.response" | "llm.stream.delta" | "llm.stream.data" | "result";
  attempt: number;
  message: string;
  details?: unknown;
}

export interface GenerateStreamDelta {
  text: string;
  reasoning: string;
}

export interface GenerateStreamSnapshot {
  text: string;
  reasoning: string;
  reasoningBlocks?: ReasoningBlock[];
}

export interface GenerateStreamEvent {
  delta: GenerateStreamDelta;
  snapshot: GenerateStreamSnapshot;
  done: boolean;
  /**
   * Present when, for a field, the deltas stopped adding up: text already
   * reported was withdrawn (a late `<think>` tag hid it, or the final response
   * differs from the streamed chunks). That field's delta is then the whole
   * stable value and replaces what the deltas built:
   * `view = event.resync?.text ? event.delta.text : view + event.delta.text`.
   */
  resync?: { text: boolean; reasoning: boolean };
  usage?: LLMUsage;
  finishReason?: string;
  turnIndex?: number;
  toolCalls?: LLMToolCall[];
}

export interface GenerateStreamOptions {
  enabled?: boolean;
  onData?: (event: GenerateStreamEvent) => void;
  onTurnTransition?: (transition: StreamTurnTransition) => void;
  to?: "stdout";
}

export type GenerateStreamInput = boolean | GenerateStreamOptions;

export interface GenerateCallOptions {
  outdent?: boolean;
  stream?: GenerateStreamInput;
  debug?: boolean | StructuredDebugOptions;
  observe?: (event: GenerateTraceEvent) => void;
  systemPrompt?: string;
  request?: Omit<LLMRequest, "prompt" | "systemPrompt" | "messages">;
  timeout?: StructuredTimeoutOptions;
}

export interface GenerateAttempt {
  attempt: number;
  via: "complete" | "stream";
  text: string;
  reasoning: string;
  usage?: LLMUsage;
  finishReason?: string;
  logprobs?: LLMLogprobs;
  reasoningBlocks?: ReasoningBlock[];
}

export interface GenerateResult {
  text: string;
  reasoning: string;
  attempts: GenerateAttempt[];
  usage?: LLMUsage;
  finishReason?: string;
  logprobs?: LLMLogprobs;
  reasoningBlocks?: ReasoningBlock[];
}
