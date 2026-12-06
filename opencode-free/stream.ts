import {
  createAssistantMessageEventStream,
  openAICompletionsApi,
  openAIResponsesApi,
  type Model,
} from "@earendil-works/pi-ai/compat";
import type { ProviderConfig } from "@earendil-works/pi-coding-agent";
import { applyClientHeaders, buildClientHeaders } from "./client-headers.ts";
import { isFreeUsageLimitMessage, usageLimitMessage } from "./quota.ts";
import {
  isProviderRequestPayload,
  isResponsesRequestPayload,
  normalizeFreeRequestPayload,
  normalizeFreeResponsesPayload,
} from "./request.ts";

/**
 * Free models routed natively through OpenAI Responses API inside `createFreeStream`.
 * Keeping their registered `api` as `openai-completions` ensures Pi always dispatches
 * them through our custom `streamSimple` (headers, TLS ciphers, quota handling, payload
 * normalization), which then delegates to `openAIResponsesApi()`.
 */
const RESPONSES_MODEL_IDS = new Set<string>(["subq-savant-1.4-free"]);

/** Marks a free model id for native Responses API dispatch inside `createFreeStream`. */
export function registerResponsesModelId(id: string): void {
  RESPONSES_MODEL_IDS.add(id);
}

/** Returns whether a free model id is routed via the OpenAI Responses API. */
export function isResponsesModelId(id: string): boolean {
  return RESPONSES_MODEL_IDS.has(id);
}

/**
 * Delegates protocol handling and retries to Pi while normalizing every provider call.
 * Resolves the client identity for each call and normalizes recognized payloads after
 * the caller's payload hook. Caller fetch overrides and instrumentation are preserved.
 * Confirmed free-usage 429 errors receive a notice using the response's Retry-After.
 *
 * @param fetcher - Transport used when the caller supplies none
 * @param identity - Resolves the session identity and client version per call
 * @returns A streaming callback that forwards native events and converts setup,
 *   identity resolution, or forwarding failures into error events before closing the stream;
 *   an aborted caller signal marks those failures as aborted
 */
export function createFreeStream(
  fetcher: typeof fetch,
  identity: (
    signal?: AbortSignal,
  ) =>
    | { sessionId: string; cliVersion: string }
    | Promise<{ sessionId: string; cliVersion: string }>,
): NonNullable<ProviderConfig["streamSimple"]> {
  const nativeCompletions = openAICompletionsApi();
  const nativeResponses = openAIResponsesApi();

  return (model, context, options) => {
    const stream = createAssistantMessageEventStream();

    const run = async () => {
      try {
        options?.signal?.throwIfAborted();
        const { sessionId, cliVersion } = await identity(options?.signal);
        options?.signal?.throwIfAborted();
        const headers = { ...options?.headers, ...buildClientHeaders(sessionId, cliVersion) };
        applyClientHeaders(headers, sessionId, cliVersion);
        let quotaMessage: string | undefined;
        let syntheticTool = false;

        const isResponses = model.api === "openai-responses" || isResponsesModelId(model.id);
        const fetchWithQuota: typeof fetch = async (input, init) => {
          const response = await (options?.fetch ?? fetcher)(input, init);
          quotaMessage =
            response.status === 429 ? usageLimitMessage(response.headers, Date.now()) : undefined;

          return response;
        };

        const inner = isResponses
          ? nativeResponses.streamSimple(
              { ...model, api: "openai-responses" } as Model<"openai-responses">,
              context,
              {
                ...options,
                headers,
                onPayload: async (payload, requestModel) => {
                  const replacement = await options?.onPayload?.(payload, requestModel);
                  const request = replacement === undefined ? payload : replacement;

                  if (!isResponsesRequestPayload(request)) return request;
                  syntheticTool = !request.tools?.length;

                  return normalizeFreeResponsesPayload(request);
                },
                fetch: fetchWithQuota,
              },
            )
          : nativeCompletions.streamSimple(model as Model<"openai-completions">, context, {
              ...options,
              headers,
              onPayload: async (payload, requestModel) => {
                const replacement = await options?.onPayload?.(payload, requestModel);
                const request = replacement === undefined ? payload : replacement;

                if (!isProviderRequestPayload(request)) return request;
                syntheticTool = !request.tools?.length;

                return normalizeFreeRequestPayload(request);
              },
              fetch: fetchWithQuota,
            });

        for await (const event of inner) {
          if (syntheticTool && event.type.startsWith("toolcall_")) continue;

          if (syntheticTool && event.type === "done" && event.reason === "toolUse") {
            stream.push({
              type: "error",
              reason: "error",
              error: {
                ...event.message,
                stopReason: "error",
                errorMessage:
                  "OpenCode Free requested a compatibility-only tool; no tool was executed.",
              },
            });
            continue;
          }

          if (
            event.type === "error" &&
            event.reason !== "aborted" &&
            quotaMessage &&
            isFreeUsageLimitMessage(event.error.errorMessage)
          ) {
            event.error.errorMessage = quotaMessage;
          }

          stream.push(event);
        }
      } catch (error) {
        stream.push({
          type: "error",
          reason: options?.signal?.aborted ? "aborted" : "error",
          error: {
            role: "assistant",
            api: model.api,
            provider: model.provider,
            model: model.id,
            content: [],
            timestamp: Date.now(),
            stopReason: options?.signal?.aborted ? "aborted" : "error",
            errorMessage: error instanceof Error ? error.message : String(error),
            usage: {
              input: 0,
              output: 0,
              cacheRead: 0,
              cacheWrite: 0,
              totalTokens: 0,
              cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
            },
          },
        });
      } finally {
        stream.end();
      }
    };

    void run();

    return stream;
  };
}
