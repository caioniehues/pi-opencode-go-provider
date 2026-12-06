import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import opencodeGoExtension from "../../index";
import { initialFreeModels } from "../../opencode-free/models";
import type { ExtensionAPI, ProviderConfig, ProviderModelConfig } from "@earendil-works/pi-coding-agent";

type ProviderChatModelConfig = Extract<ProviderModelConfig, { reasoning: boolean }>;

interface FakePiState {
  providers: Map<string, ProviderConfig>;
  handlers: Map<string, FakeHandler[]>;
}

type FakeHandler = (event: unknown, ctx: unknown) => void | Promise<void>;

function createFakePi(): { pi: ExtensionAPI; state: FakePiState } {
  const state: FakePiState = { providers: new Map(), handlers: new Map() };

  const proxy = new Proxy(
    {},
    {
      get(_target, property) {
        if (property === "registerProvider") {
          return (name: string, config: ProviderConfig): void => {
            state.providers.set(name, config);
          };
        }

        if (property === "on") {
          return (event: string, handler: FakeHandler): (() => void) => {
            const list = state.handlers.get(event) ?? [];
            list.push(handler);
            state.handlers.set(event, list);

            return () => {
              state.handlers.delete(event);
            };
          };
        }

        if (property === "registerCommand") {
          return (): void => {};
        }

        return undefined;
      },
    },
  );

  return { pi: proxy as ExtensionAPI, state };
}

let home: string;

beforeEach(() => {
  home = mkdtempSync(join(tmpdir(), "pi-dual-provider-"));
  vi.stubEnv("PI_CODING_AGENT_DIR", home);
});

afterEach(() => {
  vi.unstubAllEnvs();
  if (home) rmSync(home, { recursive: true, force: true });
});

describe("dual provider registration", () => {
  it("registers both opencode-go and opencode-free from the single extension entry", () => {
    const { pi, state } = createFakePi();

    opencodeGoExtension(pi);

    expect(state.providers.has("opencode-go")).toBe(true);
    expect(state.providers.has("opencode-free")).toBe(true);

    // Dispose the transports the extension opened, like a real session shutdown.
    const shutdown = state.handlers.get("session_shutdown") ?? [];

    for (const handler of shutdown) void handler({ type: "session_shutdown" }, undefined);
  });

  it("keeps the patch.json tuning on the opencode-go catalog", () => {
    const { pi, state } = createFakePi();

    opencodeGoExtension(pi);

    const go = state.providers.get("opencode-go");

    if (!go || !Array.isArray(go.models)) throw new Error("opencode-go provider missing models");

    const isChat = (model: ProviderModelConfig): model is ProviderChatModelConfig =>
      "reasoning" in model;
    const beam = go.models.filter(isChat).find((model) => model.id === "beam-contributor");
    const subq = go.models.filter(isChat).find((model) => model.id === "subq-savant-1.4-free");

    expect(beam?.compat).toMatchObject({
      supportsStore: false,
      supportsDeveloperRole: false,
      maxTokensField: "max_tokens",
    });
    expect(subq?.api).toBe("openai-responses");
    expect(subq?.compat).toMatchObject({ sessionAffinityFormat: "openai-nosession" });
  });

  it("leaves opencode-free request headers untouched", () => {
    const { pi, state } = createFakePi();

    opencodeGoExtension(pi);

    const handlers = state.handlers.get("before_provider_headers") ?? [];

    expect(handlers.length).toBeGreaterThan(0);

    const headers: Record<string, string> = {};
    const ctx = { model: { provider: "opencode-free" } };

    for (const handler of handlers) void handler({ headers }, ctx);

    expect(headers).toEqual({});
  });

  it("applies the latency overlay to bundled free models", () => {
    const deepseek = initialFreeModels().find((model) => model.id === "deepseek-v4.1-flash-free");

    expect(deepseek?.compat).toMatchObject({
      thinkingFormat: "deepseek",
      requiresReasoningContentOnAssistantMessages: true,
    });
  });
});
