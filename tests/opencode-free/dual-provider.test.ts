import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import opencodeGoExtension from "../../index";
import { initialFreeModels } from "../../opencode-free/models";
import {
  normalizeFreeResponsesPayload,
  normalizeResponsesFunctionOutputs,
} from "../../opencode-free/request";
import type { ExtensionAPI, ProviderConfig, ProviderModelConfig } from "@earendil-works/pi-coding-agent";

type ProviderChatModelConfig = Extract<ProviderModelConfig, { reasoning: boolean }>;

interface FakePiState {
  providers: Map<string, ProviderConfig>;
  handlers: Map<string, FakeHandler[]>;
  commands: Map<string, { handler: (args: string, ctx: unknown) => Promise<void> | void }>;
}

type FakeHandler = (event: unknown, ctx: unknown) => void | Promise<void>;

function createFakePi(): { pi: ExtensionAPI; state: FakePiState } {
  const state: FakePiState = { providers: new Map(), handlers: new Map(), commands: new Map() };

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
          return (name: string, cmd: { handler: (args: string, ctx: unknown) => Promise<void> | void }): void => {
            state.commands.set(name, cmd);
          };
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
    const iceman = go.models.filter(isChat).find((model) => model.id === "iceman-contributor-free");

    expect(beam?.compat).toMatchObject({
      supportsStore: false,
      supportsDeveloperRole: false,
      maxTokensField: "max_tokens",
    });
    expect(subq?.api).toBe("openai-responses");
    expect(subq?.compat).toMatchObject({ sessionAffinityFormat: "openai-nosession" });
    expect(iceman?.compat).toMatchObject({
      supportsStore: false,
      supportsDeveloperRole: false,
      maxTokensField: "max_tokens",
      requiresReasoningContentOnAssistantMessages: true,
    });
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

  it("applies the latency overlay and curated fallbacks to free models", () => {
    const models = initialFreeModels();
    const deepseek = models.find((model) => model.id === "deepseek-v4.1-flash-free");
    const subq = models.find((model) => model.id === "subq-savant-1.4-free");
    const tinsel = models.find((model) => model.id === "tinsel-alpha-free");
    const iceman = models.find((model) => model.id === "iceman-free");

    expect(deepseek?.compat).toMatchObject({
      thinkingFormat: "deepseek",
      requiresReasoningContentOnAssistantMessages: true,
    });
    expect(subq).toMatchObject({
      id: "subq-savant-1.4-free",
      contextWindow: 4_194_304,
      reasoning: true,
      thinkingLevelMap: {
        off: null,
        minimal: "minimal",
        low: "low",
        medium: "medium",
        high: "high",
        xhigh: "xhigh",
        max: "max",
      },
      promptCache: { short: 300 },
      compat: { supportsDeveloperRole: false, sessionAffinityFormat: "openai-nosession" },
    });
    expect(tinsel).toMatchObject({ id: "tinsel-alpha-free", reasoning: true });
    expect(iceman?.compat).toMatchObject({ requiresReasoningContentOnAssistantMessages: true });
  });

  it("normalizes Responses API payloads and flattens array function_call_output to string", () => {
    const normalized = normalizeFreeResponsesPayload({
      model: "subq-savant-1.4-free",
      tool_choice: "none",
      instructions: "<cwd>/tmp/work</cwd>\nFollow rules.",
      input: [
        { role: "user", content: [{ type: "input_text", text: "read a" }] },
        {
          type: "function_call_output",
          call_id: "call_1",
          output: [
            { type: "input_text", text: "line 1" },
            { type: "input_text", text: "line 2" },
          ],
        },
        {
          type: "function_call_output",
          call_id: "call_2",
          output: null,
        },
        {
          type: "function_call_output",
          call_id: "call_3",
          output: [
            { type: "input_text", text: "screenshot:" },
            { type: "input_image", image_url: "data:image/png;base64,AAA" },
          ],
        },
      ],
    });

    expect(normalized.stream).toBe(true);
    expect(normalized.tool_choice).toBeUndefined();
    expect(normalized.tools).toEqual([
      {
        type: "function",
        name: "read",
        parameters: { type: "object", properties: {} },
      },
    ]);
    expect(normalized.instructions).toContain("<env>\n Working directory: /tmp/work\n</env>");
    expect(normalized.input).toEqual([
      { role: "user", content: [{ type: "input_text", text: "read a" }] },
      { type: "function_call_output", call_id: "call_1", output: "line 1\nline 2" },
      { type: "function_call_output", call_id: "call_2", output: "" },
      { type: "function_call_output", call_id: "call_3", output: "screenshot:\n[image]" },
    ]);

    const untouched = normalizeResponsesFunctionOutputs({
      model: "subq-savant-1.4-free",
      input: [{ type: "function_call_output", call_id: "call_1", output: "already string" }],
    });
    expect(untouched.input).toEqual([
      { type: "function_call_output", call_id: "call_1", output: "already string" },
    ]);
  });

  it("registers /opencode-free command for status and session rotation", async () => {
    const { pi, state } = createFakePi();

    opencodeGoExtension(pi);

    const cmd = state.commands.get("opencode-free");
    expect(cmd).toBeDefined();

    const notices: string[] = [];
    const ctx = { ui: { notify: (msg: string) => notices.push(msg) } };

    await cmd!.handler("status", ctx);
    await cmd!.handler("rotate", ctx);

    expect(notices[0]).toContain("OpenCode Free:");
    expect(notices[0]).toContain("subq-savant-1.4-free");
    expect(notices[1]).toContain("rotated session identity");
  });
});
