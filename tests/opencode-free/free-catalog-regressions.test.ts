import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";

import type { Model } from "@earendil-works/pi-ai";
import embeddedModels from "../../models.json" with { type: "json" };
import { keyFingerprint, syncMetaPath } from "../../sync-policy";
import { configsFromStoredModels, initialFreeModels } from "../../opencode-free/models";

const HOUR = 60 * 60 * 1000;
const KEY = "sk-free-catalog-test";

let home: string | undefined;

afterEach(() => {
  vi.unstubAllEnvs();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
  vi.resetModules();
  if (home) fs.rmSync(home, { recursive: true, force: true });
  home = undefined;
});

function setupHome(): string {
  home = fs.mkdtempSync(path.join(os.tmpdir(), "pi-free-catalog-"));
  vi.stubEnv("PI_CODING_AGENT_DIR", home);
  vi.stubEnv("PI_PROVIDER_SYNC_TTL_MS", "");
  return home;
}

function writeStaleGoCache(): void {
  if (!home) throw new Error("home is not set");
  const cachePath = path.join(home, "cache", "opencode-go-models.json");
  fs.mkdirSync(path.dirname(cachePath), { recursive: true });
  fs.writeFileSync(cachePath, JSON.stringify(embeddedModels));
  const stale = new Date(Date.now() - 2 * HOUR);
  fs.utimesSync(cachePath, stale, stale);
  fs.writeFileSync(
    syncMetaPath(cachePath),
    JSON.stringify({ version: 1, keyFingerprint: keyFingerprint(KEY) }),
  );
}

async function registerProviders() {
  vi.resetModules();
  const mod = await import("../../index");
  const registrations: Array<{ provider: string; models: Array<{ id: string; cost?: { input: number; output: number } }> }> = [];
  const handlers = new Map<string, Array<(...args: unknown[]) => unknown>>();

  mod.default({
    on: (event: string, handler: (...args: unknown[]) => unknown) => {
      const list = handlers.get(event) ?? [];
      list.push(handler);
      handlers.set(event, list);
    },
    registerProvider: (provider: string, config: { models: Array<{ id: string; cost?: { input: number; output: number } }> }) => {
      registrations.push({ provider, models: config.models });
    },
    registerCommand: () => {},
  } as never);

  const startSession = async () => {
    const getApiKeyForProvider = vi.fn(async () => KEY);
    for (const handler of handlers.get("session_start") ?? []) {
      await handler({ type: "session_start" }, {
        hasUI: false,
        modelRegistry: { getApiKeyForProvider },
      });
    }
  };

  return { registrations, startSession };
}

const settle = () => new Promise((resolve) => setTimeout(resolve, 60));

describe("free catalog regressions", () => {
  it("keeps only chat models and reads live nested pricing", async () => {
    setupHome();
    writeStaleGoCache();
    vi.stubGlobal("fetch", vi.fn(async () => Response.json({
      object: "list",
      data: [
        {
          id: "live-chat-test",
          type: "chat",
          modalities: { input: ["text"] },
          limit: { context: 1000, output: 100 },
          cost: { text: { input: { price: 0.15 }, output: { price: 0.6 } } },
        },
        {
          id: "live-reasoning-test",
          type: "chat",
          name: "Live Reasoning",
          modalities: { input: ["text"] },
          limit: { context: 1000, output: 100 },
          capabilities: { reasoning: { supported: true } },
          cost: { text: { input: { price: 0 }, output: { price: 0 } } },
        },
        {
          id: "live-flat-cost-test",
          type: "chat",
          modalities: { input: ["text"] },
          limit: { context: 1000, output: 100 },
          cost: { input: 0.07, output: 0.28, cache_read: 0.003, cache_write: 0.001 },
        },
        {
          id: "live-decision-test",
          type: "decision",
          modalities: { input: ["text"] },
          limit: { context: 1000 },
          cost: { text: { input: { price: 0.1 }, output: { price: 0 } } },
        },
        {
          id: "live-embedding-test",
          type: "embedding",
          modalities: { input: ["text"] },
          limit: { context: 1000 },
          cost: { text: { input: { price: 0.02 }, output: { price: 0 } } },
        },
      ],
    })));

    const extension = await registerProviders();
    await extension.startSession();
    await settle();

    const go = extension.registrations
      .filter((entry) => entry.provider === "opencode-go")
      .at(-1);
    const ids = go?.models.map((model) => model.id) ?? [];

    expect(ids).toContain("live-chat-test");
    expect(go?.models.find((model) => model.id === "live-chat-test")).toMatchObject({
      reasoning: false,
    });
    expect(go?.models.find((model) => model.id === "live-reasoning-test")).toMatchObject({
      reasoning: true,
    });
    expect(ids).not.toContain("live-decision-test");
    expect(ids).not.toContain("live-embedding-test");
    expect(go?.models.find((model) => model.id === "live-chat-test")?.cost).toMatchObject({
      input: 0.15,
      output: 0.6,
    });
    expect(go?.models.find((model) => model.id === "live-flat-cost-test")?.cost).toMatchObject({
      input: 0.07,
      output: 0.28,
      cacheRead: 0.003,
      cacheWrite: 0.001,
    });
  });

  it("filters stale Go cache entries that are not chat models", async () => {
    setupHome();
    if (!home) throw new Error("home is not set");
    const cachePath = path.join(home, "cache", "opencode-go-models.json");
    fs.mkdirSync(path.dirname(cachePath), { recursive: true });
    fs.writeFileSync(cachePath, JSON.stringify([
      ...embeddedModels,
      {
        id: "jev-1.14",
        name: "Jev 1.14",
        api: "openai-completions",
        baseUrl: "https://opencode.ai/zen/go/v1",
        reasoning: false,
        input: ["text"],
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
        contextWindow: 64000,
        maxTokens: 0,
      },
      {
        id: "text-embedding-3-small",
        name: "text-embedding-3-small",
        api: "openai-completions",
        baseUrl: "https://opencode.ai/zen/go/v1",
        reasoning: false,
        input: ["text"],
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
        contextWindow: 8192,
        maxTokens: 0,
      },
      {
        id: "new-decision-test",
        type: "decision",
        name: "New Decision",
        api: "openai-completions",
        baseUrl: "https://opencode.ai/zen/go/v1",
        reasoning: false,
        input: ["text"],
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
        contextWindow: 64000,
        maxTokens: 0,
      },
      {
        id: "hy4-flash-free",
        name: "Hy4 flash Free",
        api: "openai-completions",
        baseUrl: "https://opencode.ai/zen/go/v1",
        reasoning: true,
        input: ["text"],
        cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
        contextWindow: 1048576,
        maxTokens: 65536,
      },
    ]));
    const stale = new Date(Date.now() - 2 * HOUR);
    fs.utimesSync(cachePath, stale, stale);
    fs.writeFileSync(
      syncMetaPath(cachePath),
      JSON.stringify({ version: 1, keyFingerprint: keyFingerprint(KEY) }),
    );

    const extension = await registerProviders();
    const go = extension.registrations.find((entry) => entry.provider === "opencode-go");
    const ids = go?.models.map((model) => model.id) ?? [];

    expect(ids).not.toContain("jev-1.14");
    expect(ids).not.toContain("new-decision-test");
    expect(ids).not.toContain("text-embedding-3-small");
    expect(ids).not.toContain("hy4-flash-free");
    expect(ids).toContain("beam-contributor");
  });

  it("drops the Go-delisted hy4-flash-free but keeps working free models", async () => {
    setupHome();
    vi.spyOn(Date, "now").mockReturnValue(Date.parse("2026-12-08T00:00:00Z"));

    const extension = await registerProviders();
    const go = extension.registrations.find((entry) => entry.provider === "opencode-go");
    const ids = go?.models.map((model) => model.id) ?? [];

    expect(ids).not.toContain("hy4-flash-free");
    expect(ids).toContain("hungerg-free");
    expect(ids).toContain("beam-free");
  });

  it("drops the dead glm-5.3-flash-free from seed and stored catalogs", () => {
    expect(initialFreeModels().some((model) => model.id === "glm-5.3-flash-free")).toBe(false);

    const staleModel: Model<"openai-completions"> = {
      id: "glm-5.3-flash-free",
      name: "GLM 5.3 Flash Free",
      provider: "opencode-free",
      api: "openai-completions",
      baseUrl: "https://opencode.ai/inference/openai/v1",
      input: ["text"],
      reasoning: true,
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
      contextWindow: 200_000,
      maxTokens: 32_000,
    };

    expect(configsFromStoredModels([staleModel], "opencode-free")).toEqual([]);
  });

  it("drops stored models that the last live discovery did not report", () => {
    const live: Model<"openai-completions"> = {
      id: "live-stored-test",
      name: "Live Stored",
      provider: "opencode-free",
      api: "openai-completions",
      baseUrl: "https://opencode.ai/inference/openai/v1",
      input: ["text"],
      reasoning: true,
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
      contextWindow: 64_000,
      maxTokens: 8000,
    };
    const dead: Model<"openai-completions"> = { ...live, id: "dead-stored-test" };

    const models = configsFromStoredModels(
      [live, dead],
      "opencode-free",
      ["live-stored-test"],
    );

    expect(models.map((model) => model.id)).toEqual(["live-stored-test"]);
  });
});
