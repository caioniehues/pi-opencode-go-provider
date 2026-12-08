import {
  clampThinkingLevel,
  getSupportedThinkingLevels,
  normalizeContext,
  openAICompletionsApi,
  openAIResponsesApi,
} from "@earendil-works/pi-ai/compat";

import opencodeGoExtension from "../index.ts";
import { isResponsesWireModel } from "../opencode-free/models.ts";

const levels = ["off", "minimal", "low", "medium", "high", "xhigh", "max"];
const providers = new Map();
const handlers = new Map();
const pi = new Proxy({}, {
  get(_target, property) {
    if (property === "registerProvider") return (id, config) => providers.set(id, config);
    if (property === "on") return (name, fn) => {
      const list = handlers.get(name) ?? [];
      list.push(fn);
      handlers.set(name, list);
      return () => {};
    };
    if (property === "registerCommand") return () => {};
    return undefined;
  },
});

opencodeGoExtension(pi);
for (const handler of handlers.get("session_shutdown") ?? []) {
  await handler({ type: "session_shutdown" }, undefined);
}

const context = normalizeContext({
  systemPrompt: "free payload check",
  messages: [{ role: "user", content: "hi", timestamp: 0 }],
});
const completions = openAICompletionsApi();
const responses = openAIResponsesApi();
const problems = [];
let checked = 0;

for (const [providerId, config] of providers) {
  for (const base of config.models ?? []) {
    if (!("reasoning" in base)) continue;
    if (base.cost?.input !== 0 || base.cost?.output !== 0) continue;

    const model = { ...base, provider: providerId, baseUrl: base.baseUrl ?? config.baseUrl };
    const wire = providerId === "opencode-free"
      ? (isResponsesWireModel(model.id) ? "responses" : "completions")
      : (model.api === "openai-responses" ? "responses" : "completions");
    const api = wire === "responses" ? responses : completions;
    const streamFn = providerId === "opencode-free" ? config.streamSimple : api.streamSimple;

    for (const level of model.reasoning ? levels : ["off"]) {
      const clamped = clampThinkingLevel(model, level);
      const supported = getSupportedThinkingLevels(model).includes(level);
      const mappedOff = model.thinkingLevelMap?.off;
      const expected = clamped === "off"
        ? (typeof mappedOff === "string" ? mappedOff : undefined)
        : (model.thinkingLevelMap?.[clamped] ?? clamped);

      let payload;
      const fetcher = async (input, init) => {
        payload = await new Request(input, init).json();
        return new Response(JSON.stringify({ error: { message: "mock" } }), {
          status: 400,
          headers: { "content-type": "application/json" },
        });
      };

      try {
        await streamFn(model, context, {
          apiKey: providerId === "opencode-free" ? "public" : "test",
          maxRetries: 0,
          reasoning: level,
          fetch: fetcher,
        }).result();
      } catch (error) {
        problems.push(`${providerId}/${model.id}:${level} threw ${String(error)}`);
        continue;
      }

      const actual = wire === "responses" ? payload?.reasoning?.effort : payload?.reasoning_effort;
      checked += 1;

      if (!payload) {
        problems.push(`${providerId}/${model.id}:${level} no payload`);
      } else if (actual !== expected) {
        problems.push(
          `${providerId}/${model.id}:${level} wire=${wire} supported=${supported} ` +
          `clamped=${clamped} expected=${String(expected)} actual=${String(actual)}`,
        );
      }
    }
  }
}

console.log(`free payload check: ${checked} checks, ${problems.length} problems`);
for (const problem of problems) console.log(`  ${problem}`);

if (problems.length > 0) process.exitCode = 1;
