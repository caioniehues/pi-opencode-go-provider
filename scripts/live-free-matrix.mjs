import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

import opencodeGoExtension from "../index.ts";

const repo = fileURLToPath(new URL("..", import.meta.url));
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

function levelFor(model) {
  if (!model.reasoning) return "off";
  const map = model.thinkingLevelMap ?? {};
  if (typeof map.max === "string") return "max";
  if (typeof map.high === "string") return "high";
  return "high";
}

let total = 0;
let failures = 0;

for (const [providerId, config] of providers) {
  for (const model of config.models ?? []) {
    if (!("reasoning" in model)) continue;
    if (model.cost?.input !== 0 || model.cost?.output !== 0) continue;

    const level = levelFor(model);
    const run = spawnSync("pi", [
      "-p",
      "--no-extensions",
      "-e", `${repo}index.ts`,
      "--model", `${providerId}/${model.id}`,
      "--thinking", level,
      "--no-session",
      "--no-tools",
      "--system-prompt", "Reply with the single word OK.",
      "hi",
    ], {
      cwd: repo,
      encoding: "utf8",
      timeout: 60_000,
      maxBuffer: 1024 * 1024,
    });

    const output = `${run.stdout ?? ""}${run.stderr ?? ""}`.trim();
    const failed = /\b(?:400|401|403|429|500|502|503|504)\b|API error|Error:|errorMessage|failed/i.test(output);
    total += 1;
    if (failed) failures += 1;
    console.log(`${failed ? "FAIL" : "PASS"} ${providerId}/${model.id} ${level}`);
  }
}

console.log(`\nlive matrix: ${total} models, ${failures} failures`);
if (failures > 0) process.exitCode = 1;
