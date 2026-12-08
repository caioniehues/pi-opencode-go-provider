# Debugging live providers

Use this file when a provider returns an upstream error, or when a live model catalog differs from this repo.

## Isolate one provider

Run the CLI with no other extensions:

```bash
pi -p --no-extensions -e ./index.ts \
  --model opencode-free/tinsel-alpha-free --thinking max \
  --no-session --no-tools --system-prompt 'Say OK.' 'hi'
```

Stop when the command loads only `./index.ts` and prints the exact upstream error.

## Capture the outgoing body

When a 400 names a value you did not expect, log the parsed `init.body` inside the `fetch` wrapper. Change the model map only after the body is known.

Stop when you have the exact JSON sent to the gateway.

## Read the live catalogs

- Go: `https://opencode.ai/zen/go/v1/models`. It needs `OPENCODE_API_KEY` or the key in `auth.json`.
- Free: `https://opencode.ai/inference/openai/v1/models`.
- Overlay: `https://pi.dev/api/models/providers/opencode?types=chat`.

Current Go fields: `type`, `capabilities.reasoning.supported`, `cost.text.input.price`, `cost.text.output.price`, and `api.<name>.base_url`.

Use `tests/opencode-free/free-catalog-regressions.test.ts` as the live-shape fixture. Stop when that fixture matches the live response.

For the current session, read the newest file under `~/.pi/agent/sessions/--home-caio--/`.

## Use the installed Pi runtime

This repo pins pi-ai 1.5.0 for development. Installed Pi 1.8.0 loads from `/home/caio/.pi/agent/install/releases/1.8.0/node_modules`.

For core behavior, run the installed CLI or import that path. Stop when the result comes from the same runtime that showed the bug.

## Inspect minified bundles

Print 300 characters around a match with `node -e`. Whole lines from a minified Pi bundle are too large to read.

Stop when you have the function that builds the field.
