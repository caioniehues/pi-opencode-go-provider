import {
  normalizeContext,
  type SimpleStreamOptions,
} from "@earendil-works/pi-ai/compat";
import { describe, expect, it, vi } from "vitest";

import { DEFAULT_BASE_URL, initialFreeModels } from "../../opencode-free/models.ts";
import { createFreeStream } from "../../opencode-free/stream.ts";

const model = initialFreeModels().find((entry) => entry.id === "tinsel-alpha-free");

if (!model) throw new Error("tinsel-alpha-free is missing from the free catalog");

describe("tinsel-alpha-free reasoning effort", () => {
  it("sends max through the Responses wire when Pi asks for max thinking", async () => {
    let url: URL | undefined;
    let body: Record<string, unknown> | undefined;
    const fetcher = vi.fn(async (input: string | URL | Request, init?: RequestInit) => {
      const request = new Request(input, init);
      url = new URL(request.url);
      body = (await request.json()) as Record<string, unknown>;

      return new Response(
        JSON.stringify({ error: { message: "mock provider failure" } }),
        { status: 400, headers: { "content-type": "application/json" } },
      );
    });

    const context = normalizeContext({
      systemPrompt: "test",
      messages: [{ role: "user", content: "hi", timestamp: 0 }],
    });
    const options: SimpleStreamOptions = { apiKey: "public", maxRetries: 0, reasoning: "max" };

    await createFreeStream(fetcher, () => ({
      sessionId: "ses_ffffffffeffe0123456789ABCD",
      cliVersion: "2.1.4",
    }))(
      {
        ...model,
        provider: "opencode-free",
        api: "openai-completions",
        baseUrl: DEFAULT_BASE_URL,
      },
      context,
      options,
    ).result();

    expect(url?.pathname).toBe("/inference/openai/v1/responses");
    expect(body).toMatchObject({ reasoning: { effort: "max" } });
    expect(body).not.toHaveProperty("reasoning_effort");
    expect(body?.tools).toMatchObject([
      { type: "function", name: "read", parameters: { type: "object", properties: {} } },
    ]);
  });
});
