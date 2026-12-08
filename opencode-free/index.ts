import type { RefreshModelsContext } from "@earendil-works/pi-ai";
import type { ExtensionAPI, ProviderConfig } from "@earendil-works/pi-coding-agent";

import { createTransport } from "./transport.ts";
import { registerBranchSummary, registerChunkedCompaction } from "./compaction.ts";
import {
  buildClientHeaders,
  CLIENT_VERSION,
  createCanonicalSessionId,
  createSessionSeed,
  sessionIdAgeMs,
} from "./client-headers.ts";
import {
  DEFAULT_BASE_URL,
  catalogFromStoredEntry,
  configsFromStoredModels,
  discoverFreeModelsWithStatus,
  initialFreeModels,
  storedModelsFromConfigs,
  stripTrailingSlashes,
  type FreeChatModelConfig,
  type FreeModelsStoreEntry,
} from "./models.ts";
import { createFreeStream } from "./stream.ts";
import { createSessionStore, resolveSessionId, type SessionStore } from "./session-store.ts";

/** Provider id used by `/model` and the provider-scoped request adapter. */
export const PROVIDER_ID = "opencode-free";

const DISCOVERY_TIMEOUT_MS = 8000;

const CATALOG_TTL_MS = 4 * 60 * 60 * 1000;

interface CatalogRefreshState {
  cached?: {
    baseUrl: string;
    entry: FreeModelsStoreEntry;
  };
}

/** Injectable runtime dependencies used by tests and the default extension export. */
export interface OpencodeFreeDependencies {
  randomSeed: () => Uint8Array;
  fetcher: typeof fetch;
  /** Identity store; defaults to a JSON file in the Pi agent directory. */
  sessionStore?: SessionStore;
  /** Clock used to date and validate identities; defaults to `Date.now`. */
  now?: () => number;
}

/**
 * Registers the OpenCode free provider, its request adapter, and the segmented
 * compaction handler used by free-tier models.
 *
 * Seeds the catalog from bundled models, keeps one persisted session identity
 * across runs, and normalizes requests for this provider. Discovery runs when Pi
 * invokes the registered model refresh hook. Compaction summarizes long histories
 * in segments with the user's current model when Pi's single request would run out
 * of output room; other providers keep Pi's native compaction.
 *
 * @param pi - Extension API supplied by Pi
 * @param dependencies - Runtime dependencies for discovery and session generation
 * @throws If seed generation fails or returns fewer than twenty bytes; Pi API errors propagate
 */
export function registerOpencodeFree(
  pi: ExtensionAPI,
  dependencies: OpencodeFreeDependencies,
): void {
  const now = dependencies.now ?? Date.now;
  const store = dependencies.sessionStore ?? createSessionStore();

  /** Reuses a persisted identity so each launch does not consume a new free-tier session. */
  const resolveCurrentSessionId = (): string =>
    resolveSessionId({
      now: now(),
      create: (timestamp) => createCanonicalSessionId(dependencies.randomSeed(), timestamp),
      store,
    });

  let sessionId = resolveCurrentSessionId();

  const initialModels = initialFreeModels();
  const refreshState: CatalogRefreshState = {};

  pi.on("session_start", () => {
    sessionId = resolveCurrentSessionId();
  });

  const config: ProviderConfig = {
    name: "OpenCode Free",
    baseUrl: DEFAULT_BASE_URL,
    apiKey: "public",
    api: "openai-completions",
    authHeader: true,
    models: initialModels,
    streamSimple: createFreeStream(dependencies.fetcher, () => ({
      sessionId,
      cliVersion: CLIENT_VERSION,
    })),
    refreshModels: async (context) => refreshModels(context, dependencies, sessionId, refreshState),
  };

  const maxConcurrency = compactionConcurrencyFromEnv();

  pi.registerProvider(PROVIDER_ID, config);
  registerChunkedCompaction(pi, PROVIDER_ID, { maxConcurrency });
  registerBranchSummary(pi, PROVIDER_ID, { maxConcurrency });

  if (typeof pi.registerCommand === "function") {
    pi.registerCommand("opencode-free", {
      description: "Inspect OpenCode Free status or rotate the free-tier session identity",
      handler: async (args, ctx) => {
        const action = args.trim().toLowerCase();

        if (action === "rotate") {
          const ts = now();
          sessionId = createCanonicalSessionId(dependencies.randomSeed(), ts);
          store.save(sessionId, ts);
          ctx.ui.notify(`OpenCode Free: rotated session identity (${sessionId.slice(0, 12)}…).`, "info");

          return;
        }

        const ageMs = sessionIdAgeMs(sessionId, now());
        const ageHours = ageMs === undefined ? "unknown" : `${(ageMs / 3_600_000).toFixed(1)}h`;
        const activeModels = refreshState.cached?.entry.models ?? initialModels;
        const ids = activeModels.map((m) => m.id).join(", ");
        ctx.ui.notify(
          `OpenCode Free: ${activeModels.length} models (${ids}) | session ${sessionId.slice(0, 12)}… (age ${ageHours}). Use "/opencode-free rotate" to renew session.`,
          "info",
        );
      },
    });
  }
}

/**
 * Refreshes the catalog, falling back to stored models or bundled models when
 * offline, canceled, or discovery returns no usable models. Discovery has an
 * eight-second abort deadline. Like native Pi, catalogs with lastModified
 * (including zero) and a valid checkedAt stay fresh for four hours after
 * checkedAt. Force skips freshness checks, never offline mode or cancellation.
 * HTTP failures retain the body and validators while advancing checkedAt; first
 * failures without Last-Modified remain immediately retryable. Transport,
 * parsing, and cancellation failures do not advance freshness. Snapshots are
 * endpoint-scoped. Publication errors are ignored and the snapshot is retained
 * in memory unless the caller canceled; a refused publication does not update
 * the in-memory cache.
 *
 * @throws {Error} If discovery reports an HTTP failure, after attempting to publish the
 *   updated checkedAt with any existing body and validators
 */
async function refreshModels(
  context: RefreshModelsContext,
  dependencies: OpencodeFreeDependencies,
  sessionId: string,
  state: CatalogRefreshState,
): Promise<FreeChatModelConfig[]> {
  const baseUrl = stripTrailingSlashes(context.baseUrl ?? DEFAULT_BASE_URL);
  const memory = state.cached?.baseUrl === baseUrl ? state.cached : undefined;
  const storedLiveIds =
    memory?.entry.liveIds ?? (context.stored as FreeModelsStoreEntry | undefined)?.liveIds;

  const storedModels = configsFromStoredModels(
    (context.stored?.models ?? []).filter(
      (model) => stripTrailingSlashes(model.baseUrl) === baseUrl,
    ),
    PROVIDER_ID,
    storedLiveIds,
  );

  const stored = memory?.entry ?? (storedModels.length > 0 ? context.stored : undefined);

  const cachedModels = memory
    ? configsFromStoredModels(memory.entry.models, PROVIDER_ID, memory.entry.liveIds)
    : storedModels;

  const fallbackModels = cachedModels.length > 0 ? cachedModels : initialFreeModels();

  if (!context.allowNetwork || context.signal.aborted) return fallbackModels;

  const now = Date.now();

  if (
    !context.force &&
    stored?.lastModified !== undefined &&
    isRecent(stored.checkedAt, now, CATALOG_TTL_MS)
  ) {
    return fallbackModels;
  }

  /** Publishes a snapshot and caches it unless refused or canceled; publication errors are ignored. */
  const publish = async (entry: FreeModelsStoreEntry): Promise<void> => {
    let accepted = true;

    try {
      accepted = await context.publish({ persist: entry });
    } catch {
      // Keep a valid in-memory catalog even when persistent storage is unavailable.
    }

    if (accepted && !context.signal.aborted) state.cached = { baseUrl, entry };
  };

  const signal = AbortSignal.any([context.signal, AbortSignal.timeout(DISCOVERY_TIMEOUT_MS)]);

  const outcome = await discoverFreeModelsWithStatus({
    baseUrl,
    headers: buildClientHeaders(sessionId, CLIENT_VERSION),
    signal,
    fetcher: dependencies.fetcher,
    allowNetwork: context.allowNetwork,
    catalog: catalogFromStoredEntry(stored),
  });

  if (signal.aborted) return fallbackModels;

  if (outcome.httpStatus !== undefined) {
    await publish({ ...(stored ?? { models: [] }), checkedAt: Date.now() });
    throw new Error(
      `OpenCode Free model discovery failed (${outcome.status}): HTTP ${outcome.httpStatus}`,
    );
  }

  if (!outcome.models || !outcome.catalog) return fallbackModels;

  await publish({
    models: storedModelsFromConfigs(outcome.models, PROVIDER_ID, baseUrl),
    catalog: outcome.catalog.models,
    liveIds: outcome.models.map((model) => model.id),
    checkedAt: Date.now(),
    lastModified: outcome.catalog.lastModified,
    etag: outcome.catalog.etag,
  });

  return outcome.models;
}

/**
 * Accepts nonnegative epoch-millisecond timestamps no later than now and less
 * than ttl milliseconds old; missing, nonfinite, and future timestamps fail.
 */
function isRecent(timestamp: number | undefined, now: number, ttl: number): boolean {
  return (
    timestamp !== undefined &&
    Number.isFinite(timestamp) &&
    timestamp >= 0 &&
    timestamp <= now &&
    now - timestamp < ttl
  );
}

/**
 * Reads PI_OPENCODE_FREE_COMPACTION_CONCURRENCY when it is an integer from 1 to 8.
 * An invalid or absent value returns undefined so the handler keeps its default.
 */
function compactionConcurrencyFromEnv(): number | undefined {
  const value = Number(process.env.PI_OPENCODE_FREE_COMPACTION_CONCURRENCY);

  return Number.isInteger(value) && value >= 1 && value <= 8 ? value : undefined;
}

/**
 * Pi extension entry point. Registers the `opencode-free` provider.
 *
 * @param pi - Extension API supplied by Pi
 */
export default function piOpencodeFree(pi: ExtensionAPI): void {
  const transport = createTransport();

  pi.on("session_shutdown", () => transport.dispose());
  registerOpencodeFree(pi, { randomSeed: createSessionSeed, fetcher: transport });
}
