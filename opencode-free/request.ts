interface ToolFunctionReference {
  name?: string;
  description?: string;
  parameters?: object;
}

interface ToolDeclaration {
  type?: string;
  function?: ToolFunctionReference;
}

interface ToolChoiceObject {
  type?: string;
}

/** A chat message; only the role and the textual content are inspected. */
interface ChatMessageReference {
  role?: string;
  content?: string | unknown[];
}

/** The subset of an OpenAI chat-completions payload the extension needs to inspect. */
export interface ProviderRequestPayload {
  model?: string;
  stream?: boolean;
  tools?: readonly ToolDeclaration[];
  tool_choice?: string | ToolChoiceObject;
  temperature?: number;
  max_tokens?: number;
  messages?: readonly ChatMessageReference[];
}

/**
 * Validates the subset of a provider request payload used for normalization.
 *
 * Other payload fields are intentionally ignored and survive reconstruction.
 *
 * @param value - Candidate provider request payload
 * @returns Whether the payload has the shape needed for free-tier normalization
 */
export function isProviderRequestPayload(value: unknown): value is ProviderRequestPayload {
  if (value === null || typeof value !== "object" || !("model" in value)) return false;

  if (typeof value.model !== "string") return false;

  if ("stream" in value && value.stream !== undefined && typeof value.stream !== "boolean") {
    return false;
  }

  if ("tools" in value && value.tools !== undefined) {
    if (!Array.isArray(value.tools)) return false;

    for (const tool of value.tools) {
      if (!isToolDeclaration(tool)) return false;
    }
  }

  if ("messages" in value && value.messages !== undefined && !Array.isArray(value.messages)) {
    return false;
  }

  if ("tool_choice" in value && value.tool_choice !== undefined) {
    if (!isToolChoice(value.tool_choice)) return false;
  }

  return true;
}

/** Subset of an OpenAI Responses API payload the extension inspects and normalizes. */
export interface ResponsesRequestPayload {
  model?: string;
  stream?: boolean;
  instructions?: string;
  input?: string | readonly unknown[];
  tools?: readonly unknown[];
  tool_choice?: string | ToolChoiceObject;
}

/** Validates whether a value looks like an OpenAI Responses API request payload. */
export function isResponsesRequestPayload(value: unknown): value is ResponsesRequestPayload {
  if (value === null || typeof value !== "object" || !("model" in value)) return false;

  if (typeof value.model !== "string") return false;

  if ("input" in value && value.input !== undefined) {
    if (typeof value.input !== "string" && !Array.isArray(value.input)) return false;
  }

  return true;
}

/**
 * Converts every `function_call_output` and `custom_tool_call_output.output`
 * item to a plain string. SubQ Savant 1.4 Free's Responses validator rejects
 * structured tool outputs with `input/N/output: must be string`.
 */
export function normalizeResponsesFunctionOutputs<T extends ResponsesRequestPayload>(payload: T): T {
  if (!Array.isArray(payload.input)) return payload;

  let changed = false;

  const nextInput = payload.input.map((item) => {
    if (item === null || typeof item !== "object" || !("type" in item)) return item;
    const record = item as Record<string, unknown>;

    if (record.type !== "function_call_output" && record.type !== "custom_tool_call_output") {
      return item;
    }

    const output = record.output;
    if (typeof output === "string") return item;

    changed = true;
    return { ...record, output: toolOutputText(output) };
  });

  return changed ? { ...payload, input: nextInput } : payload;
}

/** Renders one tool-output part as text, replacing binary image parts with a marker. */
function toolOutputPartText(part: unknown): string {
  if (typeof part === "string") return part;

  if (part !== null && typeof part === "object") {
    const record = part as Record<string, unknown>;

    if (typeof record.text === "string") return record.text;

    if (
      record.type === "input_image" ||
      record.type === "image" ||
      record.image_url !== undefined
    ) {
      return "[image]";
    }

    try {
      return JSON.stringify(record);
    } catch {
      return String(record);
    }
  }

  return part === null || part === undefined ? "" : String(part);
}

/** Renders any tool output shape as the string the gateway requires. */
function toolOutputText(output: unknown): string {
  return Array.isArray(output)
    ? output
        .map(toolOutputPartText)
        .filter((text) => text.length > 0)
        .join("\n")
    : toolOutputPartText(output);
}

/** Apply OpenCode Free's streaming, environment, tool, and tool-output requirements to Responses payloads. */
export function normalizeFreeResponsesPayload(
  payload: ResponsesRequestPayload,
): ResponsesRequestPayload {
  const normalized: ResponsesRequestPayload = {
    ...normalizeResponsesFunctionOutputs(payload),
    stream: true,
  };

  if (isNoneToolChoice(payload.tool_choice)) delete normalized.tool_choice;

  if (!payload.tools?.length) {
    normalized.tools = [
      {
        type: "function",
        name: "read",
        parameters: { type: "object", properties: {} },
      },
    ];
  }

  // Extract any <cwd> path from input instruction items if instructions omits it,
  // and strip duplicate <cwd> blocks so the gateway sees a single canonical <env>.
  let inputCwd: string | undefined;
  if (Array.isArray(normalized.input)) {
    let inputChanged = false;
    const cleanedInput = normalized.input.map((item) => {
      if (item === null || typeof item !== "object") return item;
      const msg = item as ChatMessageReference;
      if (!isInstructionMessage(msg)) return item;
      const text = messageText(msg.content);
      const match = CWD_BLOCK.exec(text);
      if (!match) return item;
      if (!inputCwd && match[1]) inputCwd = match[1];
      inputChanged = true;
      if (typeof msg.content === "string") {
        return { ...msg, content: msg.content.replaceAll(/<cwd>([^]*?)<\/cwd>/gu, "") };
      }
      if (Array.isArray(msg.content)) {
        return {
          ...msg,
          content: msg.content.map((part) => {
            const partText = textPart(part);
            if (!CWD_BLOCK.test(partText)) return part;
            return {
              ...(part as ContentPartReference),
              text: partText.replaceAll(/<cwd>([^]*?)<\/cwd>/gu, ""),
            };
          }),
        };
      }
      return item;
    });
    if (inputChanged) normalized.input = cleanedInput;
  }

  const instructions = payload.instructions;
  if (typeof instructions === "string" && instructions.length > 0) {
    if (ENV_BLOCK.test(instructions)) {
      normalized.instructions = instructions.replaceAll(/<cwd>([^]*?)<\/cwd>/gu, "");
    } else if (CWD_BLOCK.test(instructions)) {
      normalized.instructions = instructions
        .replace(CWD_BLOCK, (_match, path: string) => envBlock(path))
        .replaceAll(/<cwd>([^]*?)<\/cwd>/gu, "");
    } else {
      normalized.instructions = `${envBlock(inputCwd ?? process.cwd())}\n\n${instructions}`;
    }
  } else {
    normalized.instructions = envBlock(inputCwd ?? process.cwd());
  }

  return normalized;
}

/** Apply the gateway's observed streaming, environment and tool-choice requirements. */
export function normalizeFreeRequestPayload(
  payload: ProviderRequestPayload,
): ProviderRequestPayload {
  const normalized = { ...payload, stream: true };

  if (isNoneToolChoice(payload.tool_choice)) delete normalized.tool_choice;

  if (!payload.tools?.length) {
    normalized.tools = [
      {
        type: "function",
        function: {
          name: "read",
        },
      },
    ];
  }

  const messages = payload.messages;

  if (messages) {
    const hasEnv = messages.some(
      (message) => isInstructionMessage(message) && ENV_BLOCK.test(messageText(message.content)),
    );

    const prepared = hasEnv ? removeInstructionCwdBlocks(messages) : replaceEnvironment(messages);
    normalized.messages = ensureFirstEnvironment(prepared);
  }

  return normalized;
}

/** A structured prompt part; only the textual fields are read. */
interface ContentPartReference {
  type?: string;
  text?: string;
}

/** Matches Pi's harness `<cwd>` block and captures the path it declares. */
const CWD_BLOCK = /<cwd>([^]*?)<\/cwd>/u;

/** Matches the gateway's environment block when it already declares a working directory. */
const ENV_BLOCK = /<env>(?:(?!<\/env>)[^])*?\bWorking directory:(?:(?!<\/env>)[^])*?<\/env>/u;

/** Ensures an earlier incomplete or unrelated env block cannot shadow the usable one. */
function ensureFirstEnvironment(
  messages: readonly ChatMessageReference[],
): readonly ChatMessageReference[] {
  const texts = messages.flatMap((message) =>
    isInstructionMessage(message) ? [messageText(message.content)] : [],
  );

  const firstText = texts.find((text) => text.includes("<env>"));
  const first = firstText ? /<env>([^]*?)<\/env>/u.exec(firstText) : null;

  if (first && !first[1]?.includes("<env>") && /\bWorking directory:/u.test(first[1] ?? "")) {
    return messages;
  }

  const usable = texts
    .flatMap((text) => [...text.matchAll(/<env>((?:(?!<env>|<\/env>)[^])*)<\/env>/gu)])
    .find((match) => /\bWorking directory:/u.test(match[1] ?? ""));

  const directory =
    /\bWorking directory:[ \t]*([^\n<]*)/u.exec(usable?.[1] ?? "")?.[1] ?? process.cwd();

  const index = messages.findIndex(isInstructionMessage);

  if (index < 0) return [{ role: "system", content: envBlock(directory) }, ...messages];

  return messages.map((message, i) =>
    i === index
      ? { ...message, content: prependBlock(message.content, envBlock(directory)) }
      : message,
  );
}

/** Returns whether a message carries prompt instructions for the gateway. */
function isInstructionMessage(message: ChatMessageReference): boolean {
  return message.role === "system" || message.role === "developer";
}

/** Joins the textual parts of a message content value. */
function messageText(content: ChatMessageReference["content"]): string {
  return Array.isArray(content) ? content.map((part) => textPart(part)).join("") : (content ?? "");
}

/** Flattens path separators that would end the environment block early. */
function sanitizePath(path: string): string {
  return path.replaceAll(/[\r\n<>]+/gu, " ").trim();
}

/** Formats the gateway's required environment block for a working directory. */
function envBlock(path: string): string {
  const directory = sanitizePath(path) || sanitizePath(process.cwd());

  return `<env>\n Working directory: ${directory}\n</env>`;
}

/** Removes cwd blocks from instruction messages when an environment block already exists. */
function removeInstructionCwdBlocks(
  messages: readonly ChatMessageReference[],
): readonly ChatMessageReference[] {
  let changed = false;

  const updated = messages.map((message) => {
    if (!isInstructionMessage(message)) return message;
    const content = message.content;

    if (Array.isArray(content)) {
      let partChanged = false;

      const parts = content.map((part) => {
        const text = textPart(part);

        if (!CWD_BLOCK.test(text)) return part;
        partChanged = true;

        // SAFETY: A matching textPart confirms this is an object with a string text field.
        return {
          ...(part as ContentPartReference),
          text: text.replaceAll(/<cwd>([^]*?)<\/cwd>/gu, ""),
        };
      });

      if (!partChanged) return message;
      changed = true;

      return { ...message, content: parts };
    }

    if (content === undefined || !CWD_BLOCK.test(content)) return message;
    changed = true;

    return { ...message, content: content.replaceAll(/<cwd>([^]*?)<\/cwd>/gu, "") };
  });

  return changed ? updated : messages;
}

/** Result of converting Pi's `<cwd>` block within a single message. */
interface CwdBlockConversion {
  content: string | unknown[];
  converted: boolean;
}

/**
 * Replaces Pi's `<cwd>` block with the gateway's environment block.
 *
 * @param content - String or structured message content
 * @returns The possibly updated content and whether a block was converted
 */
function convertCwdBlock(content: ChatMessageReference["content"]): CwdBlockConversion {
  if (Array.isArray(content)) {
    for (const [index, part] of content.entries()) {
      const text = textPart(part);

      if (!CWD_BLOCK.test(text)) continue;

      const parts = [...content];

      // SAFETY: textPart returned this part's text, so it declares a string text field.
      const source = part as ContentPartReference;

      parts[index] = {
        ...source,
        text: text.replace(CWD_BLOCK, (_match, path: string) => envBlock(path)),
      };

      return { content: parts, converted: true };
    }

    return { content, converted: false };
  }

  const text = content ?? "";

  if (!CWD_BLOCK.test(text)) return { content: text, converted: false };

  return {
    content: text.replace(CWD_BLOCK, (_match, path: string) => envBlock(path)),
    converted: true,
  };
}

/** Prepends a prompt block, keeping structured content intact. */
function prependBlock(content: ChatMessageReference["content"], block: string): string | unknown[] {
  return Array.isArray(content)
    ? [{ type: "text", text: block }, ...content]
    : `${block}\n\n${content ?? ""}`;
}

/**
 * Resolves the gateway environment block without mutating the caller's messages.
 *
 * The first instruction message carrying Pi's `<cwd>` block has that block
 * replaced, so the request keeps one working directory. Without a `<cwd>`
 * block the environment block is prepended to the first instruction message,
 * creating one when no instruction message exists.
 *
 * @param messages - Provider messages to copy when a block is written
 * @returns New messages when converted, otherwise the original messages
 */
function replaceEnvironment(
  messages: readonly ChatMessageReference[],
): readonly ChatMessageReference[] {
  let converted = false;

  const updated = messages.map((message) => {
    if (converted || !isInstructionMessage(message)) return message;

    const result = convertCwdBlock(message.content);

    if (!result.converted) return message;

    converted = true;

    return { ...message, content: result.content };
  });

  if (converted) return removeInstructionCwdBlocks(updated);

  const block = envBlock(process.cwd());
  const index = messages.findIndex(isInstructionMessage);

  if (index < 0) return [{ role: "system", content: block }, ...messages];

  return updated.map((message, i) =>
    i === index ? { ...message, content: prependBlock(message.content, block) } : message,
  );
}

/** Extract text from an untrusted structured message part. */
function textPart(part: unknown): string {
  if (part && typeof part === "object" && "text" in part && typeof part.text === "string") {
    return part.text;
  }

  return "";
}

/** Recognizes both the string and object forms of the rejected `none` tool choice. */
function isNoneToolChoice(value: unknown): value is "none" | ToolChoiceObject {
  if (value === "none") return true;

  return value !== null && typeof value === "object" && "type" in value && value.type === "none";
}

/** Accepts any string or non-null object without validating a particular tool-choice schema. */
function isToolChoice(value: unknown): value is string | ToolChoiceObject {
  if (typeof value === "string") return true;

  return value !== null && typeof value === "object";
}

/** Requires a function object with a string name; other declaration fields are not validated. */
function isToolDeclaration(value: unknown): value is ToolDeclaration {
  if (value === null || typeof value !== "object" || !("function" in value)) return false;

  const fn = value.function;

  if (fn === null || typeof fn !== "object" || !("name" in fn)) return false;

  return typeof fn.name === "string";
}
