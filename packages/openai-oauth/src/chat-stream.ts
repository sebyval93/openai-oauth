import type { OpenAIOAuthProvider } from "@openai-oauth/ai-sdk"
import { streamText, type TextStreamPart, type ToolSet } from "ai"
import {
	createToolSet,
	toModelMessages,
	toToolChoice,
} from "./chat-messages.js"
import { emitRequestLog } from "./logging.js"
import {
	describeModelError,
	mapFinishReason,
	REASONING_SUMMARY,
	sseHeaders,
	toErrorResponse,
	toUsage,
} from "./shared.js"
import type {
	ChatRequest,
	OpenAIOAuthServerLogEvent,
	UsageLike,
} from "./types.js"

const encodeSse = (data: unknown): Uint8Array =>
	new TextEncoder().encode(`data: ${JSON.stringify(data)}\n\n`)

const encodeDone = (): Uint8Array =>
	new TextEncoder().encode("data: [DONE]\n\n")

const logChatStreamResult = (
	logger: ((event: OpenAIOAuthServerLogEvent) => void) | undefined,
	requestId: string,
	startedAt: number,
	finishReason: string,
	usage: UsageLike,
) => {
	emitRequestLog(logger, {
		type: "chat_response",
		requestId,
		path: "/v1/chat/completions",
		status: 200,
		stream: true,
		durationMs: Date.now() - startedAt,
		finishReason,
		usage,
	})
}

export const streamChatCompletions = async (
	request: ChatRequest,
	provider: OpenAIOAuthProvider,
	logContext: {
		logger?: (event: OpenAIOAuthServerLogEvent) => void
		requestId: string
		startedAt: number
	},
): Promise<Response> => {
	const toolIndexes = new Map<string, number>()
	const toolsWithDeltas = new Set<string>()
	let hasReasoning = false
	let reasoningNeedsSeparator = false
	const created = Math.floor(Date.now() / 1000)
	const id = `chatcmpl_${crypto.randomUUID()}`
	const result = streamText({
		model: provider(request.model ?? "gpt-5.2"),
		messages: toModelMessages(request.messages ?? []),
		tools: createToolSet(request.tools),
		toolChoice: toToolChoice(request.tool_choice),
		temperature: request.temperature,
		topP: request.top_p,
		stopSequences:
			typeof request.stop === "string"
				? [request.stop]
				: Array.isArray(request.stop)
					? request.stop
					: undefined,
		maxOutputTokens: request.max_tokens,
		providerOptions: {
			openai: {
				parallelToolCalls: request.parallel_tool_calls,
				reasoningEffort: request.reasoning_effort,
				reasoningSummary: REASONING_SUMMARY,
			},
		},
		// Failures are reported through the "error" stream part below; the SDK
		// default would also dump the whole error object to the console.
		onError: () => {},
	})

	// Hold the response back until Codex has accepted or refused the request
	// ("start" is emitted before the upstream call, everything else after it).
	// A refusal can then be answered with its real status and reason instead of
	// a 200 stream that breaks off without a word.
	const parts = result.fullStream[Symbol.asyncIterator]()
	const buffered: Array<TextStreamPart<ToolSet>> = []
	while (true) {
		const next = await parts.next()
		if (next.done) {
			break
		}

		if (next.value.type === "error") {
			const failure = describeModelError(next.value.error)
			emitRequestLog(logContext.logger, {
				type: "chat_error",
				requestId: logContext.requestId,
				path: "/v1/chat/completions",
				durationMs: Date.now() - logContext.startedAt,
				message: failure.message,
			})
			await parts.return?.()
			return toErrorResponse(failure.message, failure.status, failure.type)
		}

		buffered.push(next.value)
		if (next.value.type !== "start") {
			break
		}
	}

	async function* remainingParts() {
		yield* buffered
		while (true) {
			const next = await parts.next()
			if (next.done) {
				return
			}
			yield next.value
		}
	}

	const stream = new ReadableStream<Uint8Array>({
		async start(controller) {
			controller.enqueue(
				encodeSse({
					id,
					object: "chat.completion.chunk",
					created,
					model: request.model,
					choices: [
						{ index: 0, delta: { role: "assistant" }, finish_reason: null },
					],
				}),
			)

			for await (const part of remainingParts()) {
				switch (part.type) {
					// Codex only gives out summaries of its reasoning, one block per
					// thought. They go out the way chat frontends read thinking from
					// OpenAI-compatible servers: `delta.reasoning_content`.
					case "reasoning-start":
						reasoningNeedsSeparator = hasReasoning
						break
					case "reasoning-delta":
						if (part.text.length === 0) {
							break
						}
						controller.enqueue(
							encodeSse({
								id,
								object: "chat.completion.chunk",
								created,
								model: request.model,
								choices: [
									{
										index: 0,
										delta: {
											reasoning_content: reasoningNeedsSeparator
												? `\n\n${part.text}`
												: part.text,
										},
										finish_reason: null,
									},
								],
							}),
						)
						hasReasoning = true
						reasoningNeedsSeparator = false
						break
					case "text-delta":
						controller.enqueue(
							encodeSse({
								id,
								object: "chat.completion.chunk",
								created,
								model: request.model,
								choices: [
									{
										index: 0,
										delta: { content: part.text },
										finish_reason: null,
									},
								],
							}),
						)
						break
					case "tool-input-start": {
						const nextIndex = toolIndexes.size
						toolIndexes.set(part.id, nextIndex)
						controller.enqueue(
							encodeSse({
								id,
								object: "chat.completion.chunk",
								created,
								model: request.model,
								choices: [
									{
										index: 0,
										delta: {
											tool_calls: [
												{
													index: nextIndex,
													id: part.id,
													type: "function",
													function: { name: part.toolName, arguments: "" },
												},
											],
										},
										finish_reason: null,
									},
								],
							}),
						)
						break
					}
					case "tool-input-delta": {
						const index = toolIndexes.get(part.id)
						if (index == null) {
							break
						}
						toolsWithDeltas.add(part.id)

						controller.enqueue(
							encodeSse({
								id,
								object: "chat.completion.chunk",
								created,
								model: request.model,
								choices: [
									{
										index: 0,
										delta: {
											tool_calls: [
												{ index, function: { arguments: part.delta } },
											],
										},
										finish_reason: null,
									},
								],
							}),
						)
						break
					}
					case "tool-call": {
						// Some models (e.g. gpt-5.3-codex-spark) return tool call
						// arguments in one shot without streaming deltas. When no
						// tool-input-delta events were emitted, emit the complete
						// arguments from the final tool-call event.
						const index = toolIndexes.get(part.toolCallId)
						if (index == null || toolsWithDeltas.has(part.toolCallId)) {
							break
						}

						controller.enqueue(
							encodeSse({
								id,
								object: "chat.completion.chunk",
								created,
								model: request.model,
								choices: [
									{
										index: 0,
										delta: {
											tool_calls: [
												{
													index,
													function: {
														arguments: JSON.stringify(part.input),
													},
												},
											],
										},
										finish_reason: null,
									},
								],
							}),
						)
						break
					}
					case "finish":
						logChatStreamResult(
							logContext.logger,
							logContext.requestId,
							logContext.startedAt,
							part.finishReason,
							part.totalUsage,
						)
						controller.enqueue(
							encodeSse({
								id,
								object: "chat.completion.chunk",
								created,
								model: request.model,
								choices: [
									{
										index: 0,
										delta: {},
										finish_reason: mapFinishReason(part.finishReason),
									},
								],
							}),
						)
						controller.enqueue(
							encodeSse({
								id,
								object: "chat.completion.chunk",
								created,
								model: request.model,
								choices: [],
								usage: toUsage(part.totalUsage),
							}),
						)
						break
					case "error":
						emitRequestLog(logContext.logger, {
							type: "chat_error",
							requestId: logContext.requestId,
							path: "/v1/chat/completions",
							durationMs: Date.now() - logContext.startedAt,
							message:
								part.error instanceof Error
									? part.error.message
									: "Streaming chat completion failed.",
						})
						controller.error(
							part.error instanceof Error
								? part.error
								: new Error("Streaming chat completion failed.", {
										cause: part.error,
									}),
						)
						return
				}
			}

			controller.enqueue(encodeDone())
			controller.close()
		},
	})

	return new Response(stream, {
		status: 200,
		headers: sseHeaders,
	})
}
