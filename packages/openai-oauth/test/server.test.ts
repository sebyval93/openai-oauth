import { promises as fs } from "node:fs"
import os from "node:os"
import path from "node:path"
import { afterEach, describe, expect, test, vi } from "vitest"
import { createOpenAIOAuthFetchHandler } from "../src/index.js"

const createAuthFile = async (): Promise<string> => {
	const root = await fs.mkdtemp(path.join(os.tmpdir(), "openai-oauth-server-"))
	const authPath = path.join(root, "auth.json")
	await fs.writeFile(
		authPath,
		JSON.stringify(
			{
				tokens: {
					access_token: "access-token",
					account_id: "acct-1",
				},
			},
			null,
			2,
		),
		"utf-8",
	)
	return authPath
}

describe("openai oauth server", () => {
	afterEach(() => {
		vi.restoreAllMocks()
	})

	test("lists configured models", async () => {
		const handler = createOpenAIOAuthFetchHandler({
			models: ["gpt-5.2", "gpt-5.1-codex"],
		})

		const response = await handler(
			new Request("http://localhost/v1/models", {
				method: "GET",
			}),
		)

		expect(response.status).toBe(200)
		await expect(response.json()).resolves.toEqual({
			object: "list",
			data: [
				{
					id: "gpt-5.2",
					object: "model",
					created: 0,
					owned_by: "codex-oauth",
				},
				{
					id: "gpt-5.1-codex",
					object: "model",
					created: 0,
					owned_by: "codex-oauth",
				},
			],
		})
	})

	test("loads account models from codex when no override is configured", async () => {
		const authFilePath = await createAuthFile()
		const fetch = vi.fn(async (input: RequestInfo | URL) => {
			if (String(input) === "https://registry.npmjs.org/@openai/codex/latest") {
				return Response.json({ version: "0.144.1" })
			}
			expect(String(input)).toContain(
				"/backend-api/codex/models?client_version=",
			)
			return new Response(
				JSON.stringify({
					models: [
						{ slug: "gpt-5.2" },
						{ slug: "gpt-5.1-codex" },
						{ slug: "gpt-5.2" },
					],
				}),
				{
					status: 200,
					headers: {
						"Content-Type": "application/json",
					},
				},
			)
		})
		const handler = createOpenAIOAuthFetchHandler({
			authFilePath,
			ensureFresh: false,
			fetch,
		})

		const response = await handler(
			new Request("http://localhost/v1/models", {
				method: "GET",
			}),
		)

		expect(response.status).toBe(200)
		expect(
			fetch.mock.calls.some(([input]) =>
				String(input).includes(
					"/backend-api/codex/models?client_version=0.144.1",
				),
			),
		).toBe(true)
		await expect(response.json()).resolves.toEqual({
			object: "list",
			data: [
				{
					id: "gpt-5.2",
					object: "model",
					created: 0,
					owned_by: "codex-oauth",
				},
				{
					id: "gpt-5.1-codex",
					object: "model",
					created: 0,
					owned_by: "codex-oauth",
				},
				{
					id: "gpt-image-2",
					object: "model",
					created: 0,
					owned_by: "codex-oauth",
				},
			],
		})

		await fs.rm(path.dirname(authFilePath), {
			recursive: true,
			force: true,
		})
	})

	test("returns an upstream error when codex model discovery fails", async () => {
		const authFilePath = await createAuthFile()
		const fetch = vi.fn(
			async () =>
				new Response(
					JSON.stringify({
						detail: "This account does not support codex model discovery.",
					}),
					{
						status: 403,
						headers: {
							"Content-Type": "application/json",
						},
					},
				),
		)
		const handler = createOpenAIOAuthFetchHandler({
			authFilePath,
			ensureFresh: false,
			fetch,
		})

		const response = await handler(
			new Request("http://localhost/v1/models", {
				method: "GET",
			}),
		)

		expect(response.status).toBe(502)
		await expect(response.json()).resolves.toEqual({
			error: {
				message: "This account does not support codex model discovery.",
				type: "upstream_error",
			},
		})

		await fs.rm(path.dirname(authFilePath), {
			recursive: true,
			force: true,
		})
	})

	test("reports the replay state mode in health", async () => {
		const handler = createOpenAIOAuthFetchHandler()
		const health = await handler(
			new Request("http://localhost/health", {
				method: "GET",
			}),
		)

		await expect(health.json()).resolves.toEqual({
			ok: true,
			replay_state: "stateless",
		})
	})

	test("does not opt the local proxy into browser CORS", async () => {
		const handler = createOpenAIOAuthFetchHandler()
		const response = await handler(
			new Request("http://localhost/health", {
				headers: { Origin: "https://app.example" },
			}),
		)

		expect(response.status).toBe(200)
		expect(response.headers.has("access-control-allow-origin")).toBe(false)
	})

	test("aggregates streaming responses requests into json when stream is false", async () => {
		const authFilePath = await createAuthFile()
		const fetch = vi.fn(async (input: RequestInfo | URL) => {
			if (String(input).includes("/backend-api/codex/models?")) {
				return new Response(
					JSON.stringify({
						models: [{ slug: "gpt-5.2", visibility: "list" }],
					}),
				)
			}
			const stream = new ReadableStream<Uint8Array>({
				start(controller) {
					controller.enqueue(
						new TextEncoder().encode(
							[
								"event: response.created",
								'data: {"response":{"id":"resp_1","status":"in_progress"}}',
								"",
								"event: response.completed",
								'data: {"response":{"id":"resp_1","status":"completed","output":[{"type":"message"}]}}',
								"",
							].join("\n"),
						),
					)
					controller.close()
				},
			})

			return new Response(stream, { status: 200 })
		})

		const handler = createOpenAIOAuthFetchHandler({
			authFilePath,
			ensureFresh: false,
			fetch,
			instructions: "server-instructions",
		})

		const response = await handler(
			new Request("http://localhost/v1/responses", {
				method: "POST",
				headers: {
					"Content-Type": "application/json",
				},
				body: JSON.stringify({
					model: "gpt-5.2",
					stream: false,
					max_output_tokens: 5,
				}),
			}),
		)

		const responseCalls = fetch.mock.calls.filter(([input]) =>
			String(input).endsWith("/backend-api/codex/responses"),
		)
		expect(responseCalls).toHaveLength(1)
		const [, init] = responseCalls[0] ?? []
		expect(JSON.parse(String(init?.body))).toMatchObject({
			model: "gpt-5.2",
			stream: true,
			instructions: "server-instructions",
		})

		expect(response.status).toBe(200)
		await expect(response.json()).resolves.toEqual({
			id: "resp_1",
			status: "completed",
			output: [{ type: "message" }],
		})

		await fs.rm(path.dirname(authFilePath), {
			recursive: true,
			force: true,
		})
	})

	test("returns finish reason and usage for chat completions", async () => {
		const authFilePath = await createAuthFile()
		const handler = createOpenAIOAuthFetchHandler({
			authFilePath,
			codexVersion: "0.144.1",
			ensureFresh: false,
			fetch: async (input) => {
				if (String(input).includes("/backend-api/codex/models?")) {
					return Response.json({
						models: [
							{
								slug: "gpt-5.4-mini",
								visibility: "list",
								use_responses_lite: true,
							},
						],
					})
				}

				return new Response(
					[
						"event: response.created",
						'data: {"type":"response.created","response":{"id":"resp_1","model":"gpt-5.4-mini","created_at":1735689600}}',
						"",
						"event: response.output_item.added",
						'data: {"type":"response.output_item.added","output_index":0,"item":{"type":"message","id":"msg_1","phase":"final_answer"}}',
						"",
						"event: response.output_text.delta",
						'data: {"type":"response.output_text.delta","item_id":"msg_1","output_index":0,"content_index":0,"delta":"hello"}',
						"",
						"event: response.output_item.done",
						'data: {"type":"response.output_item.done","output_index":0,"item":{"type":"message","id":"msg_1","phase":"final_answer"}}',
						"",
						"event: response.completed",
						'data: {"type":"response.completed","response":{"id":"resp_1","model":"gpt-5.4-mini","created_at":1735689600,"status":"completed","output":[],"usage":{"input_tokens":3,"input_tokens_details":{"cached_tokens":1},"output_tokens":2,"output_tokens_details":{"reasoning_tokens":0}}}}',
						"",
						"",
					].join("\n"),
					{
						headers: { "Content-Type": "text/event-stream" },
					},
				)
			},
		})

		const response = await handler(
			new Request("http://localhost/v1/chat/completions", {
				method: "POST",
				headers: {
					"Content-Type": "application/json",
				},
				body: JSON.stringify({
					model: "gpt-5.4-mini",
					messages: [{ role: "user", content: "say hello" }],
				}),
			}),
		)

		const result = await response.json()
		expect(response.status, JSON.stringify(result)).toBe(200)
		expect(result).toMatchObject({
			choices: [
				{
					finish_reason: "stop",
				},
			],
			usage: {
				prompt_tokens: 3,
				completion_tokens: 2,
				total_tokens: 5,
				prompt_tokens_details: {
					cached_tokens: 1,
				},
				completion_tokens_details: {
					reasoning_tokens: 0,
				},
			},
		})

		await fs.rm(path.dirname(authFilePath), {
			recursive: true,
			force: true,
		})
	})

	// Model ids newer than the pinned AI SDK knows (gpt-6.x) used to be treated
	// as non-reasoning models: sampling settings went upstream, where Codex
	// rejects them, and reasoning_effort was dropped.
	test("drops sampling settings and keeps a supported reasoning effort for unknown model ids", async () => {
		const authFilePath = await createAuthFile()
		let upstreamBody: Record<string, unknown> = {}
		const handler = createOpenAIOAuthFetchHandler({
			authFilePath,
			codexVersion: "0.144.1",
			ensureFresh: false,
			fetch: async (input, init) => {
				if (String(input).includes("/backend-api/codex/models?")) {
					return Response.json({
						models: [
							{
								slug: "gpt-6.3-astra",
								supported_reasoning_levels: [
									{ effort: "low" },
									{ effort: "medium" },
								],
							},
						],
					})
				}

				upstreamBody = JSON.parse(String(init?.body))
				return new Response(
					[
						'data: {"type":"response.created","response":{"id":"resp_1","model":"gpt-6.3-astra","created_at":1735689600}}',
						"",
						'data: {"type":"response.completed","response":{"id":"resp_1","model":"gpt-6.3-astra","created_at":1735689600,"status":"completed","output":[],"usage":{"input_tokens":3,"output_tokens":2}}}',
						"",
						"",
					].join("\n"),
					{ headers: { "Content-Type": "text/event-stream" } },
				)
			},
		})

		const response = await handler(
			new Request("http://localhost/v1/chat/completions", {
				method: "POST",
				headers: { "Content-Type": "application/json" },
				body: JSON.stringify({
					model: "gpt-6.3-astra",
					messages: [
						{ role: "system", content: "be brief" },
						{ role: "user", content: "say hello" },
					],
					temperature: 0.9,
					top_p: 0.95,
					presence_penalty: 0,
					max_tokens: 300,
					// Not offered by the model: the nearest supported level is used.
					reasoning_effort: "minimal",
				}),
			}),
		)

		expect(response.status, await response.clone().text()).toBe(200)
		expect(upstreamBody).not.toHaveProperty("temperature")
		expect(upstreamBody).not.toHaveProperty("top_p")
		expect(upstreamBody).not.toHaveProperty("max_output_tokens")
		expect(upstreamBody.reasoning).toMatchObject({ effort: "low" })

		await fs.rm(path.dirname(authFilePath), { recursive: true, force: true })
	})

	// Chat frontends fill their "thinking" box from delta.reasoning_content;
	// without a requested summary Codex sends no reasoning text at all.
	test("asks for a reasoning summary and streams it as reasoning_content", async () => {
		const authFilePath = await createAuthFile()
		let upstreamBody: Record<string, unknown> = {}
		const event = (data: Record<string, unknown>) =>
			`data: ${JSON.stringify(data)}\n`
		const handler = createOpenAIOAuthFetchHandler({
			authFilePath,
			codexVersion: "0.144.1",
			ensureFresh: false,
			fetch: async (input, init) => {
				if (String(input).includes("/backend-api/codex/models?")) {
					return Response.json({ models: [{ slug: "gpt-6.3-astra" }] })
				}

				upstreamBody = JSON.parse(String(init?.body))
				return new Response(
					[
						event({
							type: "response.created",
							response: {
								id: "resp_1",
								model: "gpt-6.3-astra",
								created_at: 1735689600,
							},
						}),
						event({
							type: "response.output_item.added",
							output_index: 0,
							item: { type: "reasoning", id: "rs_1", summary: [] },
						}),
						event({
							type: "response.reasoning_summary_part.added",
							item_id: "rs_1",
							summary_index: 0,
						}),
						event({
							type: "response.reasoning_summary_text.delta",
							item_id: "rs_1",
							summary_index: 0,
							delta: "weighing options",
						}),
						event({
							type: "response.reasoning_summary_part.done",
							item_id: "rs_1",
							summary_index: 0,
						}),
						event({
							type: "response.output_item.done",
							output_index: 0,
							item: { type: "reasoning", id: "rs_1", summary: [] },
						}),
						event({
							type: "response.output_item.added",
							output_index: 1,
							item: { type: "message", id: "msg_1" },
						}),
						event({
							type: "response.output_text.delta",
							item_id: "msg_1",
							output_index: 1,
							content_index: 0,
							delta: "hello",
						}),
						event({
							type: "response.output_item.done",
							output_index: 1,
							item: { type: "message", id: "msg_1" },
						}),
						event({
							type: "response.completed",
							response: {
								id: "resp_1",
								model: "gpt-6.3-astra",
								created_at: 1735689600,
								status: "completed",
								output: [],
								usage: { input_tokens: 3, output_tokens: 2 },
							},
						}),
						"",
					].join("\n"),
					{ headers: { "Content-Type": "text/event-stream" } },
				)
			},
		})

		const response = await handler(
			new Request("http://localhost/v1/chat/completions", {
				method: "POST",
				headers: { "Content-Type": "application/json" },
				body: JSON.stringify({
					model: "gpt-6.3-astra",
					messages: [{ role: "user", content: "say hello" }],
					stream: true,
				}),
			}),
		)

		const deltas = (await response.text())
			.split("\n")
			.filter((line) => line.startsWith("data: {"))
			.map((line) => JSON.parse(line.slice(6)).choices?.[0]?.delta ?? {})

		expect(upstreamBody.reasoning).toMatchObject({ summary: "auto" })
		expect(
			deltas.flatMap((delta) =>
				Object.entries(delta).filter(([key]) => key !== "role"),
			),
		).toEqual([
			["reasoning_content", "weighing options"],
			["content", "hello"],
		])

		await fs.rm(path.dirname(authFilePath), { recursive: true, force: true })
	})

	// A refused streaming request used to answer 200 and then break the
	// connection, so the chat frontend had nothing to show.
	test("answers a refused streaming chat request with the upstream status and reason", async () => {
		const authFilePath = await createAuthFile()
		const handler = createOpenAIOAuthFetchHandler({
			authFilePath,
			codexVersion: "0.144.1",
			ensureFresh: false,
			fetch: async (input) => {
				if (String(input).includes("/backend-api/codex/models?")) {
					return Response.json({ models: [{ slug: "gpt-6.3-astra" }] })
				}

				return Response.json(
					{ detail: "Unsupported parameter: something" },
					{ status: 400 },
				)
			},
		})

		const response = await handler(
			new Request("http://localhost/v1/chat/completions", {
				method: "POST",
				headers: { "Content-Type": "application/json" },
				body: JSON.stringify({
					model: "gpt-6.3-astra",
					messages: [{ role: "user", content: "say hello" }],
					stream: true,
				}),
			}),
		)

		expect(response.status).toBe(400)
		await expect(response.json()).resolves.toEqual({
			error: {
				message: "Unsupported parameter: something",
				type: "upstream_error",
			},
		})

		await fs.rm(path.dirname(authFilePath), { recursive: true, force: true })
	})

	test("rejects previous_response_id on the stateless responses endpoint", async () => {
		const authFilePath = await createAuthFile()
		const fetch = vi.fn()
		const handler = createOpenAIOAuthFetchHandler({
			authFilePath,
			ensureFresh: false,
			fetch,
		})

		const response = await handler(
			new Request("http://localhost/v1/responses", {
				method: "POST",
				headers: {
					"Content-Type": "application/json",
				},
				body: JSON.stringify({
					model: "gpt-5.2",
					stream: false,
					previous_response_id: "resp_1",
					input: [],
				}),
			}),
		)

		expect(response.status).toBe(400)
		expect(fetch).not.toHaveBeenCalled()
	})

	test("exposes OpenAI-compatible image generation and edit routes", async () => {
		const authFilePath = await createAuthFile()
		const requests: Array<{ path: string; body: Record<string, unknown> }> = []
		const fetch = vi.fn(
			async (input: RequestInfo | URL, init?: RequestInit) => {
				const url = new URL(String(input))
				requests.push({
					path: url.pathname,
					body: JSON.parse(String(init?.body)),
				})
				return Response.json(
					{
						created: 1,
						data: [{ b64_json: "AQID" }],
						usage: { input_tokens: 2, output_tokens: 3, total_tokens: 5 },
					},
					{
						headers: {
							"content-encoding": "gzip",
							"content-length": "999",
						},
					},
				)
			},
		)
		const handler = createOpenAIOAuthFetchHandler({
			authFilePath,
			ensureFresh: false,
			fetch,
		})

		const generated = await handler(
			new Request("http://localhost/v1/images/generations", {
				method: "POST",
				headers: { "Content-Type": "application/json" },
				body: JSON.stringify({ prompt: "draw a square" }),
			}),
		)
		const editBody = new FormData()
		editBody.set("prompt", "add a red hat")
		editBody.set(
			"image",
			new Blob([new Uint8Array([1, 2, 3])], { type: "image/png" }),
			"input.png",
		)
		const edited = await handler(
			new Request("http://localhost/v1/images/edits", {
				method: "POST",
				body: editBody,
			}),
		)

		expect(generated.status).toBe(200)
		expect(edited.status).toBe(200)
		expect(generated.headers.get("content-encoding")).toBeNull()
		expect(generated.headers.get("content-length")).toBeNull()
		await expect(generated.json()).resolves.toMatchObject({
			data: [{ b64_json: "AQID" }],
			usage: { total_tokens: 5 },
		})
		await expect(edited.json()).resolves.toMatchObject({
			data: [{ b64_json: "AQID" }],
		})
		expect(requests).toEqual([
			{
				path: "/backend-api/codex/images/generations",
				body: { model: "gpt-image-2", prompt: "draw a square" },
			},
			{
				path: "/backend-api/codex/images/edits",
				body: {
					images: [{ image_url: "data:image/png;base64,AQID" }],
					model: "gpt-image-2",
					prompt: "add a red hat",
				},
			},
		])
	})

	test("emits a chat error log when messages is invalid", async () => {
		const requestLogger = vi.fn()
		const handler = createOpenAIOAuthFetchHandler({
			requestLogger,
		})

		const response = await handler(
			new Request("http://localhost/v1/chat/completions", {
				method: "POST",
				headers: {
					"Content-Type": "application/json",
				},
				body: JSON.stringify({
					model: "gpt-5.4",
					messages: "not-an-array",
				}),
			}),
		)

		expect(response.status).toBe(400)
		expect(requestLogger).toHaveBeenCalledWith(
			expect.objectContaining({
				type: "chat_error",
				path: "/v1/chat/completions",
				message: "`messages` must be an array.",
			}),
		)
	})
})
