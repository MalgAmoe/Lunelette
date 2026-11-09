#!/usr/bin/env node
/** Local-only ordinary Chat Completions. No native continuation or tool semantics. */
import { pathToFileURL } from 'node:url';
import { resolve, join } from 'node:path';
import { stat } from 'node:fs/promises';
import { createInterface } from 'node:readline/promises';

export async function loadSDK(location = process.env.OPENAI_SDK_PATH) {
    if (!location) return (await import('openai')).default;
    const path = resolve(location);
    return (await import(pathToFileURL((await stat(path)).isDirectory()
        ? join(path, 'index.mjs') : path).href)).default;
}

export async function localClient({ sdkPath, baseURL = 'http://127.0.0.1:8080/v1', timeout = 10000 } = {}) {
    const url = new URL(baseURL);
    if (url.protocol !== 'http:' || !['127.0.0.1', '[::1]', 'localhost'].includes(url.hostname)
        || url.username || url.password || url.search || url.hash || url.pathname !== '/v1') {
        throw new Error('base URL must be loopback HTTP with path /v1');
    }
    if (!Number.isFinite(timeout) || timeout <= 0) throw new Error('positive timeout required');
    const OpenAI = await loadSDK(sdkPath);
    // Explicit dummy credential: never read OPENAI_API_KEY or organization/project env.
    return new OpenAI({ baseURL, apiKey: 'local-only', organization: null, project: null,
        timeout, maxRetries: 0 });
}

export class Conversation {
    #history;
    #active = false;
    constructor(client, { system = '', budget = 32, timeout = 10000 } = {}) {
        if (typeof system !== 'string' || Buffer.byteLength(system) > 256) throw new Error('system exceeds 256 bytes');
        if (!Number.isInteger(budget) || budget < 1 || budget > 256) throw new Error('budget outside 1..256');
        if (!Number.isFinite(timeout) || timeout <= 0) throw new Error('positive timeout required');
        this.client = client;
        this.budget = budget;
        this.timeout = timeout;
        this.system = system;
        this.#history = system ? [{ role: 'system', content: system }] : [];
    }
    get history() { return this.#history.map(message => ({ ...message })); }
    reset() {
        if (this.#active) throw new Error('request active');
        this.#history = this.system ? [{ role: 'system', content: this.system }] : [];
    }
    async send(content, { stream = true, signal, onText = () => {} } = {}) {
        if (this.#active) throw new Error('request active');
        if (typeof content !== 'string') throw new Error('text required');
        this.#active = true;
        const controller = new AbortController();
        const abort = () => controller.abort();
        signal?.addEventListener('abort', abort, { once: true });
        if (signal?.aborted) abort();
        const timer = setTimeout(abort, this.timeout);
        let response;
        try {
            const messages = [...this.history, { role: 'user', content }];
            response = await this.client.chat.completions.create({ model: 'ministral-3-3b',
                messages, temperature: 0, max_completion_tokens: this.budget, stream,
                ...(stream ? { stream_options: { include_usage: true } } : {}) },
            { signal: controller.signal, timeout: this.timeout, maxRetries: 0 });
            let text = '', finish = null, usage = null;
            if (stream) {
                for await (const chunk of response) {
                    if (chunk.usage) usage = chunk.usage;
                    const choice = chunk.choices[0];
                    if (choice?.finish_reason) finish = choice.finish_reason;
                    if (choice?.delta.content) {
                        text += choice.delta.content;
                        onText(choice.delta.content);
                    }
                }
            } else {
                text = response.choices[0].message.content ?? '';
                finish = response.choices[0].finish_reason;
                usage = response.usage;
                onText(text);
            }
            if (controller.signal.aborted) throw new Error('request aborted');
            if (!['stop', 'length'].includes(finish) || !text) throw new Error('incomplete or empty assistant response');
            // Commit a complete pair only; failures/abort never persist a user or partial assistant.
            this.#history = [...messages, { role: 'assistant', content: text }];
            return { text, finish, usage };
        } finally {
            response?.controller?.abort();
            clearTimeout(timer);
            signal?.removeEventListener('abort', abort);
            this.#active = false;
        }
    }
}

export async function main(args = process.argv.slice(2)) {
    const options = {};
    const names = { '--sdk-path': 'sdkPath', '--base-url': 'baseURL', '--system': 'system',
        '--budget': 'budget', '--timeout-ms': 'timeout' };
    for (let i = 0; i < args.length; i += 2) {
        if (!names[args[i]] || args[i + 1] === undefined) throw new Error('expected --sdk-path, --base-url, --system, --budget or --timeout-ms VALUE');
        options[names[args[i]]] = ['--budget', '--timeout-ms'].includes(args[i]) ? Number(args[i + 1]) : args[i + 1];
    }
    const chat = new Conversation(await localClient(options), options);
    const input = createInterface({ input: process.stdin, output: process.stdout });
    let active;
    const interrupt = () => { if (active) active.abort(); else input.close(); };
    input.on('SIGINT', interrupt);
    process.on('SIGINT', interrupt);
    try {
        for await (const line of input) {
            if (line === '/quit') break;
            if (line === '/reset') { chat.reset(); continue; }
            active = new AbortController();
            try { await chat.send(line, { signal: active.signal, onText: text => process.stdout.write(text) }); }
            catch (error) { console.error(`Request failed; turn discarded: ${error.message}`); }
            finally { active = undefined; process.stdout.write('\n'); }
        }
    } finally { input.close(); process.removeListener('SIGINT', interrupt); }
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
    main().catch(error => { console.error(error.message); process.exitCode = 1; });
}
