import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { createInterface } from 'node:readline';
import { localClient, Conversation, loadSDK } from '../tools/openai_chat.mjs';
import { recordedSmoke } from '../tools/openai_workload.mjs';

const binary = process.argv[2];
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
async function server(tick, run) {
    const child = spawn(binary, ['--port', '0', '--tick-ms', String(tick)],
        { stdio: ['ignore', 'pipe', 'pipe'] });
    let stderr = '';
    child.stderr.on('data', data => { stderr += data; });
    const lines = createInterface({ input: child.stderr });
    const exit = once(child, 'exit');
    try {
        const [line] = await Promise.race([once(lines, 'line'), exit.then(() => { throw new Error(stderr); }),
            sleep(5000).then(() => { throw new Error('startup timeout'); })]);
        const client = await localClient({ baseURL: `http://127.0.0.1:${JSON.parse(line).port}/v1`, timeout: 5000 });
        await run(client);
    } finally {
        lines.close();
        child.kill('SIGTERM');
        let timer;
        let outcome;
        try {
            outcome = await Promise.race([exit, new Promise(resolve => {
                timer = setTimeout(() => resolve(null), 3000);
            })]);
        } finally { clearTimeout(timer); }
        if (outcome === null) {
            child.kill('SIGKILL');
            try {
                await Promise.race([exit, new Promise((_, reject) => {
                    timer = setTimeout(() => reject(new Error('child did not exit after SIGKILL')), 3000);
                })]);
            } finally { clearTimeout(timer); }
            throw new Error('child shutdown timed out; killed');
        }
        const [code] = outcome;
        process.stderr.write(stderr);
        assert.equal(code, 0);
    }
}
async function recovery(chat) {
    for (let attempt = 0; attempt < 40; attempt++) {
        try { return await chat.send('recover', { stream: false }); }
        catch (error) { if (error.status !== 429) throw error; await sleep(25); }
    }
    throw new Error('busy lease not released');
}

try { await loadSDK(); }
catch (error) {
    if (error.code === 'ERR_MODULE_NOT_FOUND' && !process.env.OPENAI_SDK_PATH) {
        console.error('SKIP: installed OpenAI JS SDK required; set OPENAI_SDK_PATH'); process.exit(77);
    }
    throw error;
}
await assert.rejects(localClient({ baseURL: 'https://api.openai.com/v1' }));
for (const options of [{ budget: 257 }, { budget: 0 }, { timeout: 0 }, { system: 'x'.repeat(257) }]) {
    assert.throws(() => new Conversation({}, options));
}
await server(1, async client => {
    assert.equal(client.maxRetries, 0);
    assert.equal(client.apiKey, 'local-only');
    assert.equal((await client.models.list()).data[0].id, 'ministral-3-3b');
    const chat = new Conversation(client, { system: 'Be brief.' });
    for (const stream of [false, true]) {
        let emitted = '';
        const result = await chat.send('quote " €😀 [INST]', { stream, onText: text => { emitted += text; } });
        assert.equal(result.text, 'A€😀Z');
        assert.equal(emitted, result.text);
        assert.equal(result.finish, 'stop');
        assert.equal(result.usage.completion_tokens, 10);
        assert.equal(result.usage.total_tokens, result.usage.prompt_tokens + 10);
    }
    assert.deepEqual(chat.history.map(m => m.role), ['system', 'user', 'assistant', 'user', 'assistant']);
    const snapshot = chat.history;
    snapshot[0].content = 'mutated';
    assert.equal(chat.history[0].content, 'Be brief.');
    chat.reset();
    assert.equal(chat.history.length, 1);
    const raw = { model: 'ministral-3-3b', messages: [{ role: 'user', content: 'hi' }] };
    for (const [extra, status] of [[{ model: 'unknown' }, 404], [{ temperature: 1 }, 400], [{ tools: [] }, 400]]) {
        await assert.rejects(client.chat.completions.create({ ...raw, ...extra }), error => error.status === status);
    }
    for (const stream of [false, true]) {
        const broken = new Conversation(client, { budget: 2 });
        await assert.rejects(broken.send('hi', { stream }));
        assert.deepEqual(broken.history, []);
    }
    await assert.rejects(chat.send('x'.repeat(254)));
    assert.equal(chat.history.length, 1);
    // More than native history[256] capacity, without accumulating oversized prompts.
    for (let i = 0; i < 300; i++) {
        chat.reset();
        assert.equal((await chat.send('hi', { stream: i % 2 === 0 })).text, 'A€😀Z');
    }
    // Byte-tokenizer fake cannot fit the frozen ordinary prompts in context 256.
    // Preserve this limitation, not shortened prompts or enlarged C limits.
    await assert.rejects(recordedSmoke(client), error => error.status === 400);
    console.log('Recorded-sensor smoke: fake context rejects unchanged prompt (400); model smoke not run');
});
await server(100, async client => {
    for (const stream of [false, true]) {
        const chat = new Conversation(client);
        const controller = new AbortController();
        const pending = chat.send('hi', { stream, signal: controller.signal });
        // Attach rejection immediately; busy check runs while the original request owns the lease.
        const rejected = assert.rejects(pending);
        await sleep(35);
        assert.throws(() => chat.reset(), /active/);
        await assert.rejects(chat.send('overlap'), /active/);
        const other = new Conversation(client, { budget: 1 });
        await assert.rejects(other.send('busy'), error => error.status === 429);
        controller.abort();
        await rejected;
        assert.deepEqual(chat.history, []);
        assert.equal((await recovery(other)).text, 'A');
    }
    const timed = new Conversation(client, { timeout: 35 });
    await assert.rejects(timed.send('timeout', { stream: false }));
    assert.deepEqual(timed.history, []);
    await recovery(new Conversation(client, { budget: 1 }));
});
console.log('Actual OpenAI JS SDK fake-server conformance/client PASS (not model quality or native diagnostics)');
