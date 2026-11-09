import assert from 'node:assert/strict';
import { createServer } from 'node:http';
import { once } from 'node:events';
import { spawn } from 'node:child_process';
import { readFile } from 'node:fs/promises';
import { localClient, Conversation } from '../tools/openai_chat.mjs';
import { recordedSmoke } from '../tools/openai_workload.mjs';

// Deliberate response fixtures test ordinary client behavior, NOT C conformance.
const requests = [];
let mode = 'success';
const fixture = createServer(async (req, res) => {
    let body = '';
    for await (const data of req) body += data;
    const input = JSON.parse(body);
    requests.push(input);
    res.writeHead(200, { 'Content-Type': input.stream ? 'text/event-stream' : 'application/json' });
    if (mode === 'postheaders') {
        res.end('data: {"error":{"message":"deliberate postheaders failure","type":"server_error","code":"fixture"}}\n\n');
        return;
    }
    const scenario = JSON.parse(await readFile(new URL('../tools/scenarios/recorded-sensors-v1.json', import.meta.url)));
    const user = input.messages.at(-1).content;
    const index = scenario.operations.findIndex(op => op.op === 'message' && op.content === user);
    const text = index >= 0 ? scenario.operations[index + 2].text : 'OK';
    const usage = { prompt_tokens: 10, completion_tokens: 2, total_tokens: 12 };
    if (input.stream) {
        for (const chunk of [{ choices: [{ delta: { content: text }, finish_reason: null }] },
            { choices: [{ delta: {}, finish_reason: 'stop' }] }, { choices: [], usage }]) {
            res.write(`data: ${JSON.stringify(chunk)}\n\n`);
        }
        res.end('data: [DONE]\n\n');
    } else res.end(JSON.stringify({ choices: [{ message: { role: 'assistant', content: text }, finish_reason: 'stop' }], usage }));
});
fixture.listen(0, '127.0.0.1');
await once(fixture, 'listening');
const baseURL = `http://127.0.0.1:${fixture.address().port}/v1`;
try {
    const client = await localClient({ baseURL });
    const chat = new Conversation(client, { system: 'Brief' });
    await chat.send('first');
    await chat.send('second');
    assert.deepEqual(requests.at(-1).messages, [
        { role: 'system', content: 'Brief' }, { role: 'user', content: 'first' },
        { role: 'assistant', content: 'OK' }, { role: 'user', content: 'second' }]);
    chat.reset();
    await chat.send('fresh');
    assert.equal(requests.at(-1).messages.length, 2);
    const before = chat.history;
    mode = 'postheaders';
    await assert.rejects(chat.send('broken'), /deliberate postheaders failure/);
    assert.deepEqual(chat.history, before);
    mode = 'success';
    const controller = new AbortController();
    await assert.rejects(chat.send('abort partial', { signal: controller.signal,
        onText: () => controller.abort() }));
    assert.deepEqual(chat.history, before);
    await assert.rejects(chat.send('callback failure', { onText: () => { throw new Error('display failed'); } }), /display failed/);
    assert.deepEqual(chat.history, before);
    await chat.send('recovered');
    for (const stream of [false, true]) {
        const result = await recordedSmoke(client, { stream });
        assert.equal(result.task_success, true);
        assert.equal(result.task_checks.length, 3);
    }
    const child = spawn(process.execPath, ['tools/openai_chat.mjs', '--base-url', baseURL],
        { stdio: ['pipe', 'pipe', 'pipe'] });
    let output = '', errors = '';
    child.stdout.on('data', data => { output += data; });
    child.stderr.on('data', data => { errors += data; });
    child.stdin.end('hello\n/reset\nfresh\n/quit\n');
    const exit = once(child, 'exit');
    let timer;
    let code;
    try {
        [code] = await Promise.race([exit, new Promise((_, reject) => {
            timer = setTimeout(() => reject(new Error('CLI deadline exceeded')), 10000);
        })]);
    } finally {
        clearTimeout(timer);
        if (child.exitCode === null && child.signalCode === null) {
            child.kill('SIGKILL');
            try {
                await Promise.race([exit, new Promise((_, reject) => {
                    timer = setTimeout(() => reject(new Error('CLI kill deadline exceeded')), 3000);
                })]);
            } finally { clearTimeout(timer); }
        }
    }
    assert.equal(code, 0, errors);
    assert.equal(output, 'OK\nOK\n');
    assert.equal(requests.at(-1).messages.length, 1);
    console.log('Ordinary client deliberate response-fixture tests PASS (not server conformance or model quality)');
} finally { fixture.closeAllConnections(); await new Promise(resolve => fixture.close(resolve)); }
