#!/usr/bin/env node
/** Ordinary recorded-sensor tasks only; native control/tool scenarios are not migrated. */
import { readFile } from 'node:fs/promises';
import { pathToFileURL } from 'node:url';
import { resolve } from 'node:path';
import { Conversation, localClient } from './openai_chat.mjs';

export async function recordedSmoke(client, { stream = true } = {}) {
    // Read the frozen prompt/budget/exact scoring criteria, never paraphrase them.
    const scenario = JSON.parse(await readFile(new URL('./scenarios/recorded-sensors-v1.json', import.meta.url)));
    const chat = new Conversation(client);
    const checks = [];
    let prompt, result;
    for (const op of scenario.operations) {
        switch (op.op) {
        case 'create': case 'close': break;
        case 'pause': await new Promise(resolve => setTimeout(resolve, op.seconds * 1000)); break;
        case 'reset': chat.reset(); break;
        case 'message': prompt = op.content; break;
        case 'generate': chat.budget = op.budget; result = await chat.send(prompt, { stream }); break;
        case 'score': checks.push({ id: op.id, expected_text: op.text, actual_text: result.text,
            completed_turn: result.finish === 'stop',
            success: result.finish === 'stop' && result.text === op.text }); break;
        default: throw new Error('not an ordinary task');
        }
    }
    return { task_checks: checks, task_success: checks.every(check => check.success), performance_evidence: false };
}
if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
    const [baseURL, sdkPath] = process.argv.slice(2);
    recordedSmoke(await localClient({ baseURL, sdkPath })).then(report => {
        console.log(JSON.stringify(report));
        if (!report.task_success) process.exitCode = 1;
    }).catch(error => { console.error(error); process.exitCode = 1; });
}
