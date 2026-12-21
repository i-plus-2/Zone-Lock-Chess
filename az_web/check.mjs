import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { performance } from "node:perf_hooks";

import { replayMoves } from "../mcts/chess-engine.js";
import { createEvaluator, encode } from "./inference.mjs";
import { chooseMove, SEARCH_TIME_MS } from "./search.mjs";

const [fixtureDirectory, modelDirectory = "az_web/models", ...sizes] = process.argv.slice(2);
if (!fixtureDirectory) throw new Error("Usage: node az_web/check.mjs FIXTURE_DIRECTORY [MODEL_DIRECTORY] [SIZE ...]");
const readJson = async path => JSON.parse(await readFile(path, "utf8"));
// Check exact visit counts independently of machine speed. Timed probes use the web defaults.
const fullSearch = (env, evaluate, settings, cPuct) =>
    chooseMove(env, evaluate, { ...settings, timeLimitMs: Infinity }, cPuct);
const manifest = await readJson(resolve(modelDirectory, "manifest.json"));
assert.equal(manifest.threshold, 2);

for (const key of sizes.length ? sizes : Object.keys(manifest.models)) {
    const model = manifest.models[key];
    assert.ok(model, `Unknown board size: ${key}`);
    const size = model.boardSize;
    const weights = await readFile(resolve(modelDirectory, model.path));
    assert.equal(weights.length, model.bytes);
    assert.equal(createHash("sha256").update(weights).digest("hex"), model.sha256);
    const beforeLoad = performance.now();
    const evaluate = await createEvaluator(weights);
    const initMs = performance.now() - beforeLoad;
    const records = await readJson(resolve(fixtureDirectory, `n${size}.json`));
    let maxPolicyError = 0;
    let maxValueError = 0;
    for (const record of records) {
        const env = replayMoves(size, record.moves);
        assert.deepEqual(Array.from(encode(env)), record.input);
        assert.deepEqual(env.legalMoves().map(({ row, col }) => row * size + col), record.legal);
        const { policy, value } = await evaluate(env);
        assert.equal(policy.length, record.policy.length);
        maxPolicyError = Math.max(maxPolicyError, ...policy.map((logit, i) => Math.abs(logit - record.policy[i])));
        maxValueError = Math.max(maxValueError, Math.abs(value - record.value));
    }
    assert.ok(maxPolicyError < 2e-4, `${size}: policy error ${maxPolicyError}`);
    assert.ok(maxValueError < 2e-5, `${size}: value error ${maxValueError}`);

    const probes = size >= 11 ? records : records.slice(0, 2);
    const searches = [];
    for (const [profile, settings] of Object.entries(model.search)) {
        for (const record of probes) {
            const env = replayMoves(size, record.moves);
            const beforeMove = performance.now();
            const move = await chooseMove(env, evaluate, settings, model.cPuct);
            assert.ok(env.isLegalMove(move.row, move.col));
            const elapsed = performance.now() - beforeMove;
            if (elapsed >= 1000) console.warn(`${size}x${size} ${profile} ply ${record.moves.length}: ${Math.round(elapsed)} ms`);
            const limit = settings.extendTo ?? settings.simulations;
            assert.ok(move.simulations >= 0 && move.simulations <= limit);
            if (move.exact) assert.equal(move.simulations, 0);
            else if (elapsed < (settings.timeLimitMs ?? SEARCH_TIME_MS)) {
                assert.ok(move.simulations === settings.simulations || move.simulations === settings.extendTo);
            }
            searches.push({
                profile, ply: record.moves.length, side: env.currentPlayer,
                ms: Math.round(performance.now() - beforeMove), ...move,
            });
        }
    }
    if (size === 9) {
        const center = replayMoves(9, [{ row: 4, col: 4, player: 1 }]);
        const base = await fullSearch(center, evaluate, { simulations: 64 }, model.cPuct);
        assert.deepEqual(base, { row: 0, col: 0, simulations: 64, visits: 1 });
        const extended = await fullSearch(center, evaluate, model.search.standard, model.cPuct);
        assert.deepEqual(extended, { row: 5, col: 3, simulations: 128, visits: 20 });

        const corner = replayMoves(9, [{ row: 0, col: 0, player: 1 }]);
        const clearWhiteChoice = await fullSearch(corner, evaluate, model.search.standard, model.cPuct);
        assert.equal(clearWhiteChoice.simulations, 64);
        assert.ok(clearWhiteChoice.visits > 1);

        const unfavorable = async env => ({ policy: new Float32Array(env.cellCount), value: 1 });
        const black = await fullSearch(replayMoves(9, []), unfavorable, model.search.standard, model.cPuct);
        assert.equal(black.visits, 1);
        assert.equal(black.simulations, 64);
    }
    console.log(JSON.stringify({ size, fixtures: records.length, maxPolicyError, maxValueError, initMs, searches }));
}

const flat = async env => ({ policy: new Float32Array(env.cellCount), value: 0 });
const open = replayMoves(11, []);
const adaptive = await fullSearch(open, flat, { simulations: 64, extendTo: 128, visitGap: 2 }, 1.5);
assert.equal(adaptive.simulations, 128);
assert.deepEqual({ row: adaptive.row, col: adaptive.col }, { row: 0, col: 0 });

const concentrated = async env => {
    const policy = new Float32Array(env.cellCount);
    const [{ row, col }] = env.legalMoves();
    policy[row * env.size + col] = 100;
    return { policy, value: 0 };
};
const clearLeader = await fullSearch(open, concentrated, { simulations: 64, extendTo: 128, visitGap: 2 }, 1.5);
assert.equal(clearLeader.simulations, 64);
