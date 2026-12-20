// Run both versions against the same single-threaded browser evaluator.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { readFileSync, writeFileSync, renameSync, existsSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

import { replayMoves } from "../mcts/chess-engine.js";
import rules from "../rules.js";
import { chooseMove as current, SEARCH_TIME_MS } from "../az_web/search.mjs";
import { createEvaluator } from "../az_web/inference.mjs";

const [directory, shard, workers] = process.argv.slice(2);
const { chooseMove: previous } = await import(pathToFileURL(join(directory, "previous.mjs")));
const config = JSON.parse(readFileSync(join(directory, "config.json"), "utf8"));
const { size, openings, model } = config;
const settings = model.search.standard;
const data = readFileSync(new URL("../az_web/models/" + model.path, import.meta.url));
assert.equal(createHash("sha256").update(data).digest("hex"), model.sha256);
const evaluate = await createEvaluator(data);
await evaluate(replayMoves(size, []));

function play(env, moves, action) {
    const move = { row: Math.floor(action / size), col: action % size, player: env.currentPlayer };
    assert.ok(env.isLegalMove(move.row, move.col));
    moves.push(move);
    env.step(move);
}

async function game(prefix, side) {
    const env = replayMoves(size, []);
    const moves = [], decisions = [];
    for (const action of prefix) play(env, moves, action);
    while (!env.gameOver) {
        const isNew = env.currentPlayer === side;
        const choose = isNew ? current : previous;
        const start = performance.now();
        const move = await choose(env, evaluate, settings, model.cPuct);
        const ms = performance.now() - start;
        const action = move.row * size + move.col;
        const { simulations, exact = false } = move;
        assert.ok(Number.isInteger(simulations) && simulations >= 0);
        assert.ok(simulations <= (settings.extendTo ?? settings.simulations));
        if (!isNew) assert.ok(simulations === settings.simulations || simulations === settings.extendTo);
        const timed = isNew && !exact && ms >= SEARCH_TIME_MS;
        decisions.push([action, simulations, Math.round(ms * 10) / 10, exact ? "exact" : timed ? "limit" : "search"]);
        play(env, moves, action);
    }
    const web = rules.replayMoves(size, moves);
    assert.equal(web.winner, env.winner);
    const difference = web.board.flat().reduce((d, cell) => d + (cell === 1) - (cell === 2), 0);
    assert.equal(env.countStones().difference, difference);
    return { side, winner: env.winner, difference, decisions };
}

for (let i = Number(shard); i < openings.length; i += Number(workers)) {
    const file = join(directory, i + ".json");
    if (existsSync(file)) continue;
    const prefix = openings[i];
    const games = [];
    for (const side of i % 2 ? [2, 1] : [1, 2]) games.push(await game(prefix, side));
    writeFileSync(file + ".tmp", JSON.stringify({ pair: i, prefix, games }));
    renameSync(file + ".tmp", file);
}
