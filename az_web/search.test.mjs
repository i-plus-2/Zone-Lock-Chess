import assert from "node:assert/strict";
import test from "node:test";

import { replayMoves } from "../mcts/chess-engine.js";
import { candidates, settledValue, solveEndgame } from "./endgame.mjs";
import { chooseMove } from "./search.mjs";

const settings = { rootWidth: 16, simulations: 128, timeLimitMs: Infinity };
const flat = async env => ({ policy: new Float32Array(env.cellCount), value: 0 });

// Exhaust all legal replies, including moves on isolated cells, using only
// the site's auto-fill rules as the reference.
function minimax(env) {
    if (env.gameOver) return env.winner === 0 ? 0 : env.winner === env.currentPlayer ? 1 : -1;
    let best = -1;
    for (const move of env.legalMoves()) {
        const child = env.clone();
        child.step(move);
        best = Math.max(best, -minimax(child));
        if (best === 1) break;
    }
    return best;
}

for (const size of [7, 9, 11, 13]) {
    test(`${size}x${size} exact results and moves agree with exhaustive play`, async () => {
        let seed = size, checked = 0;
        for (let game = 0; game < 40; game++) {
            const env = replayMoves(size, []);
            while (!env.gameOver && env.legalCount(1) + env.legalCount(2) > 8) {
                const moves = env.legalMoves();
                seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
                env.step(moves[seed % moves.length]);
            }
            if (env.gameOver) continue;
            const expected = minimax(env);
            const move = await chooseMove(env, () => assert.fail("Unexpected inference"), { simulations: 64 }, 1.5);
            assert.ok(move.exact);
            if (move.value !== undefined) {
                assert.ok(move.value === expected);
                checked++;
            }
            env.step(move);
            assert.ok(-minimax(env) === expected);
        }
        assert.ok(checked > 0);
    });
}

test("PUCT reports the policy leader before search and refreshes it during extensions", async () => {
    const env = replayMoves(9, []);
    const reports = [];
    const profile = { simulations: 64, extendTo: 128, visitGap: 2, timeLimitMs: Infinity };
    const move = await chooseMove(env, flat, profile, 1.5, m => reports.push(m));
    assert.equal(move.simulations, 128);
    assert.deepEqual(reports.map(m => m.simulations), [0, 16, 32, 48, 64, 80, 96, 112, 128]);
    assert.ok(reports.every(m => env.isLegalMove(m.row, m.col)));
    const late = await chooseMove(env, async s => {
        const result = await flat(s);
        result.policy[40] = 10;
        return result;
    }, { ...profile, timeLimitMs: 0 }, 1.5);
    assert.deepEqual(late, { row: 4, col: 4, visits: 0, simulations: 0 });
});

test("13x13 sequential halving shares visits evenly and reports a legal fallback", async () => {
    const env = replayMoves(13, []);
    const reports = [];
    const move = await chooseMove(env, flat, settings, 1.5, m => reports.push(m));
    assert.deepEqual(reports.map(m => m.simulations), [0, 32, 64, 96, 128]);
    assert.ok(reports.every(m => env.isLegalMove(m.row, m.col)));
    assert.equal(move.visits, 30);
    assert.equal(move.simulations, 128);
    assert.equal(env.legalCount(), 169);

    const late = await chooseMove(env, flat, { ...settings, timeLimitMs: 0 }, 1.5);
    assert.equal(late.simulations, 0);
    assert.ok(env.isLegalMove(late.row, late.col));
});

test("13x13 returns a winning move even when isolated cells put the window below -65", async () => {
    const cluster = Array.from({ length: 27 }, (_, i) => i);
    const spread = [40,45,50,55,60,65,70,75,80,85,90,95,100,105,110,115,120,125,130,135,140,145,150,155,160,165,156];
    const black = spread.flatMap((a, i) => [a, cluster[i]]);
    const white = cluster.flatMap((a, i) => [a, spread[i]]).concat(28);
    for (const actions of [black, white]) {
        const env = replayMoves(13, actions.map((a, i) => ({
            row: Math.floor(a / 13), col: a % 13, player: 1 + i % 2,
        })));
        const move = await chooseMove(env, () => assert.fail("Unexpected inference"), settings, 1.5);
        assert.ok(move.exact && env.isLegalMove(move.row, move.col));
        assert.equal(move.value, 1);
    }
});

test("13x13 white can only draw at A2, then both colors have independent cells", async () => {
    const actions = [
        84, 98, 70, 109, 59, 82, 86, 120, 48, 93, 75, 19, 149, 55, 113, 115, 53, 131, 37,
        34, 134, 63, 105, 125, 43, 140, 28, 167, 1, 26, 142, 23, 145, 78, 90, 8, 160, 151,
        17, 156, 12, 3, 165, 45, 123, 137, 101, 39, 67, 168, 31, 116, 51, 117, 66, 5, 162,
    ];
    const env = replayMoves(13, actions.map((i, ply) => ({
        row: Math.floor(i / 13), col: i % 13, player: 1 + ply % 2,
    })));
    const noNet = () => assert.fail("No inference needed in a solved position");
    const move = await chooseMove(env, noNet, settings, 1.5);
    assert.deepEqual(move, { row: 1, col: 0, value: 0, simulations: 0, visits: 0, exact: true });
    const loss = env.clone();
    loss.step({ row: 0, col: 10 });
    assert.equal(solveEndgame(loss, Infinity).value, 1);

    env.step(move);
    env.step({ row: 12, col: 2 });
    env.step({ row: 0, col: 10 });
    assert.equal(candidates(env).length, 0);
    assert.equal(settledValue(env), 0);
    const tail = await chooseMove(env, noNet, settings, 1.5);
    assert.ok(tail.exact && env.isLegalMove(tail.row, tail.col));
    while (!env.gameOver) env.step(env.legalMoves()[0]);
    assert.equal(env.winner, 0);
});
