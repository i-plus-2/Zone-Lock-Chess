// Replay both colors with the website rules. No inference, clocks or saved winners.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import rules from "../rules.js";

const size = Number(process.argv[2]);
const pairs = JSON.parse(readFileSync(0, "utf8"));

function replay(actions) {
    const moves = actions.map((a, ply) => {
        assert.ok(Number.isInteger(a) && a >= 0 && a < size * size);
        return { row: Math.floor(a / size), col: a % size, player: (ply % 2) + 1 };
    });
    const result = rules.replayMoves(size, moves);
    assert.ok(result.gameOver, "Incomplete game");
    return result.winner;
}

const scores = pairs.map(({ start, black, white }) =>
    [replay(start.concat(black)), replay(start.concat(white))]);
console.log(JSON.stringify(scores));
