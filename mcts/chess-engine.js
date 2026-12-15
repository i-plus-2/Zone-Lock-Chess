import { IsolationChessEnv as ResearchEnv, replayMoves as replay } from "../alphazero/vendor/chess-engine.mjs";

export { GameResult, Player, bitCount, opponentOf } from "../alphazero/vendor/chess-engine.mjs";

const RULES = { threshold: 2 };

export class IsolationChessEnv extends ResearchEnv {
    constructor(size = 9) {
        super(size, RULES);
    }
}

export function replayMoves(size, moves) {
    return replay(size, moves, RULES);
}
