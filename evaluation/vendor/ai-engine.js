import { GameResult, Player, bitCount, opponentOf } from "./chess-engine.js";

export const DEFAULT_MCTS_PARAMS = Object.freeze({
    objective: "outcome",
    timeLimit: 2.0,
    exploration: Math.sqrt(4.0),
    visitFractionThreshold: 0.8,
    rolloutTemperature: 1.3,
    rolloutCandidateLimit: 12,
    maxSearchSteps: 8,
    valueDeadzoneRatio: 0.01
});

export class RandomSource {
    constructor(seed = null) {
        if (seed === null || seed === undefined) {
            this.next = () => Math.random();
        } else {
            let state = Number(seed) >>> 0;
            this.next = () => {
                state = (state + 0x6D2B79F5) >>> 0;
                let value = state;
                value = Math.imul(value ^ (value >>> 15), value | 1);
                value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
                return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
            };
        }
    }

    randrange(length) {
        return Math.floor(this.next() * length);
    }

    choice(items) {
        return items[this.randrange(items.length)];
    }

    sample(items, count) {
        const copy = items.slice();
        for (let index = 0; index < count; index++) {
            const selected = index + this.randrange(copy.length - index);
            [copy[index], copy[selected]] = [copy[selected], copy[index]];
        }
        return copy.slice(0, count);
    }

    weightedChoice(items, weights) {
        const total = weights.reduce((sum, weight) => sum + weight, 0);
        let target = this.next() * total;
        for (let index = 0; index < items.length; index++) {
            target -= weights[index];
            if (target <= 0) return items[index];
        }
        return items[items.length - 1];
    }
}

function movesEqual(left, right) {
    return left && right && left.row === right.row && left.col === right.col;
}

export function rewardForPlayer(player, result) {
    if (result === GameResult.DRAW || result === GameResult.ONGOING) return 0;
    if (result === GameResult.BLACK_WIN) return player === Player.BLACK ? 1 : -1;
    return player === Player.WHITE ? 1 : -1;
}

export function validateObjective(objective) {
    if (!["outcome", "stone-difference"].includes(objective)) throw new Error("unknown objective");
}

// 固定为请求搜索的棋手视角；数子发生在规则引擎自动补齐之后。
export function terminalReward(env, player, objective = "outcome") {
    validateObjective(objective);
    if (!env.gameOver) throw new Error("terminal reward requires a finished game");
    if (objective === "outcome") return rewardForPlayer(player, env.result);
    return (player === Player.BLACK ? 1 : -1) * env.countStones().difference / env.cellCount || 0;
}

// 子数差截断估计：当前子数优势 + 双方合法落点数量差，再按棋盘格数归一化。
function estimateStoneDifference(env, player) {
    const difference = (player === Player.BLACK ? 1 : -1) * env.countStones().difference;
    return (difference + env.legalCount(player) - env.legalCount(opponentOf(player))) / env.cellCount;
}

export function evaluatePosition(env, player, deadzoneRatio = DEFAULT_MCTS_PARAMS.valueDeadzoneRatio) {
    const diff = env.legalCount(player) - env.legalCount(opponentOf(player));
    const totalCells = env.size * env.size;
    const deadzone = Math.max(1, Math.trunc(totalCells * deadzoneRatio));
    const advantage = Math.max(0, Math.abs(diff) - deadzone);
    if (advantage === 0) return 0;
    const normalized = advantage / Math.max(1, totalCells - deadzone);
    const value = normalized * normalized;
    return diff > 0 ? value : -value;
}

class MCTSNode {
    constructor(env, parent = null, move = null, depth = 0) {
        this.env = env;
        this.parent = parent;
        this.move = move;
        this.visits = 0;
        this.wins = 0;
        this.depth = depth;
        this.children = [];
        this.untriedMoves = env.result === GameResult.ONGOING ? env.legalMoves() : [];
        this.signature = env.signature();
    }

    isFullyExpanded() {
        return this.untriedMoves.length === 0;
    }

    findChildByMove(move) {
        return this.children.find(child => movesEqual(child.move, move)) || null;
    }

    matchesEnv(env) {
        return this.signature === env.signature();
    }

    bestUcbChild(exploration, maximizing) {
        if (this.children.length === 0) throw new Error("node has no children");
        const parentVisits = Math.max(1, this.visits);
        let best = null;
        let bestScore = -Infinity;
        for (const child of this.children) {
            let score;
            if (child.visits === 0) {
                score = Infinity;
            } else {
                let exploitation = child.wins / child.visits;
                if (!maximizing) exploitation = -exploitation;
                score = exploitation
                    + exploration * Math.sqrt(Math.log(parentVisits) / child.visits);
            }
            if (score > bestScore) {
                bestScore = score;
                best = child;
            }
        }
        return best;
    }

    robustBestChild(maximizing, visitFractionThreshold) {
        if (this.children.length === 0) return null;
        const maxVisits = Math.max(...this.children.map(child => child.visits));
        const minVisits = Math.max(1, Math.ceil(maxVisits * visitFractionThreshold));
        let candidates = this.children.filter(child => child.visits >= minVisits);
        if (candidates.length === 0) candidates = this.children;
        let best = null;
        let bestAverage = -Infinity;
        let bestVisits = -1;
        for (const child of candidates) {
            const rawAverage = child.visits === 0
                ? (maximizing ? -Infinity : Infinity)
                : child.wins / child.visits;
            const average = maximizing ? rawAverage : -rawAverage;
            if (average > bestAverage || (average === bestAverage && child.visits > bestVisits)) {
                bestAverage = average;
                bestVisits = child.visits;
                best = child;
            }
        }
        return best;
    }
}

export class MCTSAgent {
    constructor(player, params = {}, rng = null) {
        this.player = player;
        this.params = { ...DEFAULT_MCTS_PARAMS, ...params };
        validateObjective(this.params.objective);
        if (!Number.isFinite(this.params.timeLimit) || this.params.timeLimit <= 0
            || !Number.isSafeInteger(this.params.maxSearchSteps) || this.params.maxSearchSteps <= 0) {
            throw new Error("timeLimit must be positive and maxSearchSteps must be a positive integer");
        }
        if (this.params.simulations !== undefined
            && (!Number.isInteger(this.params.simulations) || this.params.simulations <= 0)) {
            throw new Error("simulations must be a positive integer");
        }
        this.rng = rng || new RandomSource();
        this.root = null;
    }

    chooseMove(env) {
        if (env.gameOver || env.currentPlayer !== this.player) throw new Error("not this AI's turn");
        const reusedTree = this.ensureRoot(env);
        const legalMoves = env.legalMoves(env.currentPlayer);
        if (legalMoves.length === 0) throw new Error("no legal moves");
        const start = performance.now();
        let roundSimulations = 0;
        const evaluations = { terminalEvaluations: 0, truncatedEvaluations: 0 };

        if (legalMoves.length === 1) {
            const move = legalMoves[0];
            const child = this.root.findChildByMove(move);
            return {
                move,
                roundSimulations: 0,
                ...evaluations,
                treeSimulations: this.root.visits,
                recommendedBranchSimulations: child ? child.visits : 0,
                elapsedSeconds: (performance.now() - start) / 1000,
                reusedTree
            };
        }

        const safetySeconds = Math.min(0.02, this.params.timeLimit * 0.2);
        const searchMilliseconds = Math.max(1, (this.params.timeLimit - safetySeconds) * 1000);
        const deadline = start + searchMilliseconds;
        while (this.params.simulations === undefined ? performance.now() < deadline
            : roundSimulations < this.params.simulations) {
            let node = this.select(this.root);
            node = this.expand(node);
            const reward = this.rollout(node.env, node.depth, evaluations);
            this.backpropagate(node, reward);
            roundSimulations++;
        }

        const maximizingRoot = env.currentPlayer === this.player;
        const bestChild = this.root.robustBestChild(
            maximizingRoot,
            this.params.visitFractionThreshold
        );
        const move = bestChild && bestChild.move ? bestChild.move : this.rng.choice(legalMoves);
        return {
            move,
            roundSimulations,
            ...evaluations,
            treeSimulations: this.root.visits,
            recommendedBranchSimulations: bestChild ? bestChild.visits : 0,
            elapsedSeconds: (performance.now() - start) / 1000,
            reusedTree
        };
    }

    applyMove(envAfterMove, move) {
        if (!this.root) {
            this.root = new MCTSNode(envAfterMove.clone());
            return false;
        }
        const child = this.root.findChildByMove(move);
        if (child && child.matchesEnv(envAfterMove)) {
            child.parent = null;
            this.rebaseDepths(child, 0);
            this.root = child;
            return true;
        }
        this.root = new MCTSNode(envAfterMove.clone());
        return false;
    }

    ensureRoot(env) {
        if (this.root && this.root.matchesEnv(env)) {
            this.rebaseDepths(this.root, 0);
            return true;
        }
        this.root = new MCTSNode(env.clone());
        return false;
    }

    rebaseDepths(node, depth) {
        node.depth = depth;
        for (const child of node.children) this.rebaseDepths(child, depth + 1);
    }

    select(node) {
        while (
            node.env.result === GameResult.ONGOING
            && node.depth < this.params.maxSearchSteps
            && node.isFullyExpanded()
            && node.children.length > 0
        ) {
            node = node.bestUcbChild(
                this.params.exploration,
                node.env.currentPlayer === this.player
            );
        }
        return node;
    }

    expand(node) {
        if (
            node.env.result !== GameResult.ONGOING
            || node.depth >= this.params.maxSearchSteps
            || node.untriedMoves.length === 0
        ) return node;

        const index = this.rng.randrange(node.untriedMoves.length);
        const [move] = node.untriedMoves.splice(index, 1);
        const childEnv = node.env.clone();
        childEnv.step(move);
        const child = new MCTSNode(childEnv, node, move, node.depth + 1);
        node.children.push(child);
        return child;
    }

    rollout(env, usedSteps = 0, evaluations = null) {
        const rolloutEnv = env.clone();
        let steps = usedSteps;
        while (
            rolloutEnv.result === GameResult.ONGOING
            && steps < this.params.maxSearchSteps
        ) {
            const legalMoves = rolloutEnv.legalMoves(rolloutEnv.currentPlayer);
            if (legalMoves.length === 0) break;
            rolloutEnv.step(this.rolloutPolicyMove(rolloutEnv, legalMoves));
            steps++;
        }
        if (rolloutEnv.result !== GameResult.ONGOING) {
            if (evaluations) evaluations.terminalEvaluations++;
            return terminalReward(rolloutEnv, this.player, this.params.objective);
        }
        if (evaluations) evaluations.truncatedEvaluations++;
        if (this.params.objective === "stone-difference") return estimateStoneDifference(rolloutEnv, this.player);
        return evaluatePosition(rolloutEnv, this.player, this.params.valueDeadzoneRatio);
    }

    rolloutPolicyMove(env, legalMoves) {
        if (legalMoves.length === 1) return legalMoves[0];
        const opponentLegalMask = env.legalMask(opponentOf(env.currentPlayer));
        const candidates = legalMoves.length > this.params.rolloutCandidateLimit
            ? this.rng.sample(legalMoves, this.params.rolloutCandidateLimit)
            : legalMoves;
        const scored = candidates.map(move => {
            const moveBit = env.bitAt(move.row, move.col);
            const neighborMask = env.neighborMask(moveBit);
            const opponentLoss = bitCount(opponentLegalMask & (moveBit | neighborMask));
            const ownFutureMoves = legalMoves.length - 1;
            const opponentFutureMoves = bitCount(opponentLegalMask) - opponentLoss;
            return { move, score: ownFutureMoves - opponentFutureMoves };
        });
        const maxScore = Math.max(...scored.map(item => item.score));
        const weights = scored.map(item =>
            Math.exp((item.score - maxScore) / this.params.rolloutTemperature)
        );
        return this.rng.weightedChoice(scored.map(item => item.move), weights);
    }

    backpropagate(node, reward) {
        while (node) {
            node.visits++;
            node.wins += reward;
            node = node.parent;
        }
    }
}

// 网页与实验共用策略；以下评分公式沿用原 script.js，试算只修改副本。
const WEIGHTS = { mobility: 2.0, center: 0.8, group: 0.5, edge: 0.6 };
const NEIGHBORS = [[-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 1], [1, -1], [1, 0], [1, 1]];

function centerScore(size, row, col) {
    const center = (size - 1) / 2;
    return 2 * center - Math.abs(row - center) - Math.abs(col - center);
}

function groupScore(board, row, col, player) {
    return NEIGHBORS.filter(([dr, dc]) => board[row + dr]?.[col + dc] === player).length;
}

export function evaluateGreedyMove(env, move, player = env.currentPlayer) {
    const trial = env.clone();
    trial.step(move);
    const mobility = trial.legalCount(player) - trial.legalCount(opponentOf(player));
    return WEIGHTS.mobility * mobility + WEIGHTS.center * centerScore(env.size, move.row, move.col)
        + WEIGHTS.group * groupScore(env.observation(false), move.row, move.col, player);
}

export function evaluateBoard(env, player, objective = "outcome") {
    if (env.gameOver) return 10000 * terminalReward(env, player, objective);
    if (objective === "stone-difference") return 10000 * estimateStoneDifference(env, player);
    const myMoves = env.legalCount(player);
    const opponentMoves = env.legalCount(opponentOf(player));
    if (myMoves === 0) return -10000;
    if (opponentMoves === 0) return 10000;
    const board = env.observation(false);
    let center = 0;
    let group = 0;
    let edge = 0;
    for (let row = 0; row < env.size; row++) {
        for (let col = 0; col < env.size; col++) {
            const cell = board[row][col];
            if (!cell) continue;
            const sign = cell === player ? 1 : -1;
            center += sign * centerScore(env.size, row, col);
            group += sign * groupScore(board, row, col, cell) / 2;
            if (row === 0 || row === env.size - 1 || col === 0 || col === env.size - 1) {
                edge += sign * (1 + ((row === 0 || row === env.size - 1) && (col === 0 || col === env.size - 1) ? 2 : 0));
            }
        }
    }
    return WEIGHTS.mobility * (myMoves - opponentMoves)
        + WEIGHTS.center * center + WEIGHTS.group * group - WEIGHTS.edge * edge;
}

function minimax(env, depth, alpha, beta, player, stats, objective) {
    stats.nodes++;
    if (env.gameOver || depth === 0) {
        if (env.gameOver) stats.terminalLeaves++;
        else stats.heuristicLeaves++;
        return evaluateBoard(env, player, objective);
    }
    const maximizing = env.currentPlayer === player;
    let best = maximizing ? -Infinity : Infinity;
    for (const move of env.legalMoves()) {
        const trial = env.clone();
        trial.step(move);
        const score = minimax(trial, depth - 1, alpha, beta, player, stats, objective);
        best = maximizing ? Math.max(best, score) : Math.min(best, score);
        if (maximizing) alpha = Math.max(alpha, best);
        else beta = Math.min(beta, best);
        if (beta <= alpha) { stats.cutoffs++; break; }
    }
    return best;
}

// 与选棋共用同一搜索；默认深度足以覆盖终局，value 按当前行动方归一化。
export function analyzeMinimax(env, { depth = env.cellCount, objective = "outcome" } = {}) {
    validateObjective(objective);
    if (!Number.isInteger(depth) || depth < 1) throw new Error("depth must be a positive integer");
    const player = env.currentPlayer;
    const stats = { nodes: 1, terminalLeaves: 0, heuristicLeaves: 0, cutoffs: 0 };
    const moveValues = [];
    const bestMoves = [];
    let score = -Infinity;
    if (env.gameOver) {
        score = evaluateBoard(env, player, objective);
        stats.terminalLeaves++;
    } else {
        for (const move of env.legalMoves()) {
            const trial = env.clone();
            trial.step(move);
            // 每个根候选使用完整窗口，保留每一步在该深度下的搜索分数。
            const candidateScore = minimax(trial, depth - 1, -Infinity, Infinity, player, stats, objective);
            moveValues.push({ move, score: candidateScore });
            if (candidateScore > score) {
                score = candidateScore;
                bestMoves.length = 0;
            }
            if (candidateScore === score) bestMoves.push(move);
        }
    }
    const exact = stats.heuristicLeaves === 0;
    return { player, depth, exact, score, value: exact ? score / 10000 : null, bestMoves,
        moveValues: moveValues.map(item => ({ ...item, value: exact ? item.score / 10000 : null })), ...stats };
}

// 所有策略统一 chooseMove(env) -> { move, ...可选搜索统计 }。
export function createAgent(type, player, params = {}, rng = new RandomSource()) {
    if (["master", "mcts"].includes(type)) return new MCTSAgent(player, params, rng);
    const random = ["easy", "random"].includes(type);
    const greedy = ["medium", "greedy"].includes(type);
    const search = ["hard", "expert", "minimax"].includes(type);
    if (!random && !greedy && !search) throw new Error(`unknown AI: ${type}`);
    const depth = params.depth ?? (type === "expert" ? 3 : 2);
    const objective = params.objective ?? "outcome";
    validateObjective(objective);
    if (!Number.isInteger(depth) || depth < 1) throw new Error("depth must be a positive integer");
    return {
        chooseMove(env) {
            if (env.gameOver || env.currentPlayer !== player) throw new Error("not this AI's turn");
            const legal = env.legalMoves();
            if (random) return { move: legal.length === 1 ? legal[0] : rng.choice(legal) };
            if (search) return { move: analyzeMinimax(env, { depth, objective }).bestMoves[0] };
            let bestMove = legal[0];
            let bestScore = -Infinity;
            for (const move of legal) {
                const score = evaluateGreedyMove(env, move, player);
                if (score > bestScore) {
                    bestMove = move;
                    bestScore = score;
                }
            }
            return { move: bestMove };
        }
    };
}
