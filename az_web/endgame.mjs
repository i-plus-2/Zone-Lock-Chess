import { bitCount } from "../mcts/chess-engine.js";

// A move only changes the opponent's legal mask inside its closed cross.
function targets(env, bit, opponent) {
    return (bit | env.neighborMask(bit)) & opponent;
}

function activeMasks(env) {
    const us = env.legalMask();
    const them = env.legalMask(3 - env.currentPlayer);
    return [targets(env, us, them), targets(env, them, us)];
}

// Keep equal sets. A strict subset has at most two points because two
// different crosses intersect in at most two places.
export function candidates(env) {
    const [them, us] = activeMasks(env);
    const moves = [];
    let multiple = 0n;
    const larger = [];
    for (let bits = us; bits; bits &= bits - 1n) {
        const bit = bits & -bits;
        const hits = targets(env, bit, them);
        const count = bitCount(hits);
        if (count >= 2) multiple |= hits;
        if (count >= 3) larger.push(hits);
        const action = env.bitIndex(bit);
        moves.push({ move: { row: Math.floor(action / env.size), col: action % env.size }, hits, count });
    }
    return moves.filter(({ hits, count }) => {
        if (count === 1) return !(hits & multiple);
        return count > 2 || !larger.some(other => (hits & other) === hits);
    }).map(entry => entry.move);
}

// If neither side can still block a cell, all legal cells are guaranteed.
export function settledValue(env) {
    const black = bitCount(env.black | env.legalMask(1));
    const white = bitCount(env.white | env.legalMask(2));
    return Math.sign(black - white - env.threshold) * (env.currentPlayer === 1 ? 1 : -1);
}

function count(x) {
    x -= (x >>> 1) & 0x55555555;
    x = (x & 0x33333333) + ((x >>> 2) & 0x33333333);
    return ((x + (x >>> 4) & 0x0f0f0f0f) * 0x01010101) >>> 24;
}

function cells(mask) {
    const bits = [];
    for (; mask; mask &= mask - 1n) bits.push(mask & -mask);
    return bits;
}

// Exact win/draw/loss search on the remaining bipartite graph. Isolated
// cells are already accounted for in the initial balance. Only use a
// completed proof; on timeout the caller retains the neural search.
export function solveEndgame(env, deadline) {
    const [them, us] = activeMasks(env);
    if (!us || bitCount(us) > 32 || bitCount(them) > 32) return null;
    const left = cells(us), right = cells(them);
    const edges = [new Int32Array(left.length), new Int32Array(right.length)];
    for (let i = 0; i < left.length; i++) {
        const hits = targets(env, left[i], them);
        for (let j = 0; j < right.length; j++) {
            if (!(hits & right[j])) continue;
            edges[0][i] |= 1 << j;
            edges[1][j] |= 1 << i;
        }
    }

    const draw = (env.currentPlayer === 1 ? env.threshold : 1 - env.threshold)
        - env.legalCount() + env.legalCount(3 - env.currentPlayer);
    const index = bit => 31 - Math.clz32(bit & -bit);
    const full = n => -1 >>> (32 - n);
    // Remember bounds as well as exact scores. The two masks and turn must
    // match on every hit. A collision only evicts an older entry.
    const slots = 1 << 16;
    const keys = new Int32Array(2 * slots);
    const bounds = new Int8Array(2 * slots);
    const timeout = Symbol();
    let nodes = 0, choice;
    function search(side, own, opp, alpha, beta, root = false) {
        if (!own) return 0;
        if ((++nodes & 255) === 0 && performance.now() >= deadline) throw timeout;
        // A move blocks at least one target and spends one of our own.
        if (!root && count(opp) <= alpha) return count(opp);
        if (!root && 2 - count(own) >= beta) return 2 - count(own);
        const hash = Math.imul(own, 0x9e3779b1) ^ Math.imul(opp, 0x85ebca6b);
        const slot = (((hash ^ (hash >>> 16)) & (slots / 2 - 1)) * 2 + side) * 2;
        let lo = -65, hi = 65;
        if (keys[slot] === own && keys[slot + 1] === opp) {
            lo = bounds[slot];
            hi = bounds[slot + 1];
            if (lo === hi || lo >= beta) return lo;
            if (hi <= alpha) return hi;
            alpha = Math.max(alpha, lo);
            beta = Math.min(beta, hi);
        }
        const start = alpha;
        // Isolated cells can put the root window below -65. Always try a move.
        let best = -Infinity;
        const moves = [0, 0, 0, 0, 0, 0];
        for (let m = own; m; m &= m - 1) {
            const degree = count(edges[side][index(m)] & opp);
            moves[degree] |= m & -m;
        }
        for (let k = 5; k > 0 && best < beta; k--) {
            for (let m = moves[k]; m; m &= m - 1) {
                const i = index(m);
                const hits = edges[side][i] & opp;
                if (k <= 2) {
                    let peers = own;
                    for (let t = hits; t; t &= t - 1) peers &= edges[1 - side][index(t)];
                    if (index(peers) !== i || (peers & ~(moves[1] | moves[k]))) continue;
                }
                const next = opp ^ hits;
                let remaining = 0;
                for (let t = next; t; t &= t - 1) remaining |= edges[1 - side][index(t)];
                const value = k - search(1 - side, next, own & remaining, k - beta, k - alpha);
                if (value > best) {
                    best = value;
                    if (root) choice = i;
                    if (value >= beta) break;
                    alpha = Math.max(alpha, value);
                }
            }
        }
        keys[slot] = own;
        keys[slot + 1] = opp;
        bounds[slot] = best > start ? best : lo;
        bounds[slot + 1] = best < beta ? best : hi;
        return best;
    }

    try {
        const score = search(0, full(left.length), full(right.length), draw - 1, draw + 1, true);
        const action = env.bitIndex(left[choice]);
        return { row: Math.floor(action / env.size), col: action % env.size, value: Math.sign(score - draw) };
    } catch (error) {
        if (error !== timeout) throw error;
        return null;
    }
}
