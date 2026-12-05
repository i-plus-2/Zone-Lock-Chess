import readline from 'node:readline';
import { IsolationChessEnv } from './vendor/chess-engine.mjs';

function snapshot(e) {
  return { n: e.size, k: e.threshold, side: e.side, result: e.result,
    black: e.black.toString(), white: e.white.toString(), dead: e.dead.toString(),
    adjBlack: e.adjBlack.toString(), adjWhite: e.adjWhite.toString(),
    legal: e.gameOver ? [] : e.legalMoves().map(m => m.row * e.size + m.col),
    difference: e.countStones().difference, winner: e.winner };
}
function restore(s) {
  const e = new IsolationChessEnv(s.n, { threshold: s.k });
  for (const key of ['black','white','dead','adjBlack','adjWhite']) e[key] = BigInt(s[key]);
  e.side = s.side; e.result = s.result;
  return e;
}
const lines = readline.createInterface({input: process.stdin, crlfDelay: Infinity});
for await (const line of lines) {
  try {
    const request = JSON.parse(line);
    const result = request.map(r => {
      if (r.op === 'new') return snapshot(new IsolationChessEnv(r.n, {threshold:r.k}));
      const e = restore(r.state);
      if (r.op === 'step') e.step({row:Math.floor(r.action / e.size), col:r.action % e.size});
      else if (r.op === 'normalize') e.updateResult();
      else throw new Error('unknown operation');
      return snapshot(e);
    });
    process.stdout.write(JSON.stringify({result}) + '\n');
  } catch (error) { process.stdout.write(JSON.stringify({error:String(error)}) + '\n'); }
}
