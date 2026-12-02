import readline from 'node:readline';
import { IsolationChessEnv } from './vendor/chess-engine.js';
import { MCTSAgent, RandomSource } from './vendor/ai-engine.js';

function choose(request) {
  const s = request.state;
  const env = new IsolationChessEnv(s.n, {threshold:s.k});
  for (const key of ['black','white','dead','adjBlack','adjWhite']) env[key]=BigInt(s[key]);
  env.side=s.side;env.result=s.result;
  const before=env.signature();
  const params={...request.params};
  if (params.maxSearchSteps==='full') params.maxSearchSteps=env.cellCount;
  if (!Number.isInteger(request.seed) || request.seed<0 || request.seed>0xffffffff) throw new Error('invalid seed');
  const legal=env.legalMoves();
  const agent=new MCTSAgent(env.side,params,new RandomSource(request.seed));
  const info=agent.chooseMove(env);
  if (before!==env.signature()) throw new Error('MCTS mutated input state');
  if (info.reusedTree) throw new Error('evaluation unexpectedly reused tree');
  if (info.roundSimulations!==(legal.length===1 ? 0 : params.simulations)) throw new Error('MCTS simulation budget mismatch');
  if (info.terminalEvaluations+info.truncatedEvaluations!==info.roundSimulations) throw new Error('missing rollout counts');
  if (params.maxSearchSteps>=env.cellCount && info.truncatedEvaluations!==0) throw new Error('full rollout was truncated');
  return {action:info.move.row*env.size+info.move.col,...info,forcedMove:legal.length===1,seed:request.seed};
}
const lines=readline.createInterface({input:process.stdin,crlfDelay:Infinity});
for await (const line of lines) {
  try { process.stdout.write(JSON.stringify({result:JSON.parse(line).map(choose)})+'\n'); }
  catch (e) { process.stdout.write(JSON.stringify({error:String(e)})+'\n'); }
}
