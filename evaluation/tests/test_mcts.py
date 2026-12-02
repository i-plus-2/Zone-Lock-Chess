import copy
import json
import unittest
import numpy as np
from alphazero.game import ROOT, Rules, mask
from alphazero.runtime import sha
from alphazero.train import load_config
from evaluation.az001 import openings,play_match,verify_records
from evaluation.mcts import MCTSBackend,rollout_depth

class UniformEvaluator:
    def __call__(self,states):
        policies=[mask(s).astype(np.float32)/len(s['legal']) for s in states]
        return np.stack(policies),np.zeros(len(states))

class MCTSTests(unittest.TestCase):
    def test_original_source_and_input_validation(self):
        p=ROOT/'evaluation/vendor'
        meta=json.loads((p/'provenance.json').read_text())
        self.assertEqual(meta['sha256'],sha(p/'ai-engine.js'))
        self.assertEqual(rollout_depth('full'),'full');self.assertEqual(rollout_depth('8'),8)
        for kwargs in [dict(simulations=0),dict(objective='unknown'),dict(depth=0),
                       dict(rollout_temperature=0),dict(rollout_candidates=0),dict(visit_threshold=2)]:
            with self.assertRaises(ValueError):MCTSBackend(**kwargs)

    def test_seed_budget_terminal_rollouts_and_forced_move(self):
        with Rules() as rules,MCTSBackend(simulations=16) as mcts:
            s=rules.new(7,2)[0];original=copy.deepcopy(s)
            a=mcts.choose([s],[123])[0];b=mcts.choose([s],[123])[0]
            self.assertEqual(a['move'],b['move']);self.assertEqual(s,original)
            self.assertIn(a['action'],s['legal'])
            self.assertEqual(a['roundSimulations'],16);self.assertEqual(a['treeSimulations'],16)
            self.assertEqual(a['terminalEvaluations'],16);self.assertEqual(a['truncatedEvaluations'],0)
            self.assertFalse(a['reusedTree'])
            # Search reachable small-board states for the original engine's forced-move shortcut.
            frontier=rules.new(3,2);seen=set();forced=None
            while frontier and forced is None:
                current=frontier.pop();key=(current['black'],current['white'],current['side'])
                if key in seen or current['result']!='ongoing':continue
                seen.add(key)
                if len(current['legal'])==1:forced=current;break
                frontier.extend(rules.steps([current]*len(current['legal']),current['legal']))
            self.assertIsNotNone(forced)
            info=mcts.choose([forced],[8])[0]
            self.assertTrue(info['forcedMove']);self.assertEqual(info['roundSimulations'],0)
            self.assertEqual(info['action'],forced['legal'][0])
        with Rules() as rules,MCTSBackend(simulations=4,depth=1,objective='stone-difference') as shallow:
            info=shallow.choose(rules.new(7,2),[2])[0]
            self.assertEqual(info['truncatedEvaluations'],4)

    def test_match_routing_asymmetric_budgets_and_verification(self):
        c=load_config();c['simulations']=4
        with Rules() as rules,MCTSBackend(simulations=7) as mcts:
            starts=openings(rules,3,2,2,74);timing={}
            ev={'candidate':UniformEvaluator(),'mcts':mcts}
            a=play_match(rules,ev,c,starts,'mcts',77,4,timings=timing)
            b=play_match(rules,ev,c,starts,'mcts',77,1)
            self.assertEqual([(r['moves'],r['candidate_score']) for r in a],
                             [(r['moves'],r['candidate_score']) for r in b])
            self.assertEqual(verify_records(rules,a,3,2,4,7),4)
            self.assertEqual(set(timing),{'candidate','mcts'})
            self.assertGreater(timing['mcts']['engine_seconds'],0)
            for row in a:
                for d in row['decisions']:
                    if d['actor']=='mcts':self.assertEqual(d['simulations'],0 if d['mcts']['forced_move'] else 7)
                    else:self.assertEqual(d['simulations'],4)
            with self.assertRaises(AssertionError):verify_records(rules,a,3,2,4,8)

if __name__=='__main__':unittest.main()
