import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np
from alphazero.game import Rules, mask
from alphazero.search import Node, search
from alphazero.train import load_config
from evaluation.az001 import (openings,play_match,saved_games,stats,verify_records,
                              actor_for,result_score,max_visit_action)

class FakeEvaluator:
    def __init__(self,reverse=False):self.reverse=reverse;self.calls=0
    def __call__(self,states):
        self.calls+=1;policies=[]
        for s in states:
            weights=np.arange(1,s['n']**2+1,dtype=np.float32)
            if self.reverse:weights=weights[::-1]
            weights=weights*mask(s);policies.append(weights/weights.sum())
        return np.stack(policies),np.zeros(len(states))

class EvaluationTests(unittest.TestCase):
    def test_actor_and_result_perspectives(self):
        self.assertEqual(actor_for(1,1,'initial'),'candidate')
        self.assertEqual(actor_for(1,2,'initial'),'initial')
        self.assertEqual(actor_for(2,1,'random'),'random')
        self.assertEqual(actor_for(2,2,'random'),'candidate')
        self.assertEqual([result_score(w,2) for w in (0,1,2)],[.5,0.,1.])

    def test_budget_and_deterministic_tie(self):
        root=Node(None);root.visits=4
        root.children={3:Node(None),1:Node(None)}
        for child in root.children.values():child.visits=2
        self.assertEqual(max_visit_action(root,4),1)
        root.children[1].prior = 0.25
        root.children[3].prior = 0.75
        self.assertEqual(max_visit_action(root,4,'prior'),3)
        with self.assertRaises(AssertionError):max_visit_action(root,5)

    def test_resume_distinguishes_partial_tail_from_corrupt_complete_line(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'games.jsonl'
            complete = b'{"pair": 0}\r\n'
            tail = b'{"pair":'
            path.write_bytes(complete + tail)
            self.assertEqual(saved_games(path), ([{'pair': 0}], len(complete), tail))

            valid_tail = b'{"pair": 1}'
            path.write_bytes(complete + valid_tail)
            self.assertEqual(saved_games(path),
                             ([{'pair': 0}, {'pair': 1}], len(complete + valid_tail), valid_tail))

            path.write_bytes(complete + tail + b'\n')
            with self.assertRaises(json.JSONDecodeError):
                saved_games(path)

    def test_resume_skips_saved_game_and_checks_neural_budgets(self):
        config = dict(load_config(), simulations=4, opponent_simulations=7,
                      candidate_tie_break='prior')
        evaluators = {'candidate': FakeEvaluator(), 'initial': FakeEvaluator(True)}
        with Rules() as rules:
            starts = openings(rules,3,2,2,31)
            rows = play_match(rules,evaluators,config,starts,'initial',77,4)
            rest = play_match(rules,evaluators,config,starts,'initial',77,4,skip_keys={(0,1)})
            self.assertEqual(rest, rows[1:])
            self.assertEqual(verify_records(rules,rows,3,2,4,opponent_simulations=7),4)

    def test_paired_statistics(self):
        rows=[dict(pair=i//2,candidate_side=i%2+1,candidate_score=s,
                   opening=[0,8],moves=[0,8,i],difference=0)
              for i,s in enumerate([1.,.5,.5,0.])]
        s=stats(rows)
        self.assertEqual(s['overall']['score_rate'],.5)
        self.assertEqual(s['overall']['wins'],1)
        self.assertEqual(s['as_black']['score_rate'],.75)
        self.assertEqual(s['as_white']['score_rate'],.25)
        self.assertEqual(s,stats(rows))
        with self.assertRaises(ValueError):stats(rows[:-1])
        with self.assertRaises(ValueError):stats(rows+[rows[0]])
        for row in rows:row['candidate_score']=1.
        s=stats(rows)
        self.assertEqual(s['paired_score_bootstrap_95'],[1.,1.])
        self.assertLess(s['paired_score_hoeffding_95'][0],1.)

    def test_seeded_openings_and_color_pairs(self):
        with Rules() as rules:
            a=openings(rules,7,2,8,123);b=openings(rules,7,2,8,123)
            self.assertEqual(a,b)
            self.assertTrue(all(len(x['moves'])==2 and x['state']['side']==1 for x in a))
            self.assertGreater(len({tuple(x['moves']) for x in a}),1)

    def test_matches_noise_budget_routing_replay_and_reproducibility(self):
        c=load_config();c['simulations']=4
        with Rules() as rules:
            starts=openings(rules,3,2,3,31)
            for opponent in ('random','initial'):
                evaluators={'candidate':FakeEvaluator(),'initial':FakeEvaluator(True)}
                with patch('evaluation.az001.search',wraps=search) as spy:
                    a=play_match(rules,evaluators,c,starts,opponent,77,4)
                    self.assertTrue(spy.call_args_list)
                    self.assertTrue(all(call.kwargs['noise'] is False for call in spy.call_args_list))
                b=play_match(rules,evaluators,c,starts,opponent,77,1)
                self.assertEqual(a,b) # Per-game RNG does not depend on scheduling.
                self.assertEqual(len(a),6)
                self.assertEqual(verify_records(rules,a,3,2,4),6)
                self.assertEqual(stats(a)['pairs'],3)
                if opponent=='initial':self.assertGreater(evaluators['initial'].calls,0)
                else:self.assertEqual(evaluators['initial'].calls,0)
                for p in range(3):
                    pair=[r for r in a if r['pair']==p]
                    self.assertEqual({r['candidate_side'] for r in pair},{1,2})
                    self.assertEqual(pair[0]['opening'],pair[1]['opening'])
                damaged=copy.deepcopy(a);damaged[0]['candidate_score']=7
                with self.assertRaises(AssertionError):verify_records(rules,damaged,3,2,4)

if __name__=='__main__':unittest.main()
