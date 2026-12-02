import hashlib
import json
import unittest
import numpy as np
import torch
from alphazero.game import ROOT, Rules, encode, mask, symmetry, terminal_value
from alphazero.model import PolicyValueNet, masked_log_policy
from alphazero.search import Node, backup, search, play_games
from alphazero.train import load_config, validate

def cells(s):
    return [1 if int(s['black'])>>i&1 else 2 if int(s['white'])>>i&1 else 0 for i in range(s['n']**2)]

def legal_reference(board,n,side):
    out=[]
    for i,v in enumerate(board):
        r,c=divmod(i,n)
        neighbors=[rr*n+cc for rr,cc in ((r-1,c),(r+1,c),(r,c-1),(r,c+1)) if 0<=rr<n and 0<=cc<n]
        if v==0 and all(board[j]!=3-side for j in neighbors):out.append(i)
    return out

def reference_step(board,n,side,a,k=2):
    board=board.copy();board[a]=side
    b,w=legal_reference(board,n,1),legal_reference(board,n,2)
    if b and w:return board,0,'ongoing'
    for i in b:board[i]=1
    for i in w:board[i]=2
    d=board.count(1)-board.count(2)
    return board,d,'black_win' if d>k else 'white_win' if d<k else 'draw'

class RulesTests(unittest.TestCase):
    def test_vendor_is_unchanged(self):
        meta=json.loads((ROOT/'alphazero/vendor/provenance.json').read_text())
        self.assertEqual(meta['sha256'],hashlib.sha256((ROOT/'alphazero/vendor/chess-engine.mjs').read_bytes()).hexdigest())

    def test_all_reachable_3x3(self):
        with Rules() as rules:
            frontier=rules.new(3,2);seen=set();edges=0
            while frontier:
                requests=[];expected=[]
                for s in frontier:
                    key=(s['black'],s['white'],s['side'],s['result'])
                    if key in seen:continue
                    seen.add(key)
                    if s['result']!='ongoing':continue
                    board=cells(s)
                    self.assertEqual(s['legal'],legal_reference(board,3,s['side']))
                    for a in s['legal']:
                        requests.append(dict(op='step',state=s,action=a))
                        expected.append((*reference_step(board,3,s['side'],a),3-s['side']))
                frontier=rules.call(requests);edges+=len(frontier)
                for s,(board,d,result,side) in zip(frontier,expected):
                    self.assertEqual(cells(s),board);self.assertEqual(s['result'],result)
                    self.assertEqual(s['side'],side)
                    if result!='ongoing':
                        self.assertEqual(s['difference'],d);self.assertEqual(s['legal'],[])
            self.assertGreater(len(seen),100)
            print(f'3x3 exhaustive: {len(seen)} states, {edges} transitions',flush=True)

    def test_random_odd_sizes_masks_termination_and_k_boundaries(self):
        rng=np.random.default_rng(19);observed=set()
        with Rules() as rules:
            for n in (7,9,11):
                for _ in range(12):
                    s=rules.new(n,2)[0];moves=0
                    while s['result']=='ongoing':
                        board=cells(s);side=s['side']
                        self.assertEqual(s['legal'],legal_reference(board,n,side))
                        self.assertTrue(legal_reference(board,n,3-side))
                        x=encode(s)
                        np.testing.assert_array_equal(x[4].reshape(-1),mask(s))
                        self.assertTrue((x[5]==(side==1)).all())
                        a=int(rng.choice(s['legal']))
                        expected,d,result=reference_step(board,n,side,a)
                        s=rules.steps([s],[a])[0];moves+=1
                        self.assertEqual(cells(s),expected);self.assertEqual(s['result'],result)
                        self.assertEqual(s['side'],3-side)
                    self.assertLessEqual(moves,n*n)
                    d=s['difference'];observed.add(np.sign(d-2))
                    self.assertEqual(terminal_value(s,1),float(np.sign(d-2)))
                    self.assertEqual(terminal_value(s,2),-float(np.sign(d-2)))
                    with self.assertRaises(ValueError):rules.steps([s],[0])
            self.assertEqual(observed,{-1,0,1})

    def test_no_wrap_illegal_and_exact_threshold(self):
        with Rules() as rules:
            s=rules.new(7,2)[0];s=rules.steps([s],[6])[0]
            self.assertIn(7,s['legal']);self.assertNotIn(5,s['legal']);self.assertNotIn(13,s['legal'])
            for a in (-1,49,6,5):
                with self.assertRaises(ValueError):rules.steps([s],[a])
            s=rules.new(3,2)[0]
            for a in (0,2,3,5,7):s=rules.steps([s],[a])[0]
            self.assertEqual(s['difference'],2);self.assertEqual(s['winner'],0)
            self.assertEqual(cells(s).count(1),4);self.assertEqual(cells(s).count(2),2)
            # Fixed final board, vary threshold to exercise strict >, ==, < branches.
            for k,winner in ((1,1),(2,0),(3,2)):
                t=dict(s,k=k);t=rules.call([dict(op='normalize',state=t)])[0]
                self.assertEqual(t['winner'],winner)

    def test_d4_commutes_with_rule_transitions(self):
        rng=np.random.default_rng(24)
        with Rules() as rules:
            original=rules.new(7,2)[0];copies=rules.new(7,2,8)
            maps=[]
            for t in range(8):
                grid=np.arange(49,dtype=np.float32).reshape(1,7,7)
                transformed,_,_=symmetry(grid,np.zeros(49),np.ones(49,dtype=bool),t)
                maps.append(np.argsort(transformed.reshape(-1).astype(int)))
            while original['result']=='ongoing':
                a=int(rng.choice(original['legal']))
                original=rules.steps([original],[a])[0]
                copies=rules.steps(copies,[mapping[a] for mapping in maps])
                for t,s in enumerate(copies):
                    x,_,m=symmetry(encode(original),np.zeros(49),mask(original),t)
                    np.testing.assert_array_equal(x,encode(s));np.testing.assert_array_equal(m,mask(s))
                    self.assertEqual(s['result'],original['result'])

class LearningTests(unittest.TestCase):
    def test_puct_prefers_current_player_win(self):
        r=Node(dict(legal=[0,1],result='ongoing',side=1));r.expanded=True
        r.children={0:Node(dict(result='black_win',side=2,winner=1),0.5),
                    1:Node(dict(result='white_win',side=2,winner=2),0.5)}
        class Dummy:
            def call(self,req):self_test.assertEqual(req,[]);return []
        self_test=self
        c=load_config();c['simulations']=64
        search([r],Dummy(),None,c,np.random.default_rng(1),noise=False)
        self.assertEqual(sum(ch.visits for ch in r.children.values()),64)
        self.assertGreater(r.children[0].visits,r.children[1].visits)
        self.assertEqual(r.children[0].value_sum,-r.children[0].visits)
        self.assertGreater(r.value_sum,0)

    def test_backup_alternates(self):
        path=[Node(None) for _ in range(3)];backup(path,1)
        self.assertEqual([n.value_sum for n in path],[1,-1,1])

    def test_policy_mask_and_shapes(self):
        torch.set_num_threads(1)
        for n in (7,9,11):
            net=PolicyValueNet(n).eval()
            logits,v=net(torch.zeros(2,6,n,n))
            self.assertEqual(logits.shape,(2,n*n));self.assertEqual(v.shape,(2,))
            self.assertTrue((v.abs()<=1).all())
        logits=torch.tensor([[1000.,0.,-5.]],requires_grad=True)
        legal=torch.tensor([[False,True,False]])
        lp=masked_log_policy(logits,legal)
        np.testing.assert_array_equal(lp.exp().detach().numpy(),[[0,1,0]])
        loss=-(lp*torch.tensor([[0.,1.,0.]])).sum();loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        with self.assertRaises(ValueError):masked_log_policy(logits,torch.zeros_like(legal))

    def test_d4_policy_peak_and_mask_align(self):
        x=np.zeros((6,7,7));x[0,1,2]=1
        p=x[0].reshape(-1);m=p.astype(bool);unique=set()
        for t in range(8):
            xx,pp,mm=symmetry(x,p,m,t)
            np.testing.assert_array_equal(xx[0].reshape(-1),pp)
            np.testing.assert_array_equal(pp.astype(bool),mm)
            unique.add(int(pp.argmax()))
        self.assertEqual(len(unique),8)

    def test_config_rejects_wrong_rules(self):
        c=load_config()
        for changes in (dict(k=0),dict(board_size=8),dict(value_target='score'),dict(simulations=0)):
            with self.assertRaises(ValueError):validate(dict(c,**changes))

if __name__=='__main__':unittest.main()
