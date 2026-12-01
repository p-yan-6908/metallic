import unittest
from metallic.policy import choose


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.env={'device':'Apple M1 Max','mlx':'1','system':'mac'}
        self.report={'env':self.env,'checkpoint':'rev','mlx_dspark':'ds','bundled_head':True,'greedy_temperature':0,'trials':3,
                     'prompt_sha256':{'code':'hash'},'summary':{},'samples':[]}
        for c,m,speed in ((0,False,30),(3,False,29),(3,True,80),(4,True,40)):
            for trial in (1,2,3): self.report['samples'].append({'prompt':'code','cap':c,'metallic':m,'trial':trial,
                'decode_tok_s':speed,'first_diff_vs_greedy':19 if c==3 and m and trial==3 else None})
    def pick(self):return choose(self.report,env=self.env,revision='rev',runner_version='ds')
    def test_parity_gate(self): self.assertEqual(self.pick(),(4,True))
    def test_noise_margin(self):
        for s in self.report['samples']:
            if s['cap']==4:s['decode_tok_s']=30.4
        self.assertEqual(self.pick(),(0,False))
    def test_same_cap_stock_requires_hash_and_control(self):
        for s in self.report['samples']:
            s['ids_sha256']='a'*64 if s['cap']==3 else 'b'*64
        def pick_stock():
            return choose(self.report,env=self.env,revision='rev',runner_version='ds',match='stock-dspark')
        self.assertEqual(pick_stock(),(3,True))
        self.report['samples'][-4]['ids_sha256']='c'*64  # one altered kernel trial
        self.assertEqual(pick_stock(),(0,False))  # cap 4 has no stock control in this fixture

    def test_stale_and_incomplete(self):
        with self.assertRaises(ValueError):choose(self.report,env=self.env,revision='other',runner_version='ds')
        del self.report['summary']
        with self.assertRaises(ValueError):self.pick()
