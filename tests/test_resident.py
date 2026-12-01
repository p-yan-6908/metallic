import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from metallic.adaptive import PrefixCap, read_costs
from metallic.resident import ResidentDraft, english_ids


class FakeTarget:
    _inkling=True
    def __init__(self):
        self.model=SimpleNamespace(language_model=SimpleNamespace(training=False,lm_head=SimpleNamespace(weight=object())))
    def project(self,x): return x


class FakeDraft:
    def __init__(self):
        self._folded_for=None; self.markov_head=SimpleNamespace(hidden_out=SimpleNamespace(weight=object(),bias=object()))
    def bind_lm_head(self,p): self.actual=p
    def ready(self):
        build=self._folded_for is not self.actual
        self._folded_for=self.actual
        return build


class ResidentTests(unittest.TestCase):
    def test_stable_binding_and_weight_invalidation(self):
        t=FakeTarget(); b=FakeDraft(); d=ResidentDraft(b)
        self.assertIsNot(t.project,t.project)
        d.bind_lm_head(t.project); self.assertTrue(b.ready()); d.bind_lm_head(t.project); self.assertFalse(b.ready())
        same=t.project; t.model.language_model.lm_head.weight=object()
        d.bind_lm_head(same); self.assertTrue(b.ready())
        b.markov_head.hidden_out.bias=object(); d.bind_lm_head(same); self.assertTrue(b.ready())
        d.bind_lm_head(FakeTarget().project); self.assertTrue(b.ready())
        self.assertEqual((d.bind_misses,d.bind_hits),(4,1))
    def test_unknown_owner_uses_stock_binding(self):
        b=FakeDraft(); d=ResidentDraft(b); f=lambda x:x
        d.bind_lm_head(f); self.assertIs(f,b.actual); self.assertEqual(d.bind_hits,0)
    def test_selection_uses_separate_space_bank(self):
        vocab={'a':0,'ab':1,'abc':2,'abcde':3,'éé':4,'Ġa':5,'Ġas':6,'Ġ123':7,'<S>':8,'Ġabc':9}
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'tok.json'; p.write_text(json.dumps({'model':{'vocab':vocab},'added_tokens':[{'id':8}]}))
            ids=english_ids(p,10,7)
            self.assertEqual(ids,sorted(set(ids))); self.assertEqual(len(ids),7)
            for i in (0,5,7,8): self.assertIn(i,ids)
            with self.assertRaises(ValueError): english_ids(p,10,1)
    def test_cap_censors_unseen_tail_and_counts_budget(self):
        c=PrefixCap({i:30+6*i for i in range(1,8)},64)
        self.assertEqual(c.cap,4)
        c.update(1,4,round_ms=53,committed=2)
        self.assertEqual(c.seen,[1.,1.,0.,0.,0.,0.,0.]); self.assertEqual(c.ok,[1.,0.,0.,0.,0.,0.,0.])
        c.set_depth(3000); self.assertEqual(c.cap,4)
        c.remaining=2; self.assertEqual(c.cap,1); c.remaining=1; self.assertEqual(c.cap,0)
        with self.assertRaises(ValueError): c.update(4,1)
    def test_stale_timing_curve_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            f=Path(folder)/'cost.json'; f.write_text(json.dumps({'env':{},'revision':'other'}))
            with self.assertRaises(ValueError): read_costs(f,{'device':'M1'},'rev')


if __name__=='__main__': unittest.main()
