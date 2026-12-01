"""Request-local cap selection for the M1 Max Metallic verifier (greedy DSpark chains)."""
import json
import math
import statistics
from pathlib import Path


def read_costs(path,env,revision):
    report=json.loads(Path(path).read_text())
    if report.get('revision')!=revision or any(report['env'].get(k)!=env.get(k) for k in ('device','mlx','system')):
        raise ValueError('stale verify-cost profile; rerun metallic.bench_verify on this device and revision')
    costs={c:statistics.median(report['ms'][str(c+1)]['v1']) for c in range(1,8)}
    if any(not math.isfinite(v) or v<=0 for v in costs.values()): raise ValueError('invalid verify timings')
    return costs


class PrefixCap:
    """Maximize expected committed tokens / measured round cost. Unobserved suffixes are censored.

    Verify costs use real M1/v1 forwards, not the timings of stock MLX. Request-local
    conditional survival counts decay with recent output. Cap zero is used only for
    the last remaining token. Long contexts fall back to the selected static cap.
    """
    probe_every=1
    parked_sync_clock=True

    def __init__(self,costs,max_tokens,initial=4):
        if set(costs)!=set(range(1,8)) or not 1<=initial<=7 or max_tokens<1: raise ValueError('invalid cap plan')
        self.costs=dict(costs); self.remaining=max_tokens-1; self.initial=initial; self.choice=initial
        self.ok=[0.]*7; self.seen=[0.]*7; self.rounds=0; self.extra=8.; self.deep=False
        self.histogram={}

    def set_depth(self,tokens): self.deep=tokens>2048

    @property
    def cap(self):
        # One bonus token is supplied by verification. No reason to draft past budget.
        return min(self.initial if self.deep else self.choice,max(0,self.remaining-1))

    def update(self,accepted,drafted,*,round_ms=None,committed=None):
        if not 0<=accepted<=drafted<=7: raise ValueError('invalid acceptance counts')
        self.remaining=max(0,self.remaining-(accepted+1 if committed is None else committed))
        self.histogram[drafted]=self.histogram.get(drafted,0)+1; self.rounds+=1
        if not drafted: return
        for i in range(7):
            self.ok[i]*=.91; self.seen[i]*=.91
            if i<min(accepted+1,drafted):
                self.seen[i]+=1; self.ok[i]+=i<accepted
        # Learn the marginal round overhead, excluding a cold first round or a stall.
        if self.rounds>1 and round_ms is not None and math.isfinite(round_ms):
            extra=max(2.,min(35.,round_ms-self.costs[drafted])); self.extra=.85*self.extra+.15*extra
        pooled=(sum(self.ok)+4.)/(sum(self.seen)+6.)
        prefix=1.; committed_exp=1.; rates={}
        for i in range(7):
            survive=(self.ok[i]+4.*pooled)/(self.seen[i]+4.)
            prefix*=survive; committed_exp+=prefix
            rates[i+1]=committed_exp/(self.costs[i+1]+self.extra)
        winner=max(rates,key=rates.get)
        if rates[winner]>1.025*rates[self.choice]: self.choice=winner
        if self.rounds%16==0 and self.choice<7: self.choice+=1  # occasionally observe a censored tail
