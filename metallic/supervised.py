"""Move index selection ahead of a row-separable vocabulary head; never prune transformer context."""
from dataclasses import dataclass
import mlx.core as mx


@dataclass(frozen=True)
class SupervisedRows:
    """Bound to its target IDs; use only with hidden states from the corresponding examples."""
    total: int
    valid: int
    targets: mx.array
    indices: mx.array | None = None
    start: int | None = None

    def take(self,hidden):
        if hidden.ndim<2 or hidden.shape[0]!=self.total:
            raise ValueError('first hidden dimension must match the source labels')
        if self.start is not None: return hidden[self.start:self.start+self.targets.size],self.targets
        if self.indices is None: return hidden,self.targets
        return mx.take(hidden,self.indices,axis=0),self.targets


def prepare_rows(labels,vocab,bucket=8):
    """Plan once per minibatch, outside mx.compile. Array input incurs one CPU read.

    Labels outside [0,V) have zero loss under Metallic's mask. Preserve valid row
    order, padding the last shape bucket with *masked* rows, not duplicate loss.
    If no work would be saved, keep the original layout. All-ignored batches get
    one masked row for an ordinary zero-gradient SGD step. The plan does not cache
    hidden states, model parameters, logits or a computation graph.
    """
    if not isinstance(bucket,int) or bucket<1 or not isinstance(vocab,int) or not 0<vocab<=2**31:
        raise ValueError('expected a positive shape bucket and int32-compatible vocabulary')
    if isinstance(labels,mx.array):
        if labels.ndim!=1 or labels.dtype not in (mx.int32,mx.int64): raise ValueError('need 1-D signed integer labels')
        original=labels; values=labels.tolist()
    else:
        original=None; values=list(labels)
        if not all(type(y) is int for y in values): raise TypeError('labels must be integer class IDs')
    total=len(values)
    if not total: raise ValueError('empty minibatch')
    idx=[i for i,y in enumerate(values) if 0<=y<vocab]; valid=len(idx)
    slots=min(total,max(1,((valid+bucket-1)//bucket)*bucket))
    if slots==total:
        y=original if original is not None and original.dtype==mx.int32 else mx.array([y if 0<=y<vocab else -100 for y in values],mx.int32)
        return SupervisedRows(total,valid,y)
    y=mx.array([values[i] for i in idx]+[-100]*(slots-valid),mx.int32)
    if not valid: return SupervisedRows(total,0,y,start=0)
    if slots==valid and idx[-1]-idx[0]+1==valid: return SupervisedRows(total,valid,y,start=idx[0])
    # Pad with an already selected row; its sentinel target gives zero gradient.
    return SupervisedRows(total,valid,y,mx.array(idx+[idx[-1]]*(slots-valid),mx.int32))
