import torch
from torch.nn import functional as F


def compute(risk,value,target):
    c=F.smooth_l1_loss(risk['cost'],target['cost'])
    d=F.smooth_l1_loss(risk['distance'],target['distance'])
    mask=target['direction_valid'].bool()
    direction=((1-(risk['direction'][mask]*target['direction'][mask]).sum(-1)).mean()
               if bool(mask.any()) else risk['direction'].sum()*0)
    finite=torch.isfinite(target['value'])
    v=(F.smooth_l1_loss(value['log_value'][finite],torch.log1p(target['value'][finite]))
       if bool(finite.any()) else value['log_value'].sum()*0)
    reachable=F.binary_cross_entropy_with_logits(value['reachable_logit'],finite.float())
    ids=torch.nonzero(finite&torch.isfinite(target['approach']),as_tuple=False).flatten()
    ranking=value['log_value'].sum()*0;accuracy=float('nan')
    if len(ids)>1:
        a=ids;b=ids.roll(1)
        true_a=target['approach'][a]+target['value'][a];true_b=target['approach'][b]+target['value'][b]
        use=(true_a-true_b).abs()>.05
        if bool(use.any()):
            a,b=a[use],b[use];sign=torch.sign((true_a-true_b)[use])
            predicted=target['approach']+torch.expm1(value['log_value'])
            difference=predicted[a]-predicted[b]
            ranking=F.softplus(-sign*difference).mean()
            accuracy=float(((sign*difference)>0).float().mean().detach())
    total=c+d+.2*direction+.5*v+.2*reachable+.5*ranking
    return total,dict(cost=c,distance=d,direction=direction,value=v,reachable=reachable,ranking=ranking,
                      ranking_accuracy=accuracy)
