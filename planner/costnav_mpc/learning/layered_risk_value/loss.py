"""Value and explicit within-decision branch ranking. No imitation losses."""
import torch
from torch.nn import functional as F


def compute(risk,value,goal_value,data,stage):
    cost=F.smooth_l1_loss(risk['cost'],data['risk_cost'])
    distance=F.smooth_l1_loss(risk['distance'],data['risk_distance'])
    mask=data['risk_direction_valid'].bool()
    direction=(1-(risk['direction'][mask]*data['risk_direction'][mask]).sum(-1)).mean() if bool(mask.any()) else risk['direction'].sum()*0
    valid=data['candidate_valid'].bool();truth=data['candidate_value'][stage]
    finite=torch.isfinite(truth)&valid
    regression=F.smooth_l1_loss(value['log_value'][finite],torch.log1p(truth[finite])) if bool(finite.any()) else value['log_value'].sum()*0
    reach=F.binary_cross_entropy_with_logits(value['reachable_logit'][valid],finite[valid].float())
    keep=data['branch_pair_valid'][stage].bool();pair=data['branch_pairs'][stage][keep].long()
    branch=value['log_value'].sum()*0;correct=0;count=len(pair)
    if count:
        a,b=pair.T;actual=data['candidate_prefix']+truth
        sign=torch.sign(actual[a]-actual[b])
        predicted=data['candidate_prefix']+torch.expm1(value['log_value'])
        difference=predicted[a]-predicted[b]
        branch=F.softplus(-sign*difference/.2).mean()
        correct=int(((sign*difference)>0).sum().detach())
    goal=F.smooth_l1_loss(goal_value,torch.zeros_like(goal_value)) if goal_value is not None else regression*0
    risk_aux=cost+distance+.2*direction
    total=regression+branch+.2*reach+.1*goal+.2*risk_aux
    return total,dict(value=regression,branch=branch,reachable=reach,goal=goal,cost=cost,distance=distance,direction=direction,
                      ranking_correct=correct,ranking_pairs=count)
