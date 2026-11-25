"""Physical-node encoder, goal-independent risk and goal-conditioned value.

All query coordinates are body reference XYZ. SupportRef prevents silently
sampling another floor at the same XY. No spatially flattened feature image.
"""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from .config import Config
from . import MODEL_TYPE


def mlp(cin,cout,hidden=64):
    return nn.Sequential(nn.Linear(cin,hidden),nn.SiLU(),nn.Linear(hidden,cout))


@dataclass
class SupportRef:
    nodes: torch.Tensor
    fraction: torch.Tensor


class MessageLayer(nn.Module):
    def __init__(self,hidden):
        super().__init__();self.message=mlp(2*hidden+6,hidden,hidden)
        self.update=mlp(2*hidden,hidden,hidden);self.norm=nn.LayerNorm(hidden)

    def forward(self,h,edge,features):
        source,target=edge
        message=self.message(torch.cat((h[source],h[target],features),-1))
        total=torch.zeros_like(h).index_add(0,target,message)
        count=torch.zeros(len(h),device=h.device).index_add(0,target,torch.ones_like(target,dtype=h.dtype))
        return self.norm(h+self.update(torch.cat((h,total/count.clamp_min(1)[:,None]),-1)))


@torch.no_grad()
def farthest_points(xyz,count):
    count=min(count,len(xyz));selected=[];distance=torch.full((len(xyz),),float("inf"),device=xyz.device)
    index=int((xyz.square().sum(-1)).argmin())
    for _ in range(count):
        selected.append(index);distance=torch.minimum(distance,(xyz-xyz[index]).square().sum(-1));distance[selected]=-1
        index=int(distance.argmax())
    return torch.tensor(selected,device=xyz.device)


class LayeredRiskValue(nn.Module):
    model_type=MODEL_TYPE

    def __init__(self,cfg=Config()):
        super().__init__();self.cfg=cfg;h=cfg.hidden
        self.node=mlp(5,h,h);self.messages=nn.ModuleList([MessageLayer(h),MessageLayer(h)])
        layer=nn.TransformerEncoderLayer(h,cfg.heads,2*h,dropout=.1,batch_first=True,norm_first=True)
        self.context=nn.TransformerEncoder(layer,cfg.attention_layers,enable_nested_tensor=False)
        self.node_context=nn.MultiheadAttention(h,cfg.heads,batch_first=True)
        self.context_norm=nn.LayerNorm(h)
        self.risk=mlp(h+3,5,h)
        self.goal_embedding=mlp(3,h,h);self.goal_context=nn.MultiheadAttention(h,cfg.heads,batch_first=True)
        self.value=mlp(2*h+6,2,h)

    def encode(self,xyz,cost,edge,edge_valid,anchor):
        """Encode one map once. anchor stays fixed for that map version."""
        scale=xyz.new_tensor([self.cfg.width/2,self.cfg.width/2,self.cfg.height/2])
        relative=(xyz-anchor)/scale
        h=self.node(torch.cat((relative,cost[:,None],(cost<=.3).to(cost.dtype)[:,None]),-1))
        source,target=edge;delta=xyz[target]-xyz[source]
        features=torch.cat((delta,delta.norm(dim=-1,keepdim=True),(cost[source]+cost[target])[:,None]/2,edge_valid[:,None]),-1)
        for layer in self.messages:h=layer(h,edge,features)
        ids=farthest_points(relative,self.cfg.tokens)
        tokens=self.context(h[ids][None])
        enriched=[]
        for part in h.split(2048):
            context,_=self.node_context(part[None],tokens,tokens,need_weights=False)
            enriched.append(self.context_norm(part+context[0]))
        return dict(h=torch.cat(enriched),tokens=tokens,xyz=xyz,anchor=anchor,scale=scale,
                    edge_keys=torch.sort(source*len(xyz)+target).values)

    def _query(self,encoded,xyz,reference):
        nodes=reference.nodes;fraction=reference.fraction
        if nodes.ndim!=2 or nodes.shape[1]!=2 or len(nodes)!=len(xyz):raise ValueError("Expected one physical support pair per query")
        if bool((nodes<0).any()) or bool((nodes>=len(encoded['xyz'])).any()):raise ValueError("Invalid physical support reference")
        if bool(((fraction<0)|(fraction>1)).any()):raise ValueError("Support fraction outside [0,1]")
        keys=nodes[:,0]*len(encoded['xyz'])+nodes[:,1];available=encoded['edge_keys']
        if len(available):
            index=torch.searchsorted(available,keys).clamp(max=len(available)-1)
            connected=(nodes[:,0]==nodes[:,1])|(available[index]==keys)
        else:connected=nodes[:,0]==nodes[:,1]
        if not bool(connected.all()):raise ValueError("Query interpolation crosses a missing physical edge")
        physical=(1-fraction[:,None])*encoded['xyz'][nodes[:,0]]+fraction[:,None]*encoded['xyz'][nodes[:,1]]
        if not torch.allclose(physical,xyz,atol=1e-4,rtol=0):raise ValueError("Query XYZ does not agree with its physical support")
        h=(1-fraction[:,None])*encoded['h'][nodes[:,0]]+fraction[:,None]*encoded['h'][nodes[:,1]]
        return h,(xyz-encoded['anchor'])/encoded['scale']

    def query_risk(self,encoded,query_xyz,support_ref):
        h,relative=self._query(encoded,query_xyz,support_ref);out=self.risk(torch.cat((h,relative),-1))
        return dict(cost=torch.sigmoid(out[:,0]),distance=torch.tanh(out[:,1])*self.cfg.distance_limit,
                    direction=F.normalize(out[:,2:],dim=-1,eps=1e-6))

    def query_value(self,encoded,query_xyz,support_ref,goal_xyz):
        h,relative=self._query(encoded,query_xyz,support_ref)
        goal=(goal_xyz-encoded['anchor'])/encoded['scale'];embedding=self.goal_embedding(goal[None])[None]
        goal_context,_=self.goal_context(embedding,encoded['tokens'],encoded['tokens'],need_weights=False)
        goal_context=goal_context[0].expand(len(h),-1)
        out=self.value(torch.cat((h,goal_context,relative,(goal_xyz-query_xyz)/encoded['scale']),-1))
        return dict(log_value=F.softplus(out[:,0]),reachable_logit=out[:,1],reachable=torch.sigmoid(out[:,1]))


class MapSession:
    """Per-version encoding cache. Goal changes do not re-encode the map."""
    def __init__(self,model):self.model=model;self.key=None;self.encoded=None;self.encodes=0

    def encode(self,version,xyz,cost,edge,edge_valid,anchor):
        key=(version,tuple(anchor.detach().cpu().tolist()),str(xyz.device))
        if key!=self.key:
            self.encoded=self.model.encode(xyz,cost,edge,edge_valid,anchor);self.key=key;self.encodes+=1
        return self.encoded
