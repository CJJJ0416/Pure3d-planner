"""Same v1 parameters, batched independent maps and validated physical goals."""
import torch
from planner.costnav_mpc.learning.physical_field.model import (
    LayeredRiskValue as BaseModel,SupportRef,MapSession,farthest_points)


class LayeredRiskValue(BaseModel):
    def encode_many(self,records):
        counts=[len(d['node_xyz']) for d in records];offsets=[0]
        for n in counts:offsets.append(offsets[-1]+n)
        xyz=torch.cat([d['node_xyz'] for d in records]);cost=torch.cat([d['node_cost'] for d in records])
        scale=xyz.new_tensor([self.cfg.width/2,self.cfg.width/2,self.cfg.height/2])
        relative=torch.cat([(d['node_xyz']-d['start_xyz'])/scale for d in records])
        h=self.node(torch.cat((relative,cost[:,None],(cost<=.3).to(cost.dtype)[:,None]),-1))
        edge=torch.cat([d['edge_index'].long()+offsets[i] for i,d in enumerate(records)],dim=1)
        source,target=edge;delta=xyz[target]-xyz[source]
        edge_valid=torch.cat([d['edge_valid'] for d in records])
        features=torch.cat((delta,delta.norm(dim=-1,keepdim=True),(cost[source]+cost[target])[:,None]/2,edge_valid[:,None]),-1)
        for layer in self.messages:h=layer(h,edge,features)
        token_ids=[d.get('token_ids') for d in records]
        for i,d in enumerate(records):
            if token_ids[i] is None:token_ids[i]=farthest_points(relative[offsets[i]:offsets[i+1]],self.cfg.tokens)
        max_tokens=max(len(ids) for ids in token_ids);max_nodes=max(counts)
        tokens=h.new_zeros((len(records),max_tokens,h.shape[-1]));token_mask=torch.ones((len(records),max_tokens),dtype=torch.bool,device=h.device)
        padded=h.new_zeros((len(records),max_nodes,h.shape[-1]))
        for i,ids in enumerate(token_ids):
            tokens[i,:len(ids)]=h[offsets[i]+ids.long()];token_mask[i,:len(ids)]=False
            padded[i,:counts[i]]=h[offsets[i]:offsets[i+1]]
        mask=token_mask if any(len(ids)!=max_tokens for ids in token_ids) else None
        tokens=self.context(tokens,src_key_padding_mask=mask)
        context,_=self.node_context(padded,tokens,tokens,key_padding_mask=mask,need_weights=False)
        enriched=self.context_norm(padded+context)
        encoded=[]
        for i,d in enumerate(records):
            s,t=d['edge_index'].long()
            encoded.append(dict(h=enriched[i,:counts[i]],tokens=tokens[i:i+1],xyz=d['node_xyz'],
                anchor=d['start_xyz'],scale=scale,edge_keys=torch.sort(s*counts[i]+t).values,
                token_mask=mask[i:i+1] if mask is not None else None))
        return encoded

    def encode(self,xyz,cost,edge,edge_valid,anchor,token_ids=None):
        return self.encode_many([dict(node_xyz=xyz,node_cost=cost,edge_index=edge,edge_valid=edge_valid,start_xyz=anchor,token_ids=token_ids)])[0]

    def query_value(self,encoded,query_xyz,support_ref,goal_xyz,goal_ref=None):
        if goal_ref is not None:
            # This is an identity check, not a learned replacement of graph rules.
            self._query(encoded,goal_xyz[None],goal_ref)
        h,relative=self._query(encoded,query_xyz,support_ref)
        goal=(goal_xyz-encoded['anchor'])/encoded['scale'];embedding=self.goal_embedding(goal[None])[None]
        goal_context,_=self.goal_context(embedding,encoded['tokens'],encoded['tokens'],key_padding_mask=encoded.get('token_mask'),need_weights=False)
        goal_context=goal_context[0].expand(len(h),-1)
        out=self.value(torch.cat((h,goal_context,relative,(goal_xyz-query_xyz)/encoded['scale']),-1))
        return dict(log_value=torch.nn.functional.softplus(out[:,0]),reachable_logit=out[:,1],reachable=torch.sigmoid(out[:,1]))
