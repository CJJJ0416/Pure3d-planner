"""Goal-independent cost/distance field. Stopping is an MPC terminal condition."""
import torch
from torch import nn
from torch.nn import functional as F

TYPE='cost_mpc_static_field_v1'


def conv(cin,cout):
    return nn.Sequential(nn.Conv2d(cin,cout,3,padding=1),nn.SiLU(),
                         nn.Conv2d(cout,cout,3,padding=1),nn.SiLU())


class CostEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1=conv(3,16); self.enc2=conv(16,32); self.enc3=conv(32,64)
        self.dec2=conv(96,32); self.dec1=conv(48,32)

    def forward(self,patch):
        a=self.enc1(patch)
        b=self.enc2(F.avg_pool2d(a,2))
        c=self.enc3(F.avg_pool2d(b,2))
        b=self.dec2(torch.cat((b,F.interpolate(c,size=b.shape[-2:],mode='bilinear',align_corners=True)),1))
        return self.dec1(torch.cat((a,F.interpolate(b,size=a.shape[-2:],mode='bilinear',align_corners=True)),1))


class CostField(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=CostEncoder()
        self.static=nn.Sequential(nn.Linear(36,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,2))

    def encode(self,patch):
        return self.encoder(patch)

    def features(self,encoded,query):
        # Stored image axes are X,Y, while grid_sample expects Y,X.
        grid=query[...,[1,0]]/3.2
        features=F.grid_sample(encoded,grid[:,:,None,:],mode='bilinear',padding_mode='border',
                               align_corners=True).squeeze(-1).transpose(1,2)
        radius=torch.full_like(query[...,:1],.15)
        return torch.cat((features,query/3.2,radius),dim=-1)

    def query(self,encoded,query):
        feature=self.features(encoded,query)
        raw=self.static(feature)
        distance=torch.tanh(raw[...,0])
        cost=torch.sigmoid(raw[...,1])
        return distance,cost


def load(path,device='cpu'):
    saved=torch.load(path,map_location=device,weights_only=True)
    if saved['type']!=TYPE:
        raise ValueError('Expected a cost-MPC field checkpoint')
    model=CostField().to(device)
    model.load_state_dict(saved['model'])
    return model.eval(),saved
