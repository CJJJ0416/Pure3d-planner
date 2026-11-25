"""Dataset loading, prepared-map reuse and training/inference contracts."""
import json
from pathlib import Path
import numpy as np
import torch
from .model import SupportRef

SOURCE_KEYS=('node_xyz','node_cost','edge_index','edge_valid','start_xyz','start_node','goal_xyz','goal_nodes',
             'node_value','valid_edges','valid_weight')


class WindowDataset(torch.utils.data.Dataset):
    def __init__(self,root,rows):
        self.root=Path(root);self.rows=rows
        manifest=json.loads((self.root/'manifest.json').read_text());self.source=Path(manifest['source_manifest']).parent

    def __len__(self):return len(self.rows)

    def __getitem__(self,index):
        row=self.rows[index]
        with np.load(self.source/row['file']) as saved:arrays={key:saved[key] for key in SOURCE_KEYS}
        with np.load(self.root/row['label_file']) as saved:arrays.update({key:saved[key] for key in saved.files})
        return {key:torch.from_numpy(np.array(value,copy=True)) for key,value in arrays.items()}


def collate(batch):return batch


def to_device(data,device):
    return {key:value.to(device,non_blocking=True) for key,value in data.items()}


def predictions(model,encoded,data,stage):
    risk_ref=SupportRef(data['risk_refs'].long(),data['risk_fraction'])
    risk=model.query_risk(encoded,data['risk_xyz'],risk_ref)
    nodes=data['candidate_nodes'].long();fraction=data['node_cost'].new_zeros(len(nodes))
    ref=SupportRef(torch.stack((nodes,nodes),-1),fraction)
    visible=bool(data['goal_visible'][stage]);goal_ref=None
    if visible:goal_ref=SupportRef(data['goal_refs'][stage:stage+1].long(),fraction[:1])
    value=model.query_value(encoded,data['node_xyz'][nodes],ref,data['goal_xyz'][stage],goal_ref)
    goal=None
    if visible:
        goal=model.query_value(encoded,data['goal_xyz'][stage:stage+1],goal_ref,data['goal_xyz'][stage],goal_ref)['log_value']
    return risk,value,goal
