"""Export complete multiview logits for fixed source rows, including the last partial batch."""
import argparse
from pathlib import Path
import copy
import joblib
import numpy as np
import torch
from torch_geometric.loader import DataLoader
from model import ARDADTI
from config import hyperparameter
from utils.dataset import ProteinMoleculeDataset


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True)
    p.add_argument('--indices',required=True)
    p.add_argument('--index-key',default='valid_source_indices')
    p.add_argument('--protein-cache',required=True)
    p.add_argument('--ligand-cache',required=True)
    p.add_argument('--checkpoint',action='append',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--batch-size',type=int,default=128)
    args=p.parse_args()
    output=Path(args.output)
    if output.exists():raise FileExistsError(output)
    rows=Path(args.data).read_text().strip().splitlines()
    with np.load(args.indices,allow_pickle=False) as saved:ids=saved[args.index_key]
    if ids.ndim!=1 or ids.dtype.kind not in 'iu' or not len(ids) or len(set(ids.tolist()))!=len(ids) or ids.min()<0 or ids.max()>=len(rows):
        raise ValueError('Source row indices must be unique in-range integers')
    pairs=[' '.join(rows[int(i)].split()) for i in ids]
    device=torch.device(args.device)
    data=ProteinMoleculeDataset(pairs,joblib.load(args.ligand_cache),joblib.load(args.protein_cache),device=device)
    loader=DataLoader(data,batch_size=args.batch_size,shuffle=False,drop_last=False,
                      follow_batch=['mol_x','clique_x','prot_node_aa'])
    logits=[]
    for checkpoint in args.checkpoint:
        model=ARDADTI(device=device,hp=hyperparameter()).to(device)
        state=torch.load(checkpoint,map_location='cpu',weights_only=False)
        if isinstance(state,dict) and 'state_dict' in state:state=state['state_dict']
        model.load_state_dict(state,strict=True)
        model.eval()
        values=[]
        with torch.inference_mode():
            for batch in loader:values.append(model(batch.to(device)).float().cpu().numpy())
        logits.append(np.concatenate(values))
        del model
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('wb') as handle:
        np.savez_compressed(handle,source_row=ids,logits=np.stack(logits),
             checkpoint_order=np.asarray(args.checkpoint),y_true=np.asarray([int(rows[int(i)].split()[-1]) for i in ids]))
    print(output)

if __name__=='__main__':main()
