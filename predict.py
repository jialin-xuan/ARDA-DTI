"""Combine calibrated multiview and regional probabilities for fixed prediction rows."""
import argparse
from pathlib import Path
import numpy as np
import torch
from region_model import DrugRegionPrior
from fusion import positive_prob32,probability_mixture


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',required=True,help='Prediction cache from prepare_regions.py predict')
    p.add_argument('--checkpoint',action='append',required=True,help='Regional checkpoint; repeat for an ensemble')
    p.add_argument('--multiview-temperatures',type=float,nargs='+',required=True,help='Validation-fitted temperatures in exported checkpoint order')
    p.add_argument('--beta',type=float,required=True,help='Common fusion weight selected on validation assessment data')
    p.add_argument('--output',required=True)
    p.add_argument('--device',default='cuda:0')
    p.add_argument('--batch-size',type=int,default=512)
    args=p.parse_args()
    output=Path(args.output)
    if output.exists():raise FileExistsError(output)
    if not 0<=args.beta<=1 or args.batch_size<1:raise ValueError('Invalid fusion weight or batch size')
    data=torch.load(args.cache,map_location='cpu',weights_only=False)
    part,table=data['predict'],data['protein_table']
    body_logits=part['base_logits']
    if len(args.multiview_temperatures)!=len(body_logits):raise ValueError('One temperature per multiview checkpoint is required')
    base=np.mean(np.stack([positive_prob32(z,t,args.device) for z,t in zip(body_logits,args.multiview_temperatures)]),axis=0,dtype=np.float32)
    priors=[]
    for checkpoint in args.checkpoint:
        saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
        model=DrugRegionPrior(**saved['behavior']).to(args.device)
        model.load_state_dict(saved['state_dict'],strict=True);model.eval()
        logits=[]
        with torch.inference_mode():
            for start in range(0,len(part['source_row']),args.batch_size):
                end=min(start+args.batch_size,len(part['source_row']))
                pi=part['protein_index'][start:end]
                inputs=(part['fingerprints'][start:end],table['global_mean'][pi],table['regions'][pi],table['mask'][pi])
                logits.append(model(*(v.to(args.device) for v in inputs)).float().cpu())
        priors.append(positive_prob32(torch.cat(logits),saved['prior_temperature'],args.device))
    prior=np.mean(np.stack(priors),axis=0,dtype=np.float32)
    probability=probability_mixture(base,prior,args.beta)
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('wb') as handle:
        np.savez_compressed(handle,source_row=part['source_row'].numpy(),y_score=probability,
             multiview_probability=base,regional_probability=prior,beta=np.asarray(args.beta))
    print(output)

if __name__=='__main__':main()
