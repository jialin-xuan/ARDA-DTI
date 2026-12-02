"""Build regional feature caches from fixed source rows and multiview logits."""
import argparse
import hashlib
from pathlib import Path
import joblib
import numpy as np
import torch
from sklearn.model_selection import GroupShuffleSplit
from fingerprints import MorganFingerprintCache


def pool_regions(features, count=32):
    features = torch.as_tensor(features, dtype=torch.float32).cpu()
    if features.ndim != 2 or features.shape[0] == 0 or count < 1 or not torch.isfinite(features).all():
        raise ValueError('Expected nonempty finite residue features [L,D] and positive bin count')
    length, dim = features.shape
    edges = torch.arange(count + 1, dtype=torch.int64) * length // count
    bounds = torch.stack((edges[:-1], edges[1:]), -1)
    mask = bounds[:, 1] > bounds[:, 0]
    pooled = torch.zeros(count, dim, dtype=torch.float32)
    for index in torch.where(mask)[0].tolist():
        start, end = bounds[index].tolist()
        pooled[index] = features[start:end].mean(0)
    return pooled, mask, features.mean(0), bounds


def aligned_logits(path, ids):
    with np.load(path, allow_pickle=False) as saved:
        rows = saved['source_row']
        logits = saved['logits']
    if rows.ndim != 1 or rows.dtype.kind not in 'iu' or len(set(rows.tolist())) != len(rows):
        raise ValueError('Logit source rows must be unique integer indices')
    if logits.ndim == 2:
        logits = logits[None]
    if logits.ndim != 3 or logits.shape[1:] != (len(rows),2) or not np.isfinite(logits).all():
        raise ValueError('Logits must have shape [members,rows,2] or [rows,2]')
    lookup = {int(row):i for i,row in enumerate(rows)}
    if any(int(row) not in lookup for row in ids):
        raise ValueError('Some requested source rows have no multiview logits')
    order = [lookup[int(row)] for row in ids]
    return torch.from_numpy(np.asarray(logits[:,order,:],dtype=np.float32))


def build_features(records, parts, protein_cache):
    raw = joblib.load(protein_cache)
    fp = MorganFingerprintCache(1024,2)
    keys = list(dict.fromkeys(records[int(i)][-2] for ids in parts.values() for i in ids))
    lookup = {key:i for i,key in enumerate(keys)}
    regions, masks, means, bounds, lengths = [],[],[],[],[]
    for key in keys:
        value = raw[key]
        x = torch.as_tensor(value['token_representation'],dtype=torch.float32)
        if len(x)!=len(key) or x.shape[1]!=1280:
            raise ValueError('Expected complete ESM-2 residue embeddings [sequence_length,1280]')
        a,m,g,b = pool_regions(x)
        regions.append(a);masks.append(m);means.append(g);bounds.append(b);lengths.append(len(x))
    table = dict(regions=torch.stack(regions),mask=torch.stack(masks),global_mean=torch.stack(means),
                 bounds=torch.stack(bounds),lengths=torch.tensor(lengths),protein_keys=keys)
    result = {}
    for name,ids in parts.items():
        result[name] = dict(source_row=torch.as_tensor(ids,dtype=torch.long),
            y=torch.tensor([int(records[int(i)][-1]) for i in ids],dtype=torch.long),
            fingerprints=torch.from_numpy(np.concatenate([fp.get(records[int(i)][-3]) for i in ids])),
            protein_index=torch.tensor([lookup[records[int(i)][-2]] for i in ids],dtype=torch.long))
    return table,result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['train','predict'])
    parser.add_argument('--data',required=True)
    parser.add_argument('--protein-cache',required=True)
    parser.add_argument('--indices',required=True,help='NPZ with train/valid_source_indices or source_row')
    parser.add_argument('--logits',required=True,help='Aligned validation logits (train) or inference logits (predict)')
    parser.add_argument('--output',required=True)
    parser.add_argument('--group-by',choices=['drug','target'],default='drug')
    parser.add_argument('--calibration-fraction',type=float,default=.2)
    parser.add_argument('--seed',type=int,default=20261124)
    args=parser.parse_args()
    output=Path(args.output)
    if output.exists():raise FileExistsError(output)
    records=[line.split() for line in Path(args.data).read_text().strip().splitlines()]
    if not records or any(len(r)<3 or r[-1] not in ('0','1') for r in records):
        raise ValueError('Each source row must end with SMILES protein_sequence binary_label')
    with np.load(args.indices,allow_pickle=False) as saved:
        parts=({'train':saved['train_source_indices'],'valid':saved['valid_source_indices']} if args.mode=='train'
               else {'predict':saved['source_row']})
    for name,ids in parts.items():
        if ids.ndim!=1 or ids.dtype.kind not in 'iu' or not len(ids) or len(set(ids.tolist()))!=len(ids) or ids.min()<0 or ids.max()>=len(records):
            raise ValueError('Invalid fixed source-row indices: '+name)
    if args.mode=='train' and set(parts['train'])&set(parts['valid']):
        raise ValueError('Training and validation rows overlap')
    table,result=build_features(records,parts,args.protein_cache)
    data={'protein_table':table,**result,'metadata':{'source_file':str(Path(args.data).resolve()),
          'dataset':Path(args.data).stem,'source_sha256':hashlib.sha256(Path(args.data).read_bytes()).hexdigest()}}
    name='valid' if args.mode=='train' else 'predict'
    data[name]['base_logits']=aligned_logits(args.logits,parts[name])
    if args.mode=='train':
        ids=parts['valid']
        if args.group_by=='drug':
            from rdkit import Chem
            groups=[Chem.MolToSmiles(Chem.MolFromSmiles(records[int(i)][-3]),canonical=True,isomericSmiles=True) for i in ids]
        else:groups=[records[int(i)][-2] for i in ids]
        groups=np.asarray(groups)
        splitter=GroupShuffleSplit(n_splits=1,train_size=args.calibration_fraction,random_state=args.seed)
        cal,assess=next(splitter.split(np.zeros(len(ids)),groups=groups))
        if any(torch.unique(data['valid']['y'][torch.as_tensor(index)]).numel()!=2 for index in (cal,assess)):
            raise ValueError('The fixed calibration and assessment subsets must each contain both classes')
        data['valid_protocol']=dict(calibration_indices=torch.as_tensor(cal),assessment_indices=torch.as_tensor(assess),
             entity_groups=groups.tolist(),split_seed=args.seed,calibration_fraction=args.calibration_fraction,group=args.group_by)
    output.parent.mkdir(parents=True,exist_ok=True)
    torch.save(data,output)
    print(output)

if __name__=='__main__':main()
