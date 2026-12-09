"""Train the global-regional predictor and select calibrated probability fusion on validation data."""
from __future__ import annotations

import argparse

from dataclasses import dataclass, field

import hashlib

import json

import math

from pathlib import Path

import random

import time

import numpy as np

from scipy.optimize import minimize_scalar

from sklearn.metrics import (accuracy_score, average_precision_score,
                             precision_score, recall_score, roc_auc_score)

import torch

from torch.nn import functional as F

from region_model import DrugRegionPrior
from fusion import candidate_grid, fit_calibration_temperature, metrics, numpy, positive_prob32, probability_mixture, rows_sha, selection_key, vector_ids

HERE = Path(__file__).resolve().parent

ALPHAS = [0., .02, .05, .1, .15, .2, .3, .5, .7, 1.]

FORMAT = 'arda_dti_drug_region_prior_Tbase_v1'

MIXBASE_KIND = 'calibration_only_temperature_control_membermean32'

FALLBACK_KIND = 'alpha_zero_temperature_control_membermean32'

SCORE_KIND = 'post_temperature_control_ensemble_probability_mixture'

def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for value in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(value)
    return digest.hexdigest()

def json_write(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)

def validate_cache(data):
    if not isinstance(data, dict) or "test" in data:
        raise ValueError("A train/validation-only regional cache is required")
    if not {"train", "valid", "protein_table", "valid_protocol", "metadata"} <= data.keys():
        raise ValueError("Missing regional cache fields")
    table = data["protein_table"]
    regions, mask, means = table["regions"], table["mask"], table["global_mean"]
    if regions.ndim != 3 or regions.shape[1:] != (32,1280) or not len(regions):
        raise ValueError("Protein regions must have shape [proteins,32,1280]")
    if means.shape != (len(regions),1280) or mask.shape != regions.shape[:2] or mask.dtype != torch.bool:
        raise ValueError("Invalid global protein features or region masks")
    if any(v.dtype != torch.float32 or not bool(torch.isfinite(v).all()) for v in (regions,means)):
        raise ValueError("Protein features must be finite float32 tensors")
    ids = {}
    for name in ("train","valid"):
        part = data[name]
        ids[name] = vector_ids(part["source_row"], name+" source rows")
        n = len(ids[name])
        if part["y"].shape != (n,) or not bool(((part["y"]==0)|(part["y"]==1)).all()) or torch.unique(part["y"]).numel()!=2:
            raise ValueError("Each fitting split requires aligned binary labels and both classes")
        if part["fingerprints"].shape != (n,1024) or part["fingerprints"].dtype != torch.float32 or not bool(torch.isfinite(part["fingerprints"]).all()):
            raise ValueError("Invalid float32 drug fingerprints")
        pi = part["protein_index"]
        if pi.shape != (n,) or pi.dtype != torch.long or pi.min()<0 or pi.max()>=len(regions):
            raise ValueError("Invalid protein indices")
    if set(ids["train"]) & set(ids["valid"]):
        raise ValueError("Training and validation rows overlap")
    logits = data["valid"]["base_logits"]
    if logits.ndim != 3 or logits.shape[0]<1 or logits.shape[1:] != (len(ids["valid"]),2) or logits.dtype != torch.float32 or not bool(torch.isfinite(logits).all()):
        raise ValueError("Validation logits must be finite float32 [members,rows,2]")
    protocol = data["valid_protocol"]
    cal = vector_ids(protocol["calibration_indices"],"calibration",len(ids["valid"]))
    assess = vector_ids(protocol["assessment_indices"],"assessment",len(ids["valid"]))
    if set(cal)&set(assess) or not np.array_equal(np.sort(np.r_[cal,assess]),np.arange(len(ids["valid"]))):
        raise ValueError("Calibration and assessment must partition validation")
    for index in (cal,assess):
        if np.unique(numpy(data["valid"]["y"])[index]).size!=2:
            raise ValueError("Both validation subsets must contain both classes")
    group_values = protocol.get("entity_groups",protocol.get("canonical_drug_group_sha256"))
    if group_values is None or len(group_values)!=len(ids["valid"]):
        raise ValueError("Validation entity groups are required")
    groups=np.asarray(group_values)
    if set(groups[cal]) & set(groups[assess]):
        raise ValueError("Calibration and assessment entity groups overlap")
    return {"train_rows_sha256":rows_sha(ids["train"]),"valid_rows_sha256":rows_sha(ids["valid"]),
            "calibration_n":len(cal),"assessment_n":len(assess)}


@dataclass
class RegionCache:
    data: dict
    path: str
    sha256: str
    audit: dict
    residents: dict = field(default_factory=dict)
    controls: dict = field(default_factory=dict)

    def resident(self, device):
        key = str(torch.device(device))
        if key not in self.residents:
            self.residents[key] = {
                'protein_table': {name: value.to(device) for name, value in self.data['protein_table'].items()
                                  if name in ('regions', 'mask', 'global_mean')},
                **{name: {key: self.data[name][key].to(device) for key in ('fingerprints', 'protein_index', 'y')}
                   for name in ('train', 'valid')}}
        return self.residents[key]

def load_cache(path):
    path = Path(path).resolve()
    before = sha256(path)
    data = torch.load(path, map_location='cpu', weights_only=False)
    audit = validate_cache(data)
    if sha256(path) != before:
        raise ValueError('Region cache changed while loading')
    return RegionCache(data, str(path), before, audit)

def controls(cache, device):
    key = str(torch.device(device))
    if key not in cache.controls:
        before = time.perf_counter()
        data = cache.data
        part, protocol = data['valid'], data['valid_protocol']
        cal, assess = numpy(protocol['calibration_indices']), numpy(protocol['assessment_indices'])
        logits, y, rows = part['base_logits'], part['y'], part['source_row']
        original = np.mean(np.stack([positive_prob32(value, device=device) for value in logits]), axis=0, dtype=np.float32)
        fits = [fit_calibration_temperature(value[cal], y[cal], rows[cal]) for value in logits]
        calibrated = np.mean(np.stack([positive_prob32(value, fit['temperature'], device) for value, fit in zip(logits, fits)]), axis=0, dtype=np.float32)
        original_metrics, temperature_metrics = metrics(y[assess], original[assess]), metrics(y[assess], calibrated[assess])
        cache.controls[key] = {'original': original, 'temperature_control': calibrated,
            'temperature_fits': fits, 'original_assessment': original_metrics,
            'temperature_control_assessment': temperature_metrics,
            'strong_baseline': {name: max(original_metrics[name], temperature_metrics[name]) for name in ('auroc', 'ap')},
            'seconds': time.perf_counter() - before,
            'probability_rule': 'each cached body full-valid FP32 logits softmax32 on selected device, original numpy mean32 across supplied members, then subset; calibrated controls divide each FP32 logit by its calibration-only T before softmax32'}
    return cache.controls[key]

def inputs(resident, split, selected):
    part, table = resident[split], resident['protein_table']
    selected = selected.to(part['protein_index'].device)
    protein = part['protein_index'].index_select(0, selected)
    return (part['fingerprints'].index_select(0, selected), table['global_mean'].index_select(0, protein),
            table['regions'].index_select(0, protein), table['mask'].index_select(0, protein))

def predict(model, resident, split, batch_size):
    model.eval()
    values = []
    with torch.inference_mode():
        for begin in range(0, len(resident[split]['y']), batch_size):
            selected = torch.arange(begin, min(begin + batch_size, len(resident[split]['y'])))
            values.append(model(*inputs(resident, split, selected)).float().cpu())
    return torch.cat(values)

def save_predictions(output, prefix, cache, base, prior, alpha, fixed,
                     result_kind='Tbase_candidate'):
    part, protocol = cache.data['valid'], cache.data['valid_protocol']
    scores = probability_mixture(base, prior, alpha)
    for role in ('calibration', 'assessment'):
        selected = numpy(protocol[role + '_indices'])
        path = output / f'{prefix}_{role}_predictions.npz'
        temporary = path.with_name(path.name + '.tmp')
        with temporary.open('wb') as handle:
            np.savez_compressed(handle, source_row=numpy(part['source_row'])[selected], y_true=numpy(part['y'])[selected],
                y_score=scores[selected].astype(np.float64), y_prob=scores[selected],
                base_probability=base[selected], prior_probability=prior[selected],
                original_probability=fixed['original'][selected],
                temperature_control_probability=fixed['temperature_control'][selected],
                mixbase_probability=fixed['temperature_control'][selected],
                alpha=np.asarray(alpha, dtype=np.float64),
                format=np.asarray('arda_dti_region_Tbase_predictions_v1'),
                result_kind=np.asarray(result_kind), mixbase_kind=np.asarray(MIXBASE_KIND),
                fallback_kind=np.asarray(FALLBACK_KIND),
                score_kind=np.asarray(SCORE_KIND if result_kind == 'Tbase_candidate' else result_kind),
                cache_sha256=np.asarray(cache.sha256),
                source_rows_sha256=np.asarray(rows_sha(numpy(part['source_row'])[selected])),
                base_temperature_fits_json=np.asarray(json.dumps(fixed['temperature_fits'], allow_nan=False)))
        temporary.replace(path)

def save_checkpoint(path, model, args, behavior, provenance, epoch, trial, temperature_fit, fallback):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    torch.save({'format': FORMAT, 'module_class': 'DrugRegionPrior',
        'state_dict': {name: value.detach().cpu() for name, value in model.state_dict().items()},
        'behavior': behavior, 'arguments': vars(args).copy(), 'provenance': provenance,
        'epoch': epoch, 'selection': trial, 'alpha': trial['alpha'],
        'temperature_fit': temperature_fit, 'prior_temperature': temperature_fit['temperature'],
        'fallback': fallback, 'fallback_kind': FALLBACK_KIND,
        'mixbase_kind': MIXBASE_KIND, 'score_kind': SCORE_KIND,
        'base_temperature_fits': provenance['base_temperature_fits'],
        'temperature_fit_partition': temperature_fit['fit_partition'],
        'selection_partition': 'assessment'}, temporary)
    temporary.replace(path)

def sync(device):
    if str(device).startswith('cuda'):
        torch.cuda.synchronize(device)

def run(args, loaded_cache=None):
    defaults = dict(seed=114514, lr=3e-4, weight_decay=1e-4, batch_size=512, epochs=120, patience=15,
        dropout=.2, hidden_dim=128, num_heads=4, pooling='query', output_gate=False, device='cpu',
        label_smoothing=0., alphas=ALPHAS, cpu_threads=2)
    for name, value in defaults.items():
        if not hasattr(args, name):
            setattr(args, name, value)
    if (args.epochs < 1 or args.patience < 1 or args.batch_size < 1 or args.lr <= 0 or
            not math.isfinite(args.lr) or args.weight_decay < 0 or not 0 <= args.label_smoothing < 1 or
            sorted(set(args.alphas)) != ALPHAS):
        raise ValueError('Invalid region training budget/optimizer/alpha protocol')
    torch.set_num_threads(args.cpu_threads)
    cache = load_cache(args.cache) if loaded_cache is None else loaded_cache
    if not isinstance(cache, RegionCache) or Path(args.cache).resolve() != Path(cache.path) or sha256(args.cache) != cache.sha256:
        raise ValueError('Use load_cache(path) for immutable shared RegionCache; actual disk SHA256 must match')
    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError('Region run output must be a new directory')
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA requested but unavailable')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(args.seed)
    setup_started = time.perf_counter()
    resident, fixed = cache.resident(device), controls(cache, device)
    behavior = dict(fp_dim=1024, protein_dim=1280, hidden_dim=args.hidden_dim, num_heads=args.num_heads,
                    dropout=args.dropout, pooling=args.pooling, output_gate=args.output_gate)
    model = DrugRegionPrior(**behavior).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    part, protocol = cache.data['valid'], cache.data['valid_protocol']
    cal, assess = numpy(protocol['calibration_indices']), numpy(protocol['assessment_indices'])
    mixbase = fixed['temperature_control']
    fallback_trial = {'epoch': 0, 'alpha': 0., 'metrics': fixed['temperature_control_assessment'],
        'delta_vs_strong': {name: fixed['temperature_control_assessment'][name] - fixed['strong_baseline'][name] for name in ('auroc', 'ap')},
        'score': min(fixed['temperature_control_assessment'][name] - fixed['strong_baseline'][name] for name in ('auroc', 'ap')),
        'mean_gain': sum(fixed['temperature_control_assessment'][name] - fixed['strong_baseline'][name] for name in ('auroc', 'ap')) / 2}
    provenance = {'format': FORMAT, 'mixbase_kind': MIXBASE_KIND, 'fallback_kind': FALLBACK_KIND,
        'cache_file': cache.path, 'cache_sha256': cache.sha256, 'cache_metadata': cache.data['metadata'],
        'source_order_proof': cache.audit, 'trainer_source_sha256': sha256(__file__),
        'model_source_sha256': sha256(HERE / 'region_model.py'),
        'base_temperature_fits': fixed['temperature_fits'], 'strong_baseline': fixed['strong_baseline'],
        'base_probability_rule': fixed['probability_rule'],
        'score_kind': SCORE_KIND, 'temperature_fit_partition': 'calibration',
        'selection_partition': 'assessment'}
    identity_temperature = {'temperature': 1., 'fit_partition': 'none; Tbase alpha-zero ignores prior', 'n': 0}
    output.mkdir(parents=True, exist_ok=False)
    args.output = str(output)
    save_checkpoint(output / 'Tbase_best.pt', model, args, behavior, provenance, 0, fallback_trial, identity_temperature, True)
    save_predictions(output, 'Tbase_best', cache, mixbase, mixbase, 0., fixed)
    for name in ('original', 'temperature_control'):
        save_predictions(output, 'Tbase_' + name + '_control', cache, fixed[name], fixed[name], 0., fixed,
                         result_kind=name + '_membermean32_control')
    config = {'format': FORMAT, 'mixbase_kind': MIXBASE_KIND, 'fallback_kind': FALLBACK_KIND,
        'arguments': vars(args), 'behavior': behavior, 'provenance': provenance,
        'controls': {key: value for key, value in fixed.items() if key not in ('original', 'temperature_control')},
        'valid_protocol': cache.audit, 'parameter_count': sum(p.numel() for p in model.parameters()),
        'training_seed_role': 'module initialization, train shuffle, dropout only; never changes any source or inner split ID',
        'selection_rule': 'maximize min(delta AUROC,delta AP) versus componentwise max(original,Tcontrol), then mean gain, smaller alpha, earlier epoch; require score>0',
        'early_stop_rule': 'patience on best assessment candidate criterion (including alpha zero)',
        'precision': 'FP32 models/no AMP/no TF32; calibration-only Tcontrol base mean32; alpha zero exactly Tcontrol; FP64 post-ensemble probability mixture',
        'test_records_read': 0, 'setup_seconds': time.perf_counter() - setup_started}
    json_write(output / 'Tbase_config.json', config)
    generator = torch.Generator(device='cpu').manual_seed(args.seed)
    best_trial, selected_best, stale = None, None, 0
    train_seconds = evaluation_seconds = 0.
    completed_epochs = 0
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    with (output / 'Tbase_epochs.jsonl').open('w', encoding='utf-8') as history:
        for epoch in range(1, args.epochs + 1):
            model.train()
            order = torch.randperm(len(resident['train']['y']), generator=generator)
            sync(device); before = time.perf_counter()
            loss_sum = torch.zeros((), device=device)
            for begin in range(0, len(order), args.batch_size):
                selected = order[begin:begin + args.batch_size]
                y = resident['train']['y'].index_select(0, selected.to(device)).long()
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(*inputs(resident, 'train', selected)).float(), y,
                                       label_smoothing=args.label_smoothing)
                loss.backward(); optimizer.step()
                loss_sum += loss.detach() * len(selected)
            sync(device)
            elapsed_train = time.perf_counter() - before
            train_seconds += elapsed_train
            loss_value = float((loss_sum / len(order)).cpu())
            if not math.isfinite(loss_value):
                raise FloatingPointError('Nonfinite region branch training loss')
            before = time.perf_counter()
            logits = predict(model, resident, 'valid', args.batch_size)
            temperature_fit = fit_calibration_temperature(logits[cal], part['y'][cal], part['source_row'][cal])
            prior_probability = positive_prob32(logits, temperature_fit['temperature'], device)
            grid, trial = candidate_grid(part['y'][assess], mixbase[assess], prior_probability[assess],
                                          fixed['strong_baseline'], args.alphas, epoch)
            elapsed_eval = time.perf_counter() - before
            evaluation_seconds += elapsed_eval
            progress = best_trial is None or selection_key(trial) > selection_key(best_trial)
            if progress:
                best_trial = trial
                save_checkpoint(output / 'Tbase_best_trial.pt', model, args, behavior, provenance, epoch, trial, temperature_fit, False)
                save_predictions(output, 'Tbase_best_trial', cache, mixbase, prior_probability, trial['alpha'], fixed)
            if trial['score'] > 0 and (selected_best is None or selection_key(trial) > selection_key(selected_best)):
                selected_best = trial
                save_checkpoint(output / 'Tbase_best.pt', model, args, behavior, provenance, epoch, trial, temperature_fit, False)
                save_predictions(output, 'Tbase_best', cache, mixbase, prior_probability, trial['alpha'], fixed)
            stale = 0 if progress else stale + 1
            completed_epochs = epoch
            record = {'format': FORMAT, 'mixbase_kind': MIXBASE_KIND,
                'epoch': epoch, 'train_loss': loss_value, 'train_seconds': elapsed_train,
                'evaluation_seconds': elapsed_eval, 'train_source_order_sha256': rows_sha(cache.data['train']['source_row'][order]),
                'temperature_fit': temperature_fit, 'alpha_grid': grid,
                'prior_assessment': metrics(part['y'][assess], prior_probability[assess]),
                'prior_calibration': metrics(part['y'][cal], prior_probability[cal]),
                'best_trial': best_trial, 'selected_best': selected_best, 'stale': stale}
            history.write(json.dumps(record, allow_nan=False) + '\n'); history.flush()
            print(json.dumps({'format': FORMAT, 'epoch': epoch, 'loss': loss_value, 'trial': trial,
                              'improved': selected_best is not None, 'stale': stale}), flush=True)
            if stale >= args.patience:
                break
    meta = cache.data['metadata']
    summary = {'format': FORMAT, 'mixbase_kind': MIXBASE_KIND, 'fallback_kind': FALLBACK_KIND,
        'pooling': args.pooling, 'output_gate': args.output_gate, 'seed': args.seed,
        'original_assessment': fixed['original_assessment'], 'temperature_control_assessment': fixed['temperature_control_assessment'],
        'strong_baseline': fixed['strong_baseline'], 'best_trial': best_trial,
        'best_selected': selected_best, 'fallback': selected_best is None, 'improved': selected_best is not None,
        'selected_or_fallback': selected_best if selected_best is not None else fallback_trial,
        'base_temperature_fits': fixed['temperature_fits'],
        'best_checkpoint': str(output / 'Tbase_best.pt'), 'best_trial_checkpoint': str(output / 'Tbase_best_trial.pt'),
        'completed_epochs': completed_epochs, 'epoch_budget': args.epochs, 'test_used': False,
        'cache_sha256': cache.sha256, 'source_order_proof': cache.audit,
        'trainer_source_sha256': provenance['trainer_source_sha256'], 'model_source_sha256': provenance['model_source_sha256'],
        'costs': {'head_train_seconds': train_seconds, 'head_calibration_and_assessment_seconds': evaluation_seconds,
                  'setup_seconds': config['setup_seconds'], 'feature_build_seconds': meta.get('feature_build_seconds'),
                  'prior_backbone_training_cost': meta.get('prior_backbone_training_cost'),
                  'existing_teacher_training_included_in_head_seconds': False},
        'peak_allocated_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None,
        'parameter_count': config['parameter_count']}
    json_write(output / 'Tbase_summary.json', summary)
    print(json.dumps(summary, allow_nan=False), flush=True)
    return summary

def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache', required=True); p.add_argument('--output', required=True)
    p.add_argument('--device', default='cpu'); p.add_argument('--seed', type=int, default=114514)
    p.add_argument('--pooling', choices=['global', 'uniform', 'query'], default='query')
    p.add_argument('--output-gate', action='store_true')
    p.add_argument('--lr', type=float, default=3e-4); p.add_argument('--weight-decay', type=float, default=1e-4)
    p.add_argument('--batch-size', type=int, default=512); p.add_argument('--epochs', type=int, default=120)
    p.add_argument('--patience', type=int, default=15); p.add_argument('--dropout', type=float, default=.2)
    p.add_argument('--hidden-dim', type=int, default=128); p.add_argument('--num-heads', type=int, default=4)
    p.add_argument('--label-smoothing', type=float, default=0.)
    p.add_argument('--cpu-threads', type=int, default=2)
    return p

def main(argv=None):
    return run(build_parser().parse_args(argv))

if __name__ == '__main__':
    main()
