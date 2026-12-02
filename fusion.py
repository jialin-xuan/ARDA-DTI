"""Temperature calibration, probability fusion and ranking metrics."""
import hashlib
import math
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import accuracy_score, average_precision_score, precision_score, recall_score, roc_auc_score
try:
    import torch
except ModuleNotFoundError:
    torch = None
ALPHAS = [0., .02, .05, .1, .15, .2, .3, .5, .7, 1.]

def numpy(value):
    return value.detach().cpu().numpy() if torch is not None and torch.is_tensor(value) else np.asarray(value)

def rows_sha(value):
    return hashlib.sha256(numpy(value).astype('<i8', copy=False).tobytes()).hexdigest()

def vector_ids(value, name, upper=None):
    array = numpy(value)
    if (array.ndim != 1 or array.dtype.kind not in 'iu' or not len(array) or array.min() < 0 or
            len(np.unique(array)) != len(array) or (upper is not None and array.max() >= upper)):
        raise ValueError(f'Invalid unique integer {name}')
    return array.astype(np.int64)

def fit_calibration_temperature(logits, labels, source_rows):
    """Copy of the scalar positive-T NLL protocol, only CAL rows enter here."""
    value = numpy(logits).astype(np.float64)
    margin = value[:, 1] - value[:, 0]
    y, rows = numpy(labels), vector_ids(source_rows, 'calibration source rows')
    if y.shape != margin.shape or rows.shape != y.shape or np.unique(y).size != 2 or not np.isin(y, [0, 1]).all() or not np.isfinite(margin).all():
        raise ValueError('Finite aligned both-class calibration rows required')
    def nll(temperature):
        z = margin / temperature
        return float(np.mean(np.logaddexp(0., z) - y * z))
    before = nll(1.)
    result = minimize_scalar(lambda log_t: nll(math.exp(log_t)),
        bounds=(math.log(.01), math.log(100.)), method='bounded', options={'xatol': 1e-8, 'maxiter': 500})
    if not result.success or not math.isfinite(float(result.fun)):
        raise RuntimeError('Calibration temperature fitting failed')
    temperature = math.exp(float(result.x))
    after = nll(temperature)
    fallback = after >= before - 1e-12
    if fallback:
        temperature, after = 1., before
    return {'temperature': temperature, 'calibration_nll_before': before, 'calibration_nll_after': after,
            'fit_partition': 'calibration', 'n': len(y), 'source_rows_sha256': rows_sha(rows),
            'intercept': 0., 'temperature_bounds': [.01, 100.], 'used_identity_fallback': fallback,
            'optimizer': 'scipy bounded log-temperature binary NLL', 'evaluations': int(result.nfev)}

def positive_prob32(logits, temperature=1., device='cpu'):
    if not math.isfinite(float(temperature)) or temperature <= 0:
        raise ValueError('Temperature must be finite and positive')
    value = torch.as_tensor(logits, dtype=torch.float32, device=device)
    return (value / float(temperature)).softmax(-1)[..., 1].cpu().numpy()

def metrics(labels, scores):
    y, p = numpy(labels), np.asarray(scores, dtype=np.float64)
    if y.shape != p.shape or np.unique(y).size != 2 or not np.isfinite(p).all():
        raise ValueError('Aligned finite both-class metric vectors required')
    prediction = p >= .5
    return {'auroc': float(roc_auc_score(y, p)), 'ap': float(average_precision_score(y, p)),
            'accuracy': float(accuracy_score(y, prediction)),
            'precision': float(precision_score(y, prediction, zero_division=0)),
            'recall': float(recall_score(y, prediction, zero_division=0))}

def probability_mixture(base, prior, alpha):
    a, b = np.asarray(base), np.asarray(prior)
    if a.shape != b.shape or not 0 <= alpha <= 1 or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Aligned finite probabilities and alpha in [0,1] required')
    if alpha == 0:
        return a.copy()  # Exact supplied mean32 base; run supplies Tcontrol.
    return (1. - alpha) * a.astype(np.float64) + alpha * b.astype(np.float64)

def candidate_grid(labels, base, prior, strong_baseline, alphas=ALPHAS, epoch=0):
    rows = []
    for alpha in alphas:
        actual = metrics(labels, probability_mixture(base, prior, float(alpha)))
        differences = {key: actual[key] - strong_baseline[key] for key in ('auroc', 'ap')}
        rows.append({'epoch': epoch, 'alpha': float(alpha), 'metrics': actual,
                     'delta_vs_strong': differences, 'score': min(differences.values()),
                     'mean_gain': sum(differences.values()) / 2})
    return rows, max(rows, key=selection_key)

def selection_key(row):
    return (row['score'], row['mean_gain'], -row['alpha'], -row['epoch'])
