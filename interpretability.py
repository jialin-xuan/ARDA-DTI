"""Residue attribution, structural contact enrichment and controlled feature occlusion.

Functions operate on caller-supplied models, graph batches and residue mappings.
"""
import hashlib
import math
import numpy as np

def text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def combine_scores(sequence_magnitude, graph_magnitude):
    arrays = [np.asarray(x, dtype=float) for x in (sequence_magnitude, graph_magnitude)]
    if arrays[0].ndim != 1 or arrays[0].shape != arrays[1].shape:
        raise ValueError("Per-view scores must be equal-length vectors")
    if any(not np.all(np.isfinite(x)) or np.any(x < 0) for x in arrays):
        raise ValueError("Invalid attribution magnitudes")
    masses = [float(x.sum()) for x in arrays]
    if any(mass <= 0 for mass in masses):
        raise RuntimeError("A protein view has zero attribution mass; stop rather than invent a ranking")
    return .5 * (arrays[0] / masses[0] + arrays[1] / masses[1])

def contact_ranking(scores, case, top_fraction=.1):
    reference = case["reference_contacts"]
    observed = np.asarray(reference["mapped_observed_positions_1based"], dtype=int)
    contact = {int(r["uniprot_position_1based"]) for r in reference["reference_contact_residues"]}
    if len(observed) != len(set(observed.tolist())) or np.any(observed < 1) or np.any(observed > len(scores)):
        raise ValueError("Invalid observed structure-to-input mapping")
    if not contact or not contact < set(observed.tolist()):
        raise ValueError("Need both contact and noncontact observed residues")
    k = max(1, math.ceil(top_fraction * len(observed)))
    ordered = observed[np.lexsort((observed, -np.asarray(scores)[observed - 1]))]
    top = ordered[:k]
    hits = sum(int(pos) in contact for pos in top)
    prevalence = len(contact) / len(observed)
    return dict(observed_residues=len(observed), contact_residues=len(contact), top_fraction=top_fraction,
                top_k=k, top_k_contact_hits=hits, top_k_precision=hits / k,
                contact_prevalence=prevalence, enrichment_vs_uniform=(hits / k) / prevalence,
                top_positions_1based=top.tolist())

def random_position_sets(case, k, repetitions):
    observed = np.asarray(case["reference_contacts"]["mapped_observed_positions_1based"], dtype=int)
    if not 1 <= k <= len(observed):
        raise ValueError("Invalid occlusion count")
    # The same case/repeat gives the same control positions across modes/folds.
    result = []
    for repeat in range(repetitions):
        seed = 2026 + repeat
        entropy = text_hash(f"{seed}\0{case['target_sequence_sha256']}\0{case['drug_smiles_sha256']}")
        rng = np.random.default_rng(int(entropy[:32], 16))
        result.append((seed, sorted(rng.choice(observed, size=k, replace=False).tolist())))
    return result

def hook_positions(module_name, positions, torch):
    def occlude(module, inputs):
        if len(inputs) != 1:
            raise RuntimeError("Unexpected FeatureMask input signature")
        x = inputs[0]
        axis = 1 if module_name == "mask_1d_prot" else 0
        if (axis == 1 and (x.ndim != 3 or x.shape[0] != 1)) or (axis == 0 and x.ndim != 2):
            raise RuntimeError("Unexpected position-level FeatureMask input layout")
        indices = torch.tensor([p - 1 for p in positions], device=x.device, dtype=torch.long)
        return (x.index_fill(axis, indices, 0.0),)
    return occlude

def attribute(model, data, length, torch):
    leaves, handles = {}, []

    def capture(name):
        def hook(module, inputs):
            if len(inputs) != 1 or name in leaves:
                raise RuntimeError("Expected one FeatureMask call per protein view")
            value = inputs[0].detach().requires_grad_(True)
            leaves[name] = value
            return (value,)
        return hook

    try:
        for name in ("mask_1d_prot", "mask_2d_prot"):
            handles.append(getattr(model, name).register_forward_pre_hook(capture(name)))
        with torch.enable_grad():
            logits = model(data)
            if tuple(logits.shape) != (1, 2):
                raise RuntimeError("Expected one two-class logit pair")
            score = logits[0, 1] - logits[0, 0]
            sequence, graph = leaves["mask_1d_prot"], leaves["mask_2d_prot"]
            if sequence.ndim != 3 or sequence.shape[0] != 1 or sequence.shape[1] < length:
                raise RuntimeError("Target is truncated or sequence embedding layout changed")
            if graph.ndim != 2 or graph.shape[0] != length:
                raise RuntimeError("Graph residues cannot be mapped one-to-one to the input sequence")
            gradients = torch.autograd.grad(score, (sequence, graph), allow_unused=False)
            products = [(sequence * gradients[0])[0, :length], graph * gradients[1]]
            signed = [x.sum(dim=-1).detach().cpu().numpy() for x in products]
            magnitude = [x.abs().sum(dim=-1).detach().cpu().numpy() for x in products]
            probability = float(torch.softmax(logits, dim=1)[0, 1].detach().cpu())
            margin = float(score.detach().cpu())
        combined = combine_scores(*magnitude)
        return probability, margin, signed, magnitude, combined
    finally:
        for handle in handles:
            handle.remove()

def occluded_prediction(model, data, positions, torch):
    handles = []
    try:
        for name in ("mask_1d_prot", "mask_2d_prot"):
            handles.append(getattr(model, name).register_forward_pre_hook(hook_positions(name, positions, torch)))
        with torch.no_grad():
            logits = model(data)
            return float(torch.softmax(logits, dim=1)[0, 1].cpu()), float((logits[0, 1] - logits[0, 0]).cpu())
    finally:
        for handle in handles:
            handle.remove()

def occlusion_input(x, module_name, case_index, graph_indices, positions, torch):
    """Change only selected positions of the target pair in an otherwise intact batch."""
    if not positions or min(positions) < 1 or max(positions) > len(graph_indices):
        raise ValueError("Invalid target residue positions")
    selected = torch.tensor([p - 1 for p in positions], dtype=torch.long, device=x.device)
    result = x.clone()
    if module_name == "mask_1d_prot":
        if x.ndim != 3 or not 0 <= case_index < x.shape[0] or x.shape[1] < len(graph_indices):
            raise RuntimeError("Unexpected batched sequence activation layout")
        result[case_index, selected, :] = 0.0
    else:
        if module_name != "mask_2d_prot" or x.ndim != 2:
            raise RuntimeError("Unexpected batched graph activation layout")
        target_nodes = torch.tensor(graph_indices, dtype=torch.long, device=x.device)
        result[target_nodes[selected], :] = 0.0
    return result

def attribute_in_batch(model, data, length, case_index, graph_indices, torch):
    leaves, handles = {}, []

    def capture(name):
        def hook(module, inputs):
            if len(inputs) != 1 or name in leaves:
                raise RuntimeError("Expected one FeatureMask call per protein view")
            value = inputs[0].detach().requires_grad_(True)
            leaves[name] = value
            return (value,)
        return hook

    try:
        for name in ("mask_1d_prot", "mask_2d_prot"):
            handles.append(getattr(model, name).register_forward_pre_hook(capture(name)))
        with torch.enable_grad():
            logits = model(data)
            if logits.ndim != 2 or logits.shape[1] != 2 or not 0 <= case_index < logits.shape[0]:
                raise RuntimeError("Unexpected batched two-class logits")
            score = logits[case_index, 1] - logits[case_index, 0]
            sequence, graph = leaves["mask_1d_prot"], leaves["mask_2d_prot"]
            if (sequence.ndim != 3 or sequence.shape[0] != logits.shape[0] or sequence.shape[1] < length
                    or graph.ndim != 2 or graph.shape[0] != data.prot_node_aa.shape[0]
                    or len(graph_indices) != length):
                raise RuntimeError("Cannot map full-batch pre-mask activations to target residues")
            gradients = torch.autograd.grad(score, (sequence, graph), allow_unused=False)
            nodes = torch.tensor(graph_indices, dtype=torch.long, device=graph.device)
            products = [(sequence[case_index, :length] * gradients[0][case_index, :length]),
                        graph[nodes] * gradients[1][nodes]]
            signed = [x.sum(dim=-1).detach().cpu().numpy() for x in products]
            magnitude = [x.abs().sum(dim=-1).detach().cpu().numpy() for x in products]
            # Record whether gradients extend to other pairs; do not assume batch independence.
            seq_case_l1 = float(gradients[0][case_index].abs().sum().detach().cpu())
            seq_all_l1 = float(gradients[0].abs().sum().detach().cpu())
            graph_case_l1 = float(gradients[1][nodes].abs().sum().detach().cpu())
            graph_all_l1 = float(gradients[1].abs().sum().detach().cpu())
            cross_context = dict(
                other_pairs_sequence_gradient_l1_fraction=max(0., seq_all_l1 - seq_case_l1) / seq_all_l1 if seq_all_l1 else None,
                other_pairs_graph_gradient_l1_fraction=max(0., graph_all_l1 - graph_case_l1) / graph_all_l1 if graph_all_l1 else None,
                interpretation="Descriptive batch-context diagnostic; not a diagnosis of the source of the earlier singleton difference")
            probability = float(torch.softmax(logits, dim=1)[case_index, 1].detach().cpu())
            margin = float(score.detach().cpu())
        return probability, margin, signed, magnitude, combine_scores(*magnitude), cross_context
    finally:
        for handle in handles:
            handle.remove()

def occluded_batch_prediction(model, data, case_index, graph_indices, positions, baseline_vector, torch):
    handles = []

    def change(name):
        def hook(module, inputs):
            if len(inputs) != 1:
                raise RuntimeError("Unexpected FeatureMask signature")
            return (occlusion_input(inputs[0], name, case_index, graph_indices, positions, torch),)
        return hook

    try:
        for name in ("mask_1d_prot", "mask_2d_prot"):
            handles.append(getattr(model, name).register_forward_pre_hook(change(name)))
        with torch.no_grad():
            logits = model(data)
            probabilities = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            margin = float((logits[case_index, 1] - logits[case_index, 0]).cpu())
        if not np.all(np.isfinite(probabilities)) or not np.isfinite(margin):
            raise RuntimeError("Nonfinite output after target-only occlusion")
        others = np.arange(len(probabilities)) != case_index
        context_change = float(np.max(np.abs(probabilities[others] - baseline_vector[others]))) if np.any(others) else 0.
        return float(probabilities[case_index]), margin, context_change
    finally:
        for handle in handles:
            handle.remove()
