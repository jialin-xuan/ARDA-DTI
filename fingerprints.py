"""Content-only Morgan bit fingerprints for an optional chemical-prior branch.

No data labels, pretrained encoders, or network downloads are used. A cache
instance fixes radius/size/chirality for all splits. RDKit is imported only
when this optional cache is instantiated.
"""
from __future__ import annotations

import numpy as np

SUPPORTED_FINGERPRINT_DIMS = (1024, 2048)


class MorganFingerprintCache:
    """Cache one float32 [1,D] bit vector per unique input SMILES content.

    Entries are read-only by convention: downstream code must not mutate the
    returned arrays. Equivalent SMILES produce the same Morgan vector even if
    their raw strings occupy separate entries.
    """
    def __init__(self, n_bits=1024, radius=2):
        if n_bits not in SUPPORTED_FINGERPRINT_DIMS:
            raise ValueError("Morgan fingerprint dimension must be 1024 or 2048")
        if not isinstance(radius, int) or radius < 0:
            raise ValueError("Morgan fingerprint radius must be a nonnegative integer")
        from rdkit import Chem, DataStructs, rdBase
        from rdkit.Chem import rdFingerprintGenerator
        self.n_bits, self.radius = int(n_bits), int(radius)
        self._chem, self._data_structs = Chem, DataStructs
        self._generator = rdFingerprintGenerator.GetMorganGenerator(
            radius=self.radius, fpSize=self.n_bits, includeChirality=True)
        self._cache = {}
        self.configuration = {
            "enabled": True, "algorithm": "RDKit Morgan bit fingerprint",
            "dim": self.n_bits, "radius": self.radius, "include_chirality": True,
            "rdkit_version": rdBase.rdkitVersion,
            "cache_key": "exact SMILES content; fixed parameters per cache",
            "uses_labels": False, "uses_pretrained_weights": False,
        }

    def __len__(self):
        return len(self._cache)

    def get(self, smiles):
        if not isinstance(smiles, str) or not smiles.strip():
            raise ValueError("Morgan fingerprint requires a nonempty SMILES string")
        if smiles not in self._cache:
            mol = self._chem.MolFromSmiles(smiles)
            if mol is None or mol.GetNumAtoms() == 0:
                raise ValueError(f"Cannot generate Morgan fingerprint from invalid SMILES: {smiles!r}")
            bits = self._generator.GetFingerprint(mol)
            values = np.zeros(self.n_bits, dtype=np.float32)
            self._data_structs.ConvertToNumpyArray(bits, values)
            self._cache[smiles] = values.reshape(1, -1)
        return self._cache[smiles]


def morgan_fingerprint(smiles, n_bits=1024, radius=2):
    """One-shot helper; use MorganFingerprintCache to share work across rows."""
    return MorganFingerprintCache(n_bits=n_bits, radius=radius).get(smiles)
