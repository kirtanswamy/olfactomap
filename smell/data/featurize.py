"""Versioned, stereo-agnostic molecular standardisation and graph features."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors
from torch_geometric.data import Data

RDLogger.DisableLog("rdApp.*")

FEATURE_SCHEMA_VERSION = "olfactomap-graph-v1"
STANDARDISATION_VERSION = "rdkit-canonical-no-stereo-v1"
ELEMENTS = ["C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "Si", "B", "Se"]
DEGREES = [0, 1, 2, 3, 4, 5]
FORMAL_CHARGES = [-2, -1, 0, 1, 2]
HYBRIDIZATIONS = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]
TOTAL_HS = [0, 1, 2, 3, 4]
BOND_TYPES = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]
ATOM_DIM = (len(ELEMENTS) + 1) + (len(DEGREES) + 1) + (len(FORMAL_CHARGES) + 1) + len(HYBRIDIZATIONS) + (len(TOTAL_HS) + 1) + 4
BOND_DIM = len(BOND_TYPES) + 2
GLOBAL_DIM = 10


def strip_stereo_mol(smiles: str) -> Chem.Mol | None:
    """Parse SMILES and remove all stereochemical annotations in one shared path."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    try:
        mol = Chem.MolFromSmiles(smiles.strip())
    except (TypeError, ValueError):
        return None
    if mol is None:
        return None
    Chem.RemoveStereochemistry(mol)
    return mol


def canonical_smiles(smiles: str) -> str | None:
    mol = strip_stereo_mol(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)


def inchi_key(smiles: str) -> str | None:
    mol = strip_stereo_mol(smiles)
    if mol is None:
        return None
    try:
        return Chem.MolToInchiKey(mol)
    except Exception:
        return None


def _one_hot(value: Any, choices: list[Any], include_unknown: bool = True) -> list[float]:
    out = [0.0] * (len(choices) + int(include_unknown))
    try:
        out[choices.index(value)] = 1.0
    except ValueError:
        if include_unknown:
            out[-1] = 1.0
    return out


def atom_features(atom: Chem.Atom) -> list[float]:
    return (
        _one_hot(atom.GetSymbol(), ELEMENTS)
        + _one_hot(atom.GetDegree(), DEGREES)
        + _one_hot(atom.GetFormalCharge(), FORMAL_CHARGES)
        + _one_hot(atom.GetHybridization(), HYBRIDIZATIONS, include_unknown=False)
        + _one_hot(atom.GetTotalNumHs(), TOTAL_HS)
        + [float(atom.GetIsAromatic()), float(atom.IsInRing()), float(atom.IsInRingSize(5)), float(atom.IsInRingSize(6))]
    )


def bond_features(bond: Chem.Bond) -> list[float]:
    # v1 intentionally excludes bond stereo. Width is exactly six.
    return _one_hot(bond.GetBondType(), BOND_TYPES, include_unknown=False) + [
        float(bond.GetIsConjugated()), float(bond.IsInRing())
    ]


def global_features(mol: Chem.Mol) -> list[float]:
    """Fixed-scale descriptors; scaling constants are versioned with this schema."""
    return [
        Descriptors.MolWt(mol) / 300.0,
        Crippen.MolLogP(mol) / 5.0,
        rdMolDescriptors.CalcTPSA(mol) / 100.0,
        rdMolDescriptors.CalcNumRotatableBonds(mol) / 10.0,
        rdMolDescriptors.CalcNumHBD(mol) / 5.0,
        rdMolDescriptors.CalcNumHBA(mol) / 5.0,
        rdMolDescriptors.CalcNumRings(mol) / 4.0,
        rdMolDescriptors.CalcNumAromaticRings(mol) / 3.0,
        rdMolDescriptors.CalcFractionCSP3(mol),
        mol.GetNumHeavyAtoms() / 25.0,
    ]


def mol_to_data(smiles: str, y: np.ndarray | list[float] | None = None) -> Data | None:
    """Convert any accepted SMILES to the canonical v1 stereo-agnostic graph."""
    mol = strip_stereo_mol(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    x = torch.tensor([atom_features(atom) for atom in mol.GetAtoms()], dtype=torch.float32)
    src: list[int] = []
    dst: list[int] = []
    attrs: list[list[float]] = []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        feature = bond_features(bond)
        src.extend([i, j])
        dst.extend([j, i])
        attrs.extend([feature, feature])
    if not src:
        src, dst, attrs = [0], [0], [[0.0] * BOND_DIM]
    graph = Data(
        x=x,
        edge_index=torch.tensor([src, dst], dtype=torch.long),
        edge_attr=torch.tensor(attrs, dtype=torch.float32),
        u=torch.tensor([global_features(mol)], dtype=torch.float32),
        smiles=Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False),
    )
    if y is not None:
        target = np.asarray(y, dtype=np.float32).reshape(1, -1)
        if not np.isfinite(target).all():
            raise ValueError("Targets must be finite.")
        graph.y = torch.tensor(target, dtype=torch.float32)
    return graph
