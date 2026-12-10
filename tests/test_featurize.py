import torch
from torch_geometric.data import Batch

from smell.data.featurize import ATOM_DIM, BOND_DIM, GLOBAL_DIM, canonical_smiles, mol_to_data
from smell.models.mpnn import MPNNOdor


def test_invalid_smiles_returns_none():
    assert mol_to_data("not-a-smiles") is None


def test_feature_dimensions():
    graph = mol_to_data("COc1cc(C=O)ccc1O", [1, 0, 0])
    assert graph is not None
    assert graph.x.shape[1] == ATOM_DIM == 41
    assert graph.edge_attr.shape[1] == BOND_DIM == 6
    assert graph.u.shape == (1, GLOBAL_DIM) == (1, 10)
    assert graph.y.shape == (1, 3)


def test_stereochemistry_is_stripped_consistently():
    left_smiles = canonical_smiles("C[C@H](O)C(=O)O")
    right_smiles = canonical_smiles("C[C@@H](O)C(=O)O")
    assert left_smiles == right_smiles
    left_graph = mol_to_data("C[C@H](O)C(=O)O")
    right_graph = mol_to_data("C[C@@H](O)C(=O)O")
    assert left_graph.smiles == right_graph.smiles
    assert torch.equal(left_graph.x, right_graph.x)
    assert torch.equal(left_graph.edge_index, right_graph.edge_index)
    assert torch.equal(left_graph.edge_attr, right_graph.edge_attr)
    assert torch.equal(left_graph.u, right_graph.u)


def test_embedding_is_exactly_256_dimensions():
    graph = mol_to_data("COc1cc(C=O)ccc1O")
    batch = Batch.from_data_list([graph])
    model = MPNNOdor(n_labels=12, projection_dim=256)
    model.eval()
    with torch.no_grad():
        embedding = model.encode(batch)
        logits = model(batch)
    assert embedding.shape == (1, 256)
    assert logits.shape == (1, 12)


def test_graph_level_batch_dimensions():
    graphs = [mol_to_data("CCO", [1, 0]), mol_to_data("c1ccccc1", [0, 1])]
    batch = Batch.from_data_list(graphs)
    assert batch.u.shape == (2, GLOBAL_DIM)
    assert batch.y.shape == (2, 2)
