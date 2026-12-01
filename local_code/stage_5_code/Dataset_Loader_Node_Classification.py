"""Load the instructor's node/link files and generate reproducible splits.

Adapted to the course base class from Jiawei Zhang's provided Stage 5 loader.
Adds deterministic label encoding, row-normalized features, and random splits.
"""
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

from local_code.base_class.dataset import dataset


class Dataset_Loader(dataset):
    def __init__(self, root, name):
        super().__init__(name, 'Citation network node classification')
        self.root = Path(root) / name

    def load(self):
        node_ids, raw_labels, rows = [], [], []
        with (self.root / 'node').open(encoding='utf-8') as file:
            for line in file:
                fields = line.split()
                node_ids.append(fields[0])
                raw_labels.append(fields[-1])
                rows.append(np.asarray(fields[1:-1], dtype=np.float32))
        features = np.stack(rows)
        sums = features.sum(axis=1, keepdims=True)
        features = np.divide(features, sums, out=np.zeros_like(features), where=sums != 0)
        classes = sorted(set(raw_labels))
        mapping = {label: i for i, label in enumerate(classes)}
        labels = np.array([mapping[label] for label in raw_labels], dtype=np.int64)
        id_map = {node: i for i, node in enumerate(node_ids)}
        assert len(id_map) == len(node_ids)
        edges = []
        with (self.root / 'link').open(encoding='utf-8') as file:
            for line in file:
                source, target = line.split()
                edges.append((id_map[source], id_map[target]))
        edge_array = np.asarray(edges, dtype=np.int64)
        n = len(labels)
        adjacency = sp.coo_matrix((np.ones(len(edges), dtype=np.float32), edge_array.T), shape=(n, n)).tocsr()
        adjacency = adjacency.maximum(adjacency.T)
        adjacency.setdiag(0)
        adjacency.eliminate_zeros()
        adjacency.data[:] = 1
        undirected_edges = adjacency.nnz // 2
        adjacency = adjacency + sp.eye(n, dtype=np.float32)
        scale = sp.diags(np.asarray(adjacency.sum(axis=1)).ravel() ** -.5)
        normalized = (scale @ adjacency @ scale).tocoo()
        graph = torch.sparse_coo_tensor(np.stack((normalized.row, normalized.col)),
                                        normalized.data.astype(np.float32), normalized.shape,
                                        check_invariants=True).coalesce()
        self.data = dict(features=torch.from_numpy(features), labels=torch.from_numpy(labels),
                         adjacency=graph, node_ids=node_ids, classes=classes,
                         statistics=dict(nodes=n, features=features.shape[1], classes=len(classes),
                                         directed_input_links=len(edges), undirected_edges=undirected_edges))
        return self.data

    @staticmethod
    def split(labels, name, protocol, seed):
        rng = np.random.default_rng(seed)
        classes = np.unique(labels)
        train, balanced_test = [], []
        test_per_class = 150 if name == 'cora' else 200
        for label in classes:
            candidates = rng.permutation(np.flatnonzero(labels == label))
            train.extend(candidates[:20])
            if protocol == 'course':
                balanced_test.extend(candidates[20:20 + test_per_class])
        used = np.concatenate((train, balanced_test)).astype(np.int64)
        remaining = rng.permutation(np.setdiff1d(np.arange(len(labels)), used))
        val = remaining[:500]
        test = np.asarray(balanced_test, dtype=np.int64) if protocol == 'course' else remaining[500:1500]
        result = dict(train=np.asarray(train, dtype=np.int64), validation=val, test=test)
        combined = np.concatenate(list(result.values()))
        assert len(np.unique(combined)) == len(combined)
        assert np.all(np.bincount(labels[result['train']]) == 20)
        assert len(val) == 500
        assert len(test) == (len(classes) * test_per_class if protocol == 'course' else 1000)
        return result
