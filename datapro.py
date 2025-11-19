import numpy as np
from scipy.sparse import coo_matrix
import os
import torch
import csv
import torch.utils.data.dataset as Dataset


def dense2sparse(matrix: np.ndarray):
    mat_coo = coo_matrix(matrix)
    edge_idx = np.vstack((mat_coo.row, mat_coo.col))
    return edge_idx, mat_coo.data


def loading_data(param):

    ratio = float(param.ratio)
    path = os.path.join(param.datapath, 'circRNA_miRNA_matrix.csv')
    md_matrix = np.loadtxt(path, dtype=np.int8, delimiter=',')

    rng = np.random.default_rng(seed=42)
    pos = np.argwhere(md_matrix == 1)
    neg = np.argwhere(md_matrix == 0)

    n_pos = len(pos)
    pos = rng.permutation(pos)
    neg = rng.choice(neg, n_pos, replace=False)

    split = int(n_pos * ratio)
    test_pos, test_neg = pos[:split], neg[:split]
    train_pos, train_neg = pos[split:], neg[split:]

    def make_edges(pos_arr, neg_arr):
        edges = np.vstack((pos_arr, neg_arr)).astype(np.int64, copy=False)
        labels = np.concatenate((np.ones(len(pos_arr)), np.zeros(len(neg_arr))), dtype=np.float32)
        return edges, labels

    train_edges, train_labels = make_edges(train_pos, train_neg)
    test_edges, test_labels = make_edges(test_pos, test_neg)

    return {
        'train_Edges': train_edges,
        'train_Labels': train_labels,
        'test_Edges': test_edges,
        'test_Labels': test_labels,
        'true_md': md_matrix
    }


def read_csv(path):
    with open(path, 'r', newline='') as csv_file:
        reader = csv.reader(csv_file)
        md_data = [[float(i) for i in row] for row in reader]
        return torch.tensor(md_data, dtype=torch.float32)


def get_edge_index(matrix: torch.Tensor) -> torch.LongTensor:
    idx = (matrix != 0).nonzero(as_tuple=False).t()
    return idx.long()


def Simdata_pro(param):
    dataset = {}
    files = {
        'mm_s': 'circ_seq_similarity.csv',
        'dd_t': 'circ_exp_similarity.csv',
        'mm_f': 'circ_str_similarity.csv',
        'dd_s': 'mi_exp_similarity.csv',
        'mm_g': 'mi_seq_similarity.csv',
        'dd_g': 'mi_str_similarity.csv'
    }
    for key, fname in files.items():
        mat = read_csv(os.path.join(param.datapath, fname))
        dataset[key] = {'data_matrix': mat, 'edges': get_edge_index(mat)}
    return dataset


class CVEdgeDataset(Dataset.Dataset):
    def __init__(self, edges, labels):
        self.Data = edges
        self.Label = labels

    def __len__(self):
        return len(self.Label)

    def __getitem__(self, index):
        return self.Data[index], self.Label[index]
