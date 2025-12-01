# Table 1
import torch
from torch import nn
from otherlayers import *
import numpy as np
from torch_geometric.nn import GCNConv
import torch.nn.functional as F


class MAGPI (nn.Module):
    def __init__(self, m_emd, d_emd, mdi):
        super(MAGPI, self).__init__()
        self.Xm = m_emd
        self.Xd = d_emd
        self.md_supernode = mdi

    def forward(self, sim_data, train_data):
        Em = self.Xm(sim_data)
        Ed = self.Xd(sim_data)
        mFea, dFea = pro_data(train_data, Em, Ed)
        pre_asso = self.md_supernode(mFea, dFea)
        return pre_asso


def pro_data(data, em, ed):
    edgeData = torch.as_tensor(data, dtype=torch.long).t()
    m_index = edgeData[0]
    d_index = edgeData[1]
    Em = torch.index_select(em, 0, m_index)
    Ed = torch.index_select(ed, 0, d_index)
    return Em, Ed


class EmbeddingM(nn.Module):
    def __init__(self, args):
        super(EmbeddingM, self).__init__()
        self.args = args
        # 使用 GCNConv 替代 SAGEConv
        self.gcn_x1_f = GCNConv(self.args.fm, self.args.fm)
        self.gcn_x2_f = GCNConv(self.args.fm, self.args.fm)
        self.gcn_x1_s = GCNConv(self.args.fm, self.args.fm)
        self.gcn_x2_s = GCNConv(self.args.fm, self.args.fm)
        self.gcn_x1_g = GCNConv(self.args.fm, self.args.fm)
        self.gcn_x2_g = GCNConv(self.args.fm, self.args.fm)

        C = self.args.view * self.args.gcn_layers
        self.fc1_se = nn.Linear(C, C // 4)
        self.fc2_se = nn.Linear(C // 4, C)
        self.sigmoid_se = nn.Sigmoid()

    def forward(self, data):
        device = next(self.parameters()).device
        miRNA_number = len(data['mm_f']['data_matrix'])
        x_m = torch.empty(miRNA_number, self.args.fm, device=device)
        nn.init.normal_(x_m, std=0.02)


        e_f = data['mm_f']['edges'].to(device)
        e_s = data['mm_s']['edges'].to(device)
        e_g = data['mm_g']['edges'].to(device)


        x_m_f2 = F.relu(self.gcn_x2_f(F.relu(self.gcn_x1_f(x_m, e_f)), e_f))
        x_m_s2 = F.relu(self.gcn_x2_s(F.relu(self.gcn_x1_s(x_m, e_s)), e_s))
        x_m_g2 = F.relu(self.gcn_x2_g(F.relu(self.gcn_x1_g(x_m, e_g)), e_g))


        XM = torch.cat((x_m_f2, x_m_s2, x_m_g2), 1).t()   # [3*fm, N]
        XM = XM.view(1, self.args.view, self.args.fm, -1)

        se_weight = XM.mean(dim=(2, 3), keepdim=False)    # [1, C]
        se_weight = F.relu(self.fc1_se(se_weight))
        se_weight = self.sigmoid_se(self.fc2_se(se_weight))  # [1, C]
        se_weight = se_weight.view(1, -1, 1, 1)
        XM_se = F.relu(XM * se_weight)

        x = XM_se.mean(dim=1)  # [1, fm, N]
        x = x.view(self.args.fm, miRNA_number).t()
        return x



class EmbeddingD(nn.Module):
    def __init__(self, args):
        super(EmbeddingD, self).__init__()
        self.args = args
        self.gcn_y1_t = GCNConv(self.args.fd, self.args.fd)
        self.gcn_y2_t = GCNConv(self.args.fd, self.args.fd)
        self.gcn_y1_s = GCNConv(self.args.fd, self.args.fd)
        self.gcn_y2_s = GCNConv(self.args.fd, self.args.fd)
        self.gcn_y1_g = GCNConv(self.args.fd, self.args.fd)
        self.gcn_y2_g = GCNConv(self.args.fd, self.args.fd)

        C = self.args.view * self.args.gcn_layers
        self.fc1_se = nn.Linear(C, C // 4)
        self.fc2_se = nn.Linear(C // 4, C)
        self.sigmoid_se = nn.Sigmoid()

    def forward(self, data):
        device = next(self.parameters()).device
        disease_number = len(data['dd_t']['data_matrix'])
        x_d = torch.empty(disease_number, self.args.fd, device=device)
        nn.init.normal_(x_d, std=0.02)

        e_t = data['dd_t']['edges'].to(device)
        e_s = data['dd_s']['edges'].to(device)
        e_g = data['dd_g']['edges'].to(device)

        y_d_t2 = F.relu(self.gcn_y2_t(F.relu(self.gcn_y1_t(x_d, e_t)), e_t))
        y_d_s2 = F.relu(self.gcn_y2_s(F.relu(self.gcn_y1_s(x_d, e_s)), e_s))
        y_d_g2 = F.relu(self.gcn_y2_g(F.relu(self.gcn_y1_g(x_d, e_g)), e_g))

        YD = torch.cat((y_d_t2, y_d_s2, y_d_g2), 1).t()  # [3*fd, N]
        YD = YD.view(1, self.args.view, self.args.fd, -1)

        se_weight = YD.mean(dim=(2, 3), keepdim=False)
        se_weight = F.relu(self.fc1_se(se_weight))
        se_weight = self.sigmoid_se(self.fc2_se(se_weight))
        se_weight = se_weight.view(1, -1, 1, 1)
        YD_se = F.relu(YD * se_weight)

        y = YD_se.mean(dim=1)
        y = y.view(self.args.fd, disease_number).t()
        return y


class GATLayer(nn.Module):

    def __init__(self, in_features, out_features, dropout=0.6, alpha=0.2):
        super(GATLayer, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.dropout = dropout
        self.alpha = alpha
        self.W = nn.Parameter(torch.empty(size=(in_features, out_features)))
        nn.init.xavier_uniform_(self.W.data, gain=1.414)
        self.a = nn.Parameter(torch.empty(size=(2 * out_features, 1)))
        nn.init.xavier_uniform_(self.a.data, gain=1.414)

    def forward(self, h, adj):
        Wh = torch.matmul(h, self.W)
        e = self._calculate_attention(Wh, adj)
        attention = F.softmax(e, dim=1)
        h_new = torch.matmul(attention, Wh)
        return h_new

    def _calculate_attention(self, Wh, adj):
        Wh_1 = Wh.repeat(1, Wh.shape[0]).view(Wh.shape[0], -1, Wh.shape[1])
        Wh_2 = Wh.repeat(Wh.shape[0], 1).view(Wh.shape[0], -1, Wh.shape[1])
        e = torch.cat([Wh_1, Wh_2], dim=-1)
        e = e.view(e.shape[0], e.shape[1], -1)
        e = e @ self.a
        e = e.squeeze(-1)
        return e


class MDI_Contrastive(nn.Module):

    def __init__(self, param):
        super(MDI_Contrastive, self).__init__()
        self.inSize = param.inSize
        self.outSize = param.outSize
        self.gatlayers = getattr(param, 'gat_layers', 1)
        self.device = param.device
        self.nodeNum = param.nodeNum
        self.hdnDropout = param.hdnDropout
        self.fcDropout = param.fcDropout
        self.maskMDI = param.maskMDI
        self.sigmoid = nn.Sigmoid()
        self.relu1 = nn.ReLU()
        self.relu2 = nn.LeakyReLU()

        self.nodeEmbedding = BnodeEmbedding(
            torch.tensor(np.random.normal(size=(max(self.nodeNum, 0), self.inSize)), dtype=torch.float32),
            dropout=self.hdnDropout).to(self.device)

        self.nodeGAT = GATLayer(self.inSize, self.outSize, dropout=self.hdnDropout).to(self.device)
        self.fcLinear = MLP(self.outSize, 1, dropout=self.fcDropout, actFunc=self.relu1).to(self.device)
        self.temperature = getattr(param, 'temperature', 0.1)

    def forward(self, em, ed):
        xm = em.unsqueeze(1)
        xd = ed.unsqueeze(1)

        if self.nodeNum > 0:
            node = self.nodeEmbedding.dropout2(
                self.nodeEmbedding.dropout1(self.nodeEmbedding.embedding.weight)
            ).repeat(len(xd), 1, 1)

            node = torch.cat([xm, xd, node], dim=1)

            nodeDist = torch.cdist(node, node, p=2)
            cosNode = 1 / (1 + nodeDist)
            cosNode = self.relu2(cosNode)

            eye = torch.eye(node.shape[1], dtype=torch.float32, device=node.device).repeat(len(xm), 1, 1)
            cosNode = cosNode * (1 - eye) + eye

            if self.maskMDI:
                cosNode[:, 0, 1] = cosNode[:, 1, 0] = 0

            D = torch.eye(node.shape[1], dtype=torch.float32, device=node.device).repeat(len(xm), 1, 1)
            D[:, range(node.shape[1]), range(node.shape[1])] = 1 / (torch.sum(cosNode, dim=2) ** 0.5)
            pL = torch.matmul(torch.matmul(D, cosNode), D)

            node_embed = self.nodeGAT(node, pL)
        else:
            node_embed = (xm * xd).squeeze(dim=1)

        node_embed = self.fcLinear(node_embed)
        return node_embed

    def contrastive_loss(self, node_embed_1, node_embed_2):
        z1 = F.normalize(node_embed_1, dim=-1)
        z2 = F.normalize(node_embed_2, dim=-1)
        logits = torch.matmul(z1, z2.t()) / self.temperature
        labels = torch.arange(z1.size(0), device=z1.device)
        return F.cross_entropy(logits, labels)


# Table 2
import os
import time
import random
import numpy as np
import pandas as pd
from collections import defaultdict
from scipy.sparse.csgraph import connected_components
import torch

from datapro import Simdata_pro, loading_data
from train import train_test
from main import Config


def load_similarity_matrix(path):
    """Load CSV similarity matrix with index column as IDs. Return (ids_list, numpy_matrix)."""
    df = pd.read_csv(path, index_col=0)
    ids = list(df.index.astype(str))
    mat = df.values.astype(float)
    return ids, mat

def id_to_index_map(ids):
    return {id_: i for i, id_ in enumerate(ids)}

def build_pair_index_maps(pairs):
    """
    pairs: pandas.DataFrame with columns ['miRNA','circRNA','label'] (ids are strings or ints)
    returns maps:
        circ_to_pair_idxs, mi_to_pair_idxs
    """
    circ_to_idxs = defaultdict(list)
    mi_to_idxs = defaultdict(list)
    for idx, row in pairs.iterrows():
        c = str(row['circRNA'])
        m = str(row['miRNA'])
        circ_to_idxs[c].append(idx)
        mi_to_idxs[m].append(idx)
    return circ_to_idxs, mi_to_idxs

def cluster_by_threshold(sim_mat, ids, threshold):
    """
    Build adjacency where sim >= threshold, then find connected components.
    Return dict id -> cluster_id and list of clusters (each cluster is list of ids).
    """
    # binary adjacency
    adj = (sim_mat >= threshold).astype(int)
    n_comp, labels = connected_components(csgraph=adj, directed=False, connection='undirected')
    id2cluster = {ids[i]: int(labels[i]) for i in range(len(ids))}
    clusters = defaultdict(list)
    for id_, c in id2cluster.items():
        clusters[c].append(id_)
    cluster_list = list(clusters.values())
    return id2cluster, cluster_list

def restrict_similarity_to_train(full_ids, full_mat, train_ids):
    """
    Given full list of ids & full matrix, return submatrix and mapping for train_ids.
    If some train_ids not in full_ids, they are ignored and a warning printed.
    """
    full_id_to_idx = id_to_index_map(full_ids)
    valid_train_ids = [t for t in train_ids if t in full_id_to_idx]
    if len(valid_train_ids) < len(train_ids):
        missing = set(train_ids) - set(valid_train_ids)
        print(f"Warning: {len(missing)} train ids not found in full ids and will be ignored: {list(missing)[:10]}")
    if len(valid_train_ids) == 0:
        return [], np.zeros((0,0)), {}
    idxs = [full_id_to_idx[t] for t in valid_train_ids]
    submat = full_mat[np.ix_(idxs, idxs)]
    new_index = {tid: i for i, tid in enumerate(valid_train_ids)}
    return valid_train_ids, submat, new_index

def compute_ci95(arr):
    """arr: 1D numpy of metric across folds. Return (mean, std, (low,high)) using t-95%."""
    import scipy.stats as st
    if len(arr) == 0:
        return (np.nan, np.nan, (np.nan, np.nan))
    mean = np.mean(arr)
    std = np.std(arr, ddof=1) if len(arr) > 1 else 0.0
    n = len(arr)
    if n > 1:
        se = std / np.sqrt(n)
        h = se * st.t.ppf(0.975, df=n-1)
        return (mean, std, (mean - h, mean + h))
    else:
        return (mean, std, (mean, mean))


def run_entity_disjoint_experiments(
    param,
    pairs_csv = './datasets/mi_circ_pairs.csv',
    mi_seq_csv = './datasets/mi_seq_similarity.csv',
    mi_str_csv = './datasets/mi_str_similarity.csv',
    mi_exp_csv = './datasets/mi_exp_similarity.csv',
    circ_seq_csv = './datasets/circ_seq_similarity.csv',
    circ_str_csv = './datasets/circ_str_similarity.csv',
    circ_exp_csv = './datasets/circ_exp_similarity.csv',
    mode = 'LOMO',               # 'LOMO' or 'LOCO'
    homology_thresholds = [None, 0.8],  # None means plain leave-one, otherwise do cluster-based (per threshold)
    save_dir = './results/entity_disjoint',
    random_seed = 42,
):
    """
    Runs either LOMO or LOCO and (optionally) homology-aware cluster leave-out for each threshold.
    Produces per-fold metrics and summary CSVs.
    """
    os.makedirs(save_dir, exist_ok=True)
    random.seed(random_seed)
    np.random.seed(random_seed)

    # -- load pairs --
    pairs_df = pd.read_csv(pairs_csv)
    # ensure string ids
    pairs_df['miRNA'] = pairs_df['miRNA'].astype(str)
    pairs_df['circRNA'] = pairs_df['circRNA'].astype(str)
    pairs_df['label'] = pairs_df['label'].astype(int)

    circ_to_idxs, mi_to_idxs = build_pair_index_maps(pairs_df)

    # -- load similarity matrices as needed --
    print("Loading similarity matrices...")
    mi_ids_seq, mi_seq_mat = load_similarity_matrix(mi_seq_csv)
    _, mi_str_mat = load_similarity_matrix(mi_str_csv)
    _, mi_exp_mat = load_similarity_matrix(mi_exp_csv)

    circ_ids_seq, circ_seq_mat = load_similarity_matrix(circ_seq_csv)
    _, circ_str_mat = load_similarity_matrix(circ_str_csv)
    _, circ_exp_mat = load_similarity_matrix(circ_exp_csv)

    # choose entity list and clusters based on mode
    if mode == 'LOMO':
        entities = sorted(list(mi_to_idxs.keys()))
        sim_mat_for_clustering = mi_seq_mat
        sim_ids_for_clustering = mi_ids_seq
    elif mode == 'LOCO':
        entities = sorted(list(circ_to_idxs.keys()))
        sim_mat_for_clustering = circ_seq_mat
        sim_ids_for_clustering = circ_ids_seq
    else:
        raise ValueError("mode must be 'LOMO' or 'LOCO'")

    all_results = {}  # threshold -> list of per-fold metric vectors
    # metrics per fold are assumed returned from train_test as a list/array [AUC,AUPR,Acc,F1,Recall,Precision,MCC]
    for threshold in homology_thresholds:
        print(f"\n=== Running mode={mode} ; homology_threshold={threshold} ===")
        fold_results = []
        fold_infos = []
        # if threshold is None -> ordinary leave-one-entity-out (each entity as held out)
        if threshold is None:
            held_groups = [[e] for e in entities]
        else:
            # build clusters from sim_mat_for_clustering & sim_ids_for_clustering using threshold
            id2cluster, clusters = cluster_by_threshold(sim_mat_for_clustering, sim_ids_for_clustering, threshold)
            # map clusters to entity ids present in our pairs (entities may be subset of sim_ids)
            # clusters is list of lists of ids; we restrict cluster to IDs that are in 'entities'
            clusters_filtered = []
            for cluster in clusters:
                cluster_in_entities = [cid for cid in cluster if cid in set(entities)]
                if len(cluster_in_entities) > 0:
                    clusters_filtered.append(cluster_in_entities)
            # some entities in 'entities' might not appear in sim matrix; ensure they are alone clusters
            clustered_entities = set([x for c in clusters_filtered for x in c])
            for e in entities:
                if e not in clustered_entities:
                    clusters_filtered.append([e])
            held_groups = clusters_filtered

        print(f"Total held-out groups (folds) to run: {len(held_groups)}")

        # iterate held groups
        for fold_idx, held_group in enumerate(held_groups, 1):
            t0 = time.time()
            # determine which pair indices are test (any pair where the held entity appears)
            if mode == 'LOMO':
                # held_group are miRNA ids
                test_mask = pairs_df['miRNA'].isin(held_group).values
            else:
                test_mask = pairs_df['circRNA'].isin(held_group).values
            test_pairs = pairs_df[test_mask].copy()
            train_pairs = pairs_df[~test_mask].copy()
            if train_pairs.shape[0] == 0:
                print(f"Skipping fold {fold_idx} because no training pairs remain after holding out {held_group}")
                continue

            # build train-side similarity submatrices (use only train entities)
            train_miRNAs = sorted(train_pairs['miRNA'].unique().tolist())
            train_circs = sorted(train_pairs['circRNA'].unique().tolist())

            # restrict mi matrices
            train_mi_seq_ids, train_mi_seq_mat, mi_map = restrict_similarity_to_train(mi_ids_seq, mi_seq_mat, train_miRNAs)
            _, train_mi_str_mat, _ = restrict_similarity_to_train(mi_ids_seq, mi_str_mat, train_miRNAs)
            _, train_mi_exp_mat, _ = restrict_similarity_to_train(mi_ids_seq, mi_exp_mat, train_miRNAs)
            # restrict circ matrices
            train_circ_seq_ids, train_circ_seq_mat, circ_map = restrict_similarity_to_train(circ_ids_seq, circ_seq_mat, train_circs)
            _, train_circ_str_mat, _ = restrict_similarity_to_train(circ_ids_seq, circ_str_mat, train_circs)
            _, train_circ_exp_mat, _ = restrict_similarity_to_train(circ_ids_seq, circ_exp_mat, train_circs)

            # create simData via Simdata_pro if possible (try), otherwise pack into dict
            simData = None
            try:
                # try to call your Simdata_pro with keyword matrices (many versions support this)
                simData = Simdata_pro(param,
                                      mi_seq=pd.DataFrame(train_mi_seq_mat, index=train_mi_seq_ids, columns=train_mi_seq_ids),
                                      mi_str=pd.DataFrame(train_mi_str_mat, index=train_mi_seq_ids, columns=train_mi_seq_ids),
                                      mi_exp=pd.DataFrame(train_mi_exp_mat, index=train_mi_seq_ids, columns=train_mi_seq_ids),
                                      circ_seq=pd.DataFrame(train_circ_seq_mat, index=train_circ_seq_ids, columns=train_circ_seq_ids),
                                      circ_str=pd.DataFrame(train_circ_str_mat, index=train_circ_seq_ids, columns=train_circ_seq_ids),
                                      circ_exp=pd.DataFrame(train_circ_exp_mat, index=train_circ_seq_ids, columns=train_circ_seq_ids)
                                      )
            except Exception as e:

                simData = {
                    'mi_seq_ids': train_mi_seq_ids,
                    'mi_seq_mat': train_mi_seq_mat,
                    'mi_str_mat': train_mi_str_mat,
                    'mi_exp_mat': train_mi_exp_mat,
                    'circ_seq_ids': train_circ_seq_ids,
                    'circ_seq_mat': train_circ_seq_mat,
                    'circ_str_mat': train_circ_str_mat,
                    'circ_exp_mat': train_circ_exp_mat
                }

            # build train_data dict expected by train_test
            train_data = {
                'train_Edges': train_pairs[['miRNA', 'circRNA']].values,
                'train_Labels': train_pairs['label'].values,
                'test_Edges': test_pairs[['miRNA', 'circRNA']].values,
                'test_Labels': test_pairs['label'].values
            }

            # call train_test (state='test' to evaluate on held pairs). Ensure your train_test uses simData content.
            try:
                metric = train_test(simData, train_data, param, state='test')
            except Exception as e:
                print(f"train_test failed on fold {fold_idx} held={held_group} with error: {e}")
                metric = None

            elapsed = time.time() - t0
            fold_info = {
                'fold_idx': fold_idx,
                'held_group': held_group,
                'n_train_pairs': train_pairs.shape[0],
                'n_test_pairs': test_pairs.shape[0],
                'metric': metric,
                'elapsed_s': elapsed
            }
            fold_results.append(fold_info)
            if fold_idx % 50 == 0:
                print(f"Processed {fold_idx}/{len(held_groups)} folds...")

        metric_rows = []
        fold_rows = []
        for fr in fold_results:
            if fr['metric'] is None:
                continue
            # metric may be list-like or numpy array of length 7 (AUC,...,MCC)
            vec = np.asarray(fr['metric'], dtype=float)
            if vec.size != 7:
                # if train_test printed metrics but returned something else (e.g., kfold int), try to skip
                print(f"Warning: fold {fr['fold_idx']} returned metric of shape {vec.shape}, skipping")
                continue
            metric_rows.append(vec)
            fold_rows.append(fr)
        if len(metric_rows) == 0:
            print(f"No valid folds for threshold={threshold}, skipping summary save.")
            all_results[threshold] = []
            continue
        metrics_array = np.vstack(metric_rows)  # shape (n_folds, 7)
        colnames = ['AUC','AUPR','Accuracy','F1_score','Recall','Precision','MCC']
        metrics_df = pd.DataFrame(metrics_array, columns=colnames)
        # per-column statistics
        summary = {}
        for col in colnames:
            mean, std, (low, high) = compute_ci95(metrics_df[col].values)
            summary[col] = {'mean': mean, 'std': std, 'ci95_low': low, 'ci95_high': high}
        # save per-fold and summary CSV
        thr_name = f"th{threshold}" if threshold is not None else "plain"
        metrics_df.to_csv(os.path.join(save_dir, f"{mode}_{thr_name}_per_fold_metrics.csv"), index=False)
        summary_df = pd.DataFrame({k: [v['mean'], v['std'], v['ci95_low'], v['ci95_high']] for k,v in summary.items()},
                                  index=['mean','std','ci95_low','ci95_high']).T
        summary_df.to_csv(os.path.join(save_dir, f"{mode}_{thr_name}_summary.csv"))
        print(f"Saved results for threshold={threshold} -> {os.path.join(save_dir, f'{mode}_{thr_name}_summary.csv')}")
        all_results[threshold] = {'per_fold': metrics_df, 'summary': summary_df, 'fold_infos': fold_rows}

    return all_results


if __name__ == "__main__":
    # prepare Config and run examples
    param = Config()


    res_lomo = run_entity_disjoint_experiments(
        param,
        pairs_csv = './datasets/mi_circ_pairs.csv',
        mi_seq_csv = './datasets/mi_seq_similarity.csv',
        mi_str_csv = './datasets/mi_str_similarity.csv',
        mi_exp_csv = './datasets/mi_exp_similarity.csv',
        circ_seq_csv = './datasets/circ_seq_similarity.csv',
        circ_str_csv = './datasets/circ_str_similarity.csv',
        circ_exp_csv = './datasets/circ_exp_similarity.csv',
        mode = 'LOMO',
        homology_thresholds = [None, 0.8, 0.9],
        save_dir = './results/entity_disjoint',
        random_seed = 42
    )

# Table 3
# FC
import time
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.model_selection import KFold
from sklearn import metrics

def get_metrics(score, label):
    return caculate_metrics(score, label)

def caculate_metrics(pre_score, real_score):
    fpr, tpr, _ = metrics.roc_curve(real_score, pre_score, pos_label=1)
    auc = metrics.auc(fpr, tpr)
    precision_u, recall_u, _ = metrics.precision_recall_curve(real_score, pre_score)
    aupr = metrics.auc(recall_u, precision_u)
    y_cls = (pre_score >= 0.5).astype(np.int32)

    acc = metrics.accuracy_score(real_score, y_cls)
    f1 = metrics.f1_score(real_score, y_cls)
    recall = metrics.recall_score(real_score, y_cls)
    precision = metrics.precision_score(real_score, y_cls)
    mcc = metrics.matthews_corrcoef(real_score, y_cls)

    metric_result = [auc, aupr, acc, f1, recall, precision, mcc]
    print("One epoch metric： ")
    print_met(metric_result)
    return metric_result


def print_met(metric_list):
    print(f'AUC ：{metric_list[0]:.4f} ',
          f'AUPR ：{metric_list[1]:.4f} ',
          f'Accuracy ：{metric_list[2]:.4f} ',
          f'f1_score ：{metric_list[3]:.4f} ',
          f'recall ：{metric_list[4]:.4f} ',
          f'precision ：{metric_list[5]:.4f} ',
          f'MCC ：{metric_list[6]:.4f} \n')

class FCHead(nn.Module):
    def __init__(self, input_dim, hidden_dim=128):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU()
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # 输入 shape: (N, 2d)
        d = x.shape[1] // 2
        x1, x2 = x[:, :d], x[:, d:]

        h1, h2 = self.proj(x1), self.proj(x2)

        # 拼接多种特征交互方式
        fusion = torch.cat([h1, h2, torch.abs(h1 - h2), h1 * h2], dim=1)

        score = self.classifier(fusion).view(-1)
        return score


# -------- 训练/验证 --------
def train_test(simData, train_data, param, state):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_edges = torch.tensor(train_data['train_Edges'], dtype=torch.float32).to(device)
    train_labels = torch.tensor(train_data['train_Labels'], dtype=torch.float32).to(device)
    test_edges = torch.tensor(train_data['test_Edges'], dtype=torch.float32).to(device)
    test_labels = torch.tensor(train_data['test_Labels'], dtype=torch.float32).to(device)

    kfolds = param.kfold
    kf = KFold(n_splits=kfolds, shuffle=True, random_state=42)

    valid_metric = []

    if state == 'valid':
        for fold, (train_idx, valid_idx) in enumerate(kf.split(train_edges), 1):
            print(f'################ Fold {fold} of {kfolds} ################')

            model = FCHead(input_dim=train_edges.shape[1] // 2, hidden_dim=128).to(device)
            optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
            criterion = nn.BCELoss()

            for epoch in range(30):
                model.train()
                optimizer.zero_grad()
                out = model(train_edges[train_idx])
                loss = criterion(out, train_labels[train_idx])
                loss.backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                valid_score = model(train_edges[valid_idx]).cpu().numpy()
                valid_label = train_labels[valid_idx].cpu().numpy()
                metric = get_metrics(valid_score, valid_label)
                valid_metric.append(metric)

    else:
        print("----- testing with Fully Connected Head -----")
        model = FCHead(input_dim=train_edges.shape[1] // 2, hidden_dim=128).to(device)
        optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
        criterion = nn.BCELoss()

        for epoch in range(30):
            model.train()
            optimizer.zero_grad()
            out = model(train_edges)
            loss = criterion(out, train_labels)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            test_score = model(test_edges).cpu().numpy()
            test_label = test_labels.cpu().numpy()
            _ = get_metrics(test_score, test_label)

    if valid_metric:
        print(np.array(valid_metric))
        cv_metric = np.mean(valid_metric, axis=0)
        print_met(cv_metric)

    return kfolds

# Table 4
import time
import torch
import numpy as np
import random
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn import metrics
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


def get_metrics(score, label):
    fpr, tpr, _ = metrics.roc_curve(label, score)
    auc = metrics.auc(fpr, tpr)
    precision_u, recall_u, _ = metrics.precision_recall_curve(label, score)
    aupr = metrics.auc(recall_u, precision_u)
    y_cls = (score >= 0.5).astype(np.int32)
    acc = metrics.accuracy_score(label, y_cls)
    f1 = metrics.f1_score(label, y_cls)
    recall = metrics.recall_score(label, y_cls)
    precision = metrics.precision_score(label, y_cls)
    metric_result = [auc, aupr, acc, f1, recall, precision]
    print(f"AUC:{auc:.4f} AUPR:{aupr:.4f} Acc:{acc:.4f} F1:{f1:.4f} Recall:{recall:.4f} Precision:{precision:.4f}")
    return metric_result

def _edges_to_features(edges: np.ndarray, md_matrix: np.ndarray):
    edges = edges.astype(np.int64)
    m_idx, d_idx = edges[:, 0], edges[:, 1]
    deg_m_all = md_matrix.sum(axis=1)
    deg_d_all = md_matrix.sum(axis=0)
    deg_m, deg_d = deg_m_all[m_idx], deg_d_all[d_idx]
    M, D = md_matrix.shape
    deg_m_norm = deg_m / (D + 1e-9)
    deg_d_norm = deg_d / (M + 1e-9)

    # 非线性组合特征
    deg_mul = deg_m * deg_d
    deg_ratio = deg_m / (deg_d + 1e-9)
    deg_sum = deg_m + deg_d
    deg_diff = np.abs(deg_m - deg_d)
    deg_minmax = np.minimum(deg_m, deg_d) + np.maximum(deg_m, deg_d)

    # 节点索引特征
    i_feat, j_feat = m_idx.astype(np.float32), d_idx.astype(np.float32)

    # 最终特征堆叠
    X = np.stack([
        i_feat, j_feat, deg_m, deg_d, deg_m_norm, deg_d_norm,
        deg_sum, deg_diff, deg_mul, deg_minmax, deg_ratio, deg_ratio ** 2
    ], axis=1).astype(np.float32)

    return X


# ---------------- MLP----------------
def create_mlp_model():
    mlp_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('mlp', MLPClassifier(
            hidden_layer_sizes=(512, 256, 128),
            activation='relu',
            solver='adam',
            alpha=1e-3,
            max_iter=1000,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=20,
            verbose=True
        ))
    ])
    return mlp_pipe



def train_test(simData, train_data, param, state='valid'):

    train_edges = train_data['train_Edges']
    train_labels = train_data['train_Labels']
    test_edges = train_data['test_Edges']
    test_labels = train_data['test_Labels']
    md_matrix = train_data['true_md']

    X_train = _edges_to_features(train_edges, md_matrix)
    X_test = _edges_to_features(test_edges, md_matrix)

    kf = StratifiedKFold(n_splits=param.kfold, shuffle=True)
    mlp_model = create_mlp_model()

    if state == 'valid':
        metrics_all = []
        for fold, (train_idx, valid_idx) in enumerate(kf.split(X_train, train_labels), 1):
            print(f"#### Fold {fold} ####")
            mlp_model.fit(X_train[train_idx], train_labels[train_idx])
            valid_score = mlp_model.predict_proba(X_train[valid_idx])[:, 1]
            valid_label = train_labels[valid_idx]
            metrics_all.append(get_metrics(valid_score, valid_label))
        cv_metric = np.mean(metrics_all, axis=0)
        print("===== Cross-validation average =====")
        print(
            f"AUC:{cv_metric[0]:.4f} AUPR:{cv_metric[1]:.4f} Acc:{cv_metric[2]:.4f} "
            f"F1:{cv_metric[3]:.4f} Recall:{cv_metric[4]:.4f} Precision:{cv_metric[5]:.4f}")
    else:
        mlp_model.fit(X_train, train_labels)
        test_score = mlp_model.predict_proba(X_test)[:, 1]
        _ = get_metrics(test_score, test_labels)

    return mlp_model



