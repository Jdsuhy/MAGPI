# entity_disjoint_homology.py
import os
import time
import random
import numpy as np
import pandas as pd
from collections import defaultdict
from scipy.sparse.csgraph import connected_components
import torch

# 依赖：你的工程中的这些模块（请确保可 import）
from datapro import Simdata_pro, loading_data
from train import train_test
from main import Config

# -------------------- 工具函数 --------------------
def load_similarity_matrix(path):

    df = pd.read_csv(path, index_col=0)
    ids = list(df.index.astype(str))
    mat = df.values.astype(float)
    return ids, mat

def id_to_index_map(ids):
    return {id_: i for i, id_ in enumerate(ids)}

def build_pair_index_maps(pairs):


    circ_to_idxs = defaultdict(list)
    mi_to_idxs = defaultdict(list)
    for idx, row in pairs.iterrows():
        c = str(row['circRNA'])
        m = str(row['miRNA'])
        circ_to_idxs[c].append(idx)
        mi_to_idxs[m].append(idx)
    return circ_to_idxs, mi_to_idxs

def cluster_by_threshold(sim_mat, ids, threshold):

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

# -------------------- 主实验函数 --------------------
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

    # Example usage:
    # Run LOMO plain + homology-aware at threshold 0.8 and 0.9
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

    # Run LOCO similarly (uncomment to run)
    # res_loco = run_entity_disjoint_experiments(param, mode='LOCO', homology_thresholds=[None, 0.8])
