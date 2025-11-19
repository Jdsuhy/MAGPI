import time
import torch
import random
import numpy as np
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.ensemble import GradientBoostingClassifier, AdaBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, RandomizedSearchCV
from sklearn.neural_network import MLPClassifier
from sklearn import metrics

import xgboost as xgb
import catboost as cb
from joblib import Parallel, delayed


# -------- 评估指标 --------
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


# -------- 基学习器 --------
def create_base_learners():
    return [
        RandomForestClassifier(n_estimators=200, max_depth=None, n_jobs=-1),
        GradientBoostingClassifier(n_estimators=200),
        AdaBoostClassifier(n_estimators=200),
        xgb.XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=6,
                          subsample=0.8, colsample_bytree=0.8, n_jobs=-1,
                          tree_method="hist", device="cpu"),
        cb.CatBoostClassifier(iterations=600, learning_rate=0.05, depth=6, verbose=0),
        MLPClassifier(hidden_layer_sizes=(256,), activation='relu', solver='adam', max_iter=200)
    ]


def create_param_distributions():
    return {
        'RandomForest': {'n_estimators': [200, 400, 800], 'max_depth': [None, 10, 20, 30], 'min_samples_split': [2, 5, 10]},
        'GradientBoosting': {'n_estimators': [100, 200, 300], 'learning_rate': [0.03, 0.05, 0.1], 'max_depth': [3, 5, 7]},
        'AdaBoost': {'n_estimators': [100, 200, 400], 'learning_rate': [0.03, 0.05, 0.1, 0.2]},
        'XGBoost': {'n_estimators': [200, 400, 800], 'learning_rate': [0.03, 0.05, 0.1], 'max_depth': [4, 6, 8],
                    'subsample': [0.7, 0.8, 0.9], 'colsample_bytree': [0.7, 0.8, 0.9]},
        'CatBoost': {'iterations': [300, 600, 900], 'learning_rate': [0.03, 0.05, 0.1], 'depth': [4, 6, 8]},
        'MLP': {'hidden_layer_sizes': [(128,), (256,), (384,)], 'activation': ['relu', 'tanh'], 'solver': ['adam']}
    }



def _tune_one(model, name, X, y, param_dist):
    rs = RandomizedSearchCV(model, param_distributions=param_dist[name], n_iter=10, cv=2,
                            scoring='accuracy', verbose=0, n_jobs=-1)
    rs.fit(X, y)
    return rs.best_estimator_


# -------- 训练/验证 --------
def train_test(simData, train_data, param, state):
    train_edges = train_data['train_Edges']
    train_labels = train_data['train_Labels']
    test_edges = train_data['test_Edges']
    test_labels = train_data['test_Labels']

    kfolds = param.kfold
    kf = KFold(n_splits=kfolds, shuffle=True)  #

    base_learners = create_base_learners()
    param_dist = create_param_distributions()

    valid_metric = []

    if state == 'valid':
        for fold, (train_idx, valid_idx) in enumerate(kf.split(train_edges), 1):
            print(f'################ Fold {fold} of {kfolds} ################')

            names = ['RandomForest', 'GradientBoosting', 'AdaBoost', 'XGBoost', 'CatBoost', 'MLP']
            tuned_learners = Parallel(n_jobs=len(base_learners))(
                delayed(_tune_one)(m, n, train_edges[train_idx], train_labels[train_idx], param_dist)
                for m, n in zip(base_learners, names)
            )

            estimators = [(f'learner_{i}', m) for i, m in enumerate(tuned_learners)]
            stacking_clf = StackingClassifier(
                estimators=estimators,
                final_estimator=LogisticRegression(max_iter=1000, solver='lbfgs')
            )
            stacking_clf.fit(train_edges[train_idx], train_labels[train_idx])

            print("----- validating -----")
            valid_score = stacking_clf.predict_proba(train_edges[valid_idx])[:, 1]
            valid_label = train_labels[valid_idx]
            metric = get_metrics(valid_score, valid_label)
            valid_metric.append(metric)

    else:
        print("----- testing -----")
        names = ['RandomForest', 'GradientBoosting', 'AdaBoost', 'XGBoost', 'CatBoost', 'MLP']
        tuned_learners = Parallel(n_jobs=len(base_learners))(
            delayed(_tune_one)(m, n, train_edges, train_labels, param_dist)
            for m, n in zip(base_learners, names)
        )

        estimators = [(f'learner_{i}', m) for i, m in enumerate(tuned_learners)]
        stacking_clf = StackingClassifier(
            estimators=estimators,
            final_estimator=LogisticRegression(max_iter=1000, solver='lbfgs')
        )
        stacking_clf.fit(train_edges, train_labels)

        test_score = stacking_clf.predict_proba(test_edges)[:, 1]
        test_label = test_labels
        _ = get_metrics(test_score, test_label)

    if valid_metric:
        print(np.array(valid_metric))
        cv_metric = np.mean(valid_metric, axis=0)
        print_met(cv_metric)

    return kfolds
