#!/usr/bin/env python
# coding: utf-8

# In[ ]:


#!/usr/bin/env python
# coding: utf-8

# PSO Feature Selection with Cross Validation

import warnings
warnings.filterwarnings("ignore", category=UserWarning)
from datetime import datetime

def timer(start_time=None):
    if not start_time:
        start_time = datetime.now()
        return start_time
    else:
        thour, temp_sec = divmod((datetime.now() - start_time).total_seconds(), 3600)
        tmin, tsec = divmod(temp_sec, 60)
        print('\nTime taken: %i hours %i minutes and %s seconds.' % (thour, tmin, round(tsec, 2)))

start_time = timer(None)

# -------------------------------------------------------------------
# Libraries and Helper Functions
# -------------------------------------------------------------------
import numpy as np
from numpy.random import rand
from xgboost import XGBClassifier
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score, log_loss
from sklearn.model_selection import StratifiedKFold
import matplotlib.pyplot as plt

# -----------------------------
# PSO Helper Functions
# -----------------------------
def init_position(lb, ub, N, dim):
    X = np.zeros([N, dim], dtype='float')
    for i in range(N):
        for d in range(dim):
            X[i, d] = lb[0, d] + (ub[0, d] - lb[0, d]) * rand()
    return X

def init_velocity(lb, ub, N, dim):
    V = np.zeros([N, dim], dtype='float')
    Vmax = np.zeros([1, dim], dtype='float')
    Vmin = np.zeros([1, dim], dtype='float')
    for d in range(dim):
        Vmax[0, d] = (ub[0, d] - lb[0, d]) / 2
        Vmin[0, d] = -Vmax[0, d]
    for i in range(N):
        for d in range(dim):
            V[i, d] = Vmin[0, d] + (Vmax[0, d] - Vmin[0, d]) * rand()
    return V, Vmax, Vmin

def binary_conversion(X, thres, N, dim):
    Xbin = np.zeros([N, dim], dtype='int')
    for i in range(N):
        for d in range(dim):
            Xbin[i, d] = 1 if X[i, d] > thres else 0
    return Xbin

def boundary(x, lb, ub):
    return max(lb, min(x, ub))

# -----------------------------
# Fitness Functions
# -----------------------------
def error_rate(xtrain, ytrain, x, opts):
    fold = opts['fold']
    xt, yt = fold['xt'], fold['yt']
    xv, yv = fold['xv'], fold['yv']

    xtrain = xt[:, x == 1]
    ytrain = yt.reshape(-1)
    xvalid = xv[:, x == 1]
    yvalid = yv.reshape(-1)

    mdl = XGBClassifier(colsample_bytree=0.7,
                        gamma=0.0,
                        learning_rate=0.05,
                        max_depth=6,
                        min_child_weight=1,
                        n_estimators=50,
                        subsample=1.0,
                        eval_metric='logloss',
                        objective='binary:logistic')
    mdl.fit(xtrain, ytrain)
    ypred = mdl.predict(xvalid)

    error = log_loss(yvalid, ypred)
    return error

def Fun(xtrain, ytrain, x, opts):
    alpha, beta = 0.99, 0.01
    max_feat = len(x)
    num_feat = np.sum(x == 1)
    if num_feat == 0:
        return 1
    else:
        error = error_rate(xtrain, ytrain, x, opts)
        cost = alpha * error + beta * (num_feat / max_feat)
        return cost

# -----------------------------
# PSO Algorithm
# -----------------------------
def jfs(xtrain, ytrain, opts):
    ub, lb, thres = 1, 0, 0.5
    w, c1, c2 = 0.9, 2, 2
    N, max_iter = opts['N'], opts['T']
    w, c1, c2 = opts.get('w', w), opts.get('c1', c1), opts.get('c2', c2)

    dim = np.size(xtrain, 1)
    ub, lb = ub * np.ones([1, dim]), lb * np.ones([1, dim])
    X = init_position(lb, ub, N, dim)
    V, Vmax, Vmin = init_velocity(lb, ub, N, dim)

    fit = np.zeros([N, 1])
    Xgb = np.zeros([1, dim])
    fitG = float('inf')
    Xpb = np.zeros([N, dim])
    fitP = float('inf') * np.ones([N, 1])
    curve = np.zeros([1, max_iter])
    t = 0

    while t < max_iter:
        Xbin = binary_conversion(X, thres, N, dim)
        for i in range(N):
            fit[i, 0] = Fun(xtrain, ytrain, Xbin[i, :], opts)
            if fit[i, 0] < fitP[i, 0]:
                Xpb[i, :] = X[i, :]
                fitP[i, 0] = fit[i, 0]
            if fitP[i, 0] < fitG:
                Xgb[0, :] = Xpb[i, :]
                fitG = fitP[i, 0]
        curve[0, t] = fitG.copy()
        print("Iteration:", t + 1, "| Best (PSO):", curve[0, t])
        t += 1
        for i in range(N):
            for d in range(dim):
                r1, r2 = rand(), rand()
                V[i, d] = w * V[i, d] + c1 * r1 * (Xpb[i, d] - X[i, d]) + c2 * r2 * (Xgb[0, d] - X[i, d])
                V[i, d] = boundary(V[i, d], Vmin[0, d], Vmax[0, d])
                X[i, d] = boundary(X[i, d] + V[i, d], lb[0, d], ub[0, d])

    Gbin = binary_conversion(Xgb, thres, 1, dim).reshape(dim)
    sel_index = np.where(Gbin == 1)[0]
    num_feat = len(sel_index)
    return {'sf': sel_index, 'c': curve, 'nf': num_feat}

# -------------------------------------------------------------------
# Load Data and Apply CV
# -------------------------------------------------------------------
df = pd.read_csv("C:/Users/Uma R/cardio_clean_zeros_ones.csv")
print("df columns shape", df.shape)

df1 = pd.get_dummies(df['cholesterol'], prefix='chol', drop_first=True)
df2 = pd.get_dummies(df['glucose'], prefix='glu', drop_first=True)
df = df.drop(['cholesterol', 'glucose'], axis=1)
dff = pd.concat([df1, df2, df], axis=1)

print("Final Data Shape:", dff.shape)
print(pd.value_counts(dff["cv_disease"]))

data = dff.to_numpy()
label = dff['cv_disease'].to_numpy()
feat = np.delete(data, 14, axis=1)

# ----- Cross Validation -----
cv_folds = 5   # change to 10 for 10-fold CV
skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)

N, T, c1, c2, w = 11, 55, 2, 2, 0.9
results = {'Acc': [], 'F1': [], 'AUC': [], 'Sens': [], 'Spec': [], 'Feat': []}

for i, (train_idx, test_idx) in enumerate(skf.split(feat, label)):
    print(f"\n--- Cross Validation Fold {i+1} ---")
    xtrain, xtest = feat[train_idx], feat[test_idx]
    ytrain, ytest = label[train_idx], label[test_idx]
    fold = {'xt': xtrain, 'yt': ytrain, 'xv': xtest, 'yv': ytest}
    opts = {'fold': fold, 'N': N, 'T': T, 'w': w, 'c1': c1, 'c2': c2}

    fmdl = jfs(feat, label, opts)
    sf = fmdl['sf']
    print("Selected Features:", sf)

    x_train, x_valid = xtrain[:, sf], xtest[:, sf]
    y_train, y_valid = ytrain, ytest

    mdl = XGBClassifier(colsample_bytree=0.7,
                        gamma=0.0,
                        learning_rate=0.05,
                        max_depth=6,
                        min_child_weight=1,
                        n_estimators=50,
                        subsample=1.0,
                        eval_metric='logloss',
                        objective='binary:logistic')
    mdl.fit(x_train, y_train)
    y_pred = mdl.predict(x_valid)

    tn, fp, fn, tp = confusion_matrix(y_valid, y_pred).ravel()
    Acc = np.sum(y_valid == y_pred) / len(y_valid)
    F1 = f1_score(y_valid, y_pred)
    AUC = roc_auc_score(y_valid, y_pred)
    Sens = tp / (tp + fn)
    Spec = tn / (tn + fp)

    results['Acc'].append(Acc)
    results['F1'].append(F1)
    results['AUC'].append(AUC)
    results['Sens'].append(Sens)
    results['Spec'].append(Spec)
    results['Feat'].append(fmdl['nf'])

# -------------------------------------------------------------------
# Display Average Results
# -------------------------------------------------------------------
print("\n=== Cross Validation Summary ===")
print(f"Mean Accuracy:     {np.mean(results['Acc'])*100:.2f}%")
print(f"Mean F1 Score:     {np.mean(results['F1']):.4f}")
print(f"Mean AUC-ROC:      {np.mean(results['AUC']):.4f}")
print(f"Mean Sensitivity:  {np.mean(results['Sens']):.4f}")
print(f"Mean Specificity:  {np.mean(results['Spec']):.4f}")
print(f"Mean Feature Size: {np.mean(results['Feat']):.2f}")

timer(start_time)


# In[ ]:




