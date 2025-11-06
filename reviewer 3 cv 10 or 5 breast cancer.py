#!/usr/bin/env python
# coding: utf-8

# In[2]:


# import warnings
warnings.filterwarnings("ignore", category=UserWarning)
get_ipython().run_line_magic('time', '')
from datetime import datetime

def timer(start_time=None):
    if not start_time:
        start_time = datetime.now()
        return start_time
    elif start_time:
        thour, temp_sec = divmod((datetime.now() - start_time).total_seconds(), 3600)
        tmin, tsec = divmod(temp_sec, 60)
        print('\n Time taken: %i hours %i minutes and %s seconds.' % (thour, tmin, round(tsec, 2)))
  
        
start_time = timer(None)

import numpy as np
from numpy.random import rand
# from FS.functionHO import Fun


def init_position(lb, ub, N, dim):
    X = np.zeros([N, dim], dtype='float')
    for i in range(N):
        for d in range(dim):
            X[i,d] = lb[0,d] + (ub[0,d] - lb[0,d]) * rand()        
    
    return X


def init_velocity(lb, ub, N, dim):
    V    = np.zeros([N, dim], dtype='float')
    Vmax = np.zeros([1, dim], dtype='float')
    Vmin = np.zeros([1, dim], dtype='float')
    # Maximum & minimum velocity
    for d in range(dim):
        Vmax[0,d] = (ub[0,d] - lb[0,d]) / 2
        Vmin[0,d] = -Vmax[0,d]
        
    for i in range(N):
        for d in range(dim):
            V[i,d] = Vmin[0,d] + (Vmax[0,d] - Vmin[0,d]) * rand()
        
    return V, Vmax, Vmin


def binary_conversion(X, thres, N, dim):
    Xbin = np.zeros([N, dim], dtype='int')
    for i in range(N):
        for d in range(dim):
            if X[i,d] > thres:
                Xbin[i,d] = 1
            else:
                Xbin[i,d] = 0
    
    return Xbin


def boundary(x, lb, ub):
    if x < lb:
        x = lb
    if x > ub:
        x = ub
    
    return x
    

def jfs(xtrain, ytrain, opts):
    # Parameters
    ub    = 1
    lb    = 0
    thres = 0.5
    w     = 0.9    # inertia weight
    c1    = 2      # acceleration factor
    c2    = 2      # acceleration factor
    
    N        = opts['N']
    max_iter = opts['T']
    if 'w' in opts:
        w    = opts['w']
    if 'c1' in opts:
        c1   = opts['c1']
    if 'c2' in opts:
        c2   = opts['c2'] 
    
    # Dimension
    dim = np.size(xtrain, 1)
    if np.size(lb) == 1:
        ub = ub * np.ones([1, dim], dtype='float')
        lb = lb * np.ones([1, dim], dtype='float')
        
    # Initialize position & velocity
    X             = init_position(lb, ub, N, dim)
    V, Vmax, Vmin = init_velocity(lb, ub, N, dim) 
    
    # Pre
    fit   = np.zeros([N, 1], dtype='float')
    Xgb   = np.zeros([1, dim], dtype='float')
    fitG  = float('inf')
    Xpb   = np.zeros([N, dim], dtype='float')
    fitP  = float('inf') * np.ones([N, 1], dtype='float')
    curve = np.zeros([1, max_iter], dtype='float') 
    t     = 0
    
    while t < max_iter:
        # Binary conversion
        Xbin = binary_conversion(X, thres, N, dim)
        
        # Fitness
        for i in range(N):
            fit[i,0] = Fun(xtrain, ytrain, Xbin[i,:], opts)
            if fit[i,0] < fitP[i,0]:
                Xpb[i,:]  = X[i,:]
                fitP[i,0] = fit[i,0]
            if fitP[i,0] < fitG:
                Xgb[0,:]  = Xpb[i,:]
                fitG      = fitP[i,0]
        
        # Store result
        curve[0,t] = fitG.copy()
        print("Iteration:", t + 1)
        print("Best (PSO):", curve[0,t])
        t += 1
        
        for i in range(N):
            for d in range(dim):
                # Update velocity
                r1     = rand()
                r2     = rand()
                V[i,d] = w * V[i,d] + c1 * r1 * (Xpb[i,d] - X[i,d]) + c2 * r2 * (Xgb[0,d] - X[i,d]) 
                # Boundary
                V[i,d] = boundary(V[i,d], Vmin[0,d], Vmax[0,d])
                # Update position
                X[i,d] = X[i,d] + V[i,d]
                # Boundary
                X[i,d] = boundary(X[i,d], lb[0,d], ub[0,d])
    
                
    # Best feature subset
    Gbin       = binary_conversion(Xgb, thres, 1, dim) 
    Gbin       = Gbin.reshape(dim)
    pos        = np.asarray(range(0, dim))    
    sel_index  = pos[Gbin == 1]
    num_feat   = len(sel_index)
    # Create dictionary
    pso_data = {'sf': sel_index, 'c': curve, 'nf': num_feat}
    
    return pso_data    

import numpy as np
from xgboost import XGBClassifier


# error rate
def error_rate(xtrain, ytrain, x, opts):
    # parameters
    k     = opts['k']
    fold  = opts['fold']
    xt    = fold['xt']
    yt    = fold['yt']
    xv    = fold['xv']
    yv    = fold['yv']
    
    # Number of instances
    num_train = np.size(xt, 0)
    num_valid = np.size(xv, 0)
    # Define selected features
    xtrain  = xt[:, x == 1]
    ytrain  = yt.reshape(num_train)  # Solve bug
    xvalid  = xv[:, x == 1]
    yvalid  = yv.reshape(num_valid)  # Solve bug   
    # Training
    
    mdl     = XGBClassifier(colsample_bytree=0.7,
                        gamma=0.0,
                        learning_rate=0.05, 
                        max_depth=6,
                        min_child_weight=1,  
                        n_estimators=50, 
                        subsample=1.0, eval_metric='logloss',objective='binary:logistic')

    mdl.fit(xtrain, ytrain)
    # Prediction
    ypred   = mdl.predict(xvalid)
#     acc     = np.sum(yvalid == ypred) / num_valid
#     error   = 1 - acc
    from sklearn.metrics import log_loss
    error=log_loss(yvalid, ypred)
    
    return error


# Error rate & Feature size
def Fun(xtrain, ytrain, x, opts):
    # Parameters
    alpha    = 0.99
    beta     = 1 - alpha
    # Original feature size
    max_feat = len(x)
    # Number of selected features
    num_feat = np.sum(x == 1)
    # Solve if no feature selected
    if num_feat == 0:
        cost  = 1
    else:
        # Get error rate
        error = error_rate(xtrain, ytrain, x, opts)
        # Objective function
        cost  = alpha * error + beta * (num_feat / max_feat)
        
    return cost
from sklearn.model_selection import StratifiedKFold
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

# load data
df = pd.read_csv("C:/Users/Uma R/breast_cancer_zeros_ones1.csv")  
print(df.columns)
print(df.shape)
data = df.to_numpy()
label = df['diagnosis'].to_numpy()
feat = np.delete(data, 30, axis=1)
print(pd.value_counts(df["diagnosis"]))

# ----- Choose Cross Validation -----
# To use 5-fold CV → cv_folds = 5
# To use 10-fold CV → cv_folds = 10
cv_folds = 10   # or 10

# Define Stratified K-Fold
skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)

# Store train-test folds
folds = []
for train_index, test_index in skf.split(feat, label):
    xtrain, xtest = feat[train_index], feat[test_index]
    ytrain, ytest = label[train_index], label[test_index]
    fold = {'xt': xtrain, 'yt': ytrain, 'xv': xtest, 'yv': ytest}
    folds.append(fold)

# ----- Run PSO for each CV Fold -----
N    = 11    # number of particles
T    = 55    # maximum iterations
c1   = 2
c2   = 2
w    = 0.9
k    = 5     # dummy variable used in opts

accuracy_list = []
f1_list = []
auc_list = []
sensitivity_list = []
specificity_list = []
feature_count = []

for i, fold in enumerate(folds):
    print(f"\n--- Cross Validation Fold {i+1} ---")
    opts = {'k': k, 'fold': fold, 'N': N, 'T': T, 'w': w, 'c1': c1, 'c2': c2}
    
    # perform feature selection
    fmdl = jfs(feat, label, opts)
    sf   = fmdl['sf']
    print("Selected Features:", sf)
    
    # model with selected features
    num_train = np.size(fold['xt'], 0)
    num_valid = np.size(fold['xv'], 0)
    x_train   = fold['xt'][:, sf]
    y_train   = fold['yt'].reshape(num_train)
    x_valid   = fold['xv'][:, sf]
    y_valid   = fold['yv'].reshape(num_valid)
    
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
    
    from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
    
    Acc = np.sum(y_valid == y_pred) / num_valid
    f1 = f1_score(y_valid, y_pred)
    auc_roc = roc_auc_score(y_valid, y_pred)
    tn, fp, fn, tp = confusion_matrix(y_valid, y_pred).ravel()
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    
    accuracy_list.append(Acc)
    f1_list.append(f1)
    auc_list.append(auc_roc)
    sensitivity_list.append(sensitivity)
    specificity_list.append(specificity)
    feature_count.append(fmdl['nf'])
    
# ----- Print Average CV Results -----
print("\n=== Cross Validation Summary ===")
print(f"Mean Accuracy:     {np.mean(accuracy_list)*100:.2f}%")
print(f"Mean F1 Score:     {np.mean(f1_list):.4f}")
print(f"Mean AUC-ROC:      {np.mean(auc_list):.4f}")
print(f"Mean Sensitivity:  {np.mean(sensitivity_list):.4f}")
print(f"Mean Specificity:  {np.mean(specificity_list):.4f}")
print(f"Mean Feature Size: {np.mean(feature_count):.2f}")


# In[ ]:




