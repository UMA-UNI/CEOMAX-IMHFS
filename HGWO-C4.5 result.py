#!/usr/bin/env python
# coding: utf-8

# In[19]:


# HGWO-C4.5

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
    
    from sklearn.tree import DecisionTreeClassifier
    mdl = DecisionTreeClassifier(criterion='entropy', splitter='best')
#     from sklearn.model_selection import KFold
#     from sklearn.model_selection import cross_val_score
#     kf = KFold(n_splits=10, shuffle=True, random_state=42)
#     mse_scores = -cross_val_score(mdl, feat, label, cv=kf, scoring='neg_mean_squared_error')
#     return mse_scores
    
    
#     mdl     = KNeighborsClassifier(n_neighbors = k)
    mdl.fit(xtrain, ytrain)
    # Prediction
    ypred   = mdl.predict(xvalid)
    acc     = np.sum(yvalid == ypred) / num_valid
    error   = 1 - acc
    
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

import numpy as np
from numpy.random import rand
# from FS.functionHO import Fun


# def init_position(lb, ub, N, dim):
#     X = np.zeros([N, dim], dtype='float')
#     for i in range(N):
#         for d in range(dim):
#             X[i,d] = lb[0,d] + (ub[0,d] - lb[0,d]) * rand()        
    
#     return X
X=np.array([
    [0.81712661, 0.48032517, 0.87626186, 0.31240906, 0.72279953, 0.59860215, 0.67652183, 0.30980783, 0.16574585, 0.39905061, 0.3891661, 0.41026287, 0.44387246, 0.62263026, 0.5108728, 0.5579431, 0.43451723, 0.68855571, 0.6387885, 0.47948937, 0.10419698, 0.11663914, 0.78911899, 0.79973895],
    [0.58261204, 0.70528845, 0.24761107, 0.74074472, 0.06738671, 0.19470599, 0.64487998, 0.15220661, 0.73626057, 0.35653799, 0.16315237, 0.88412557, 0.18286777, 0.15895849, 0.60165138, 0.16390302, 0.77372776, 0.16124789, 0.32983866, 0.73015646, 0.61858715, 0.75824644, 0.76950679, 0.12933146],
    [0.47017066, 0.44006363, 0.89120809, 0.3122796, 0.56738505, 0.96607987, 0.19857489, 0.92103918, 0.87754604, 0.08548558, 0.94505616, 0.37370444, 0.80175219, 0.49749651, 0.64157115, 0.31639643, 0.13951592, 0.62198704, 0.56424379, 0.23923214, 0.61156845, 0.63577574, 0.44567691, 0.22300968],
    [0.04703935, 0.21787613, 0.41411416, 0.46160212, 0.27911282, 0.25251082, 0.81866785, 0.5355955, 0.02491992, 0.04868813, 0.47657589, 0.81063863, 0.89641021, 0.45653729, 0.72578035, 0.42370279, 0.75494582, 0.98825799, 0.90257897, 0.75718592, 0.04826878, 0.29523497, 0.72505082, 0.39161789],
    [0.88565321, 0.72658998, 0.51990431, 0.05644213, 0.47813499, 0.04258571, 0.38011785, 0.0618874, 0.53574755, 0.99964966, 0.08735456, 0.65250091, 0.76571808, 0.63631481, 0.0309884, 0.96138087, 0.10639721, 0.27915197, 0.13584615, 0.36957624, 0.63069091, 0.35278128, 0.17036862, 0.82928473],
    [0.445706, 0.48188196, 0.54419478, 0.76054361, 0.62053506, 0.41453254, 0.20995243, 0.3108316, 0.04891687, 0.62106274, 0.79853112, 0.91314756, 0.72615578, 0.48935635, 0.16700124, 0.43646308, 0.66779155, 0.52195935, 0.78558544, 0.62027135, 0.31671744, 0.9288923, 0.44906749, 0.446787],
     [0.62886705, 0.09680716, 0.41185349, 0.30785172, 0.63685322, 0.86031043, 0.38143149, 0.35253894, 0.26209149, 0.73860358, 0.10562831, 0.62987506, 0.51145608, 0.32970001, 0.63750583, 0.92199126, 0.22600279, 0.04235793, 0.72641843, 0.05655573, 0.3930913, 0.29297379, 0.17825936, 0.0616585],
    [0.42399699, 0.04621342, 0.82681422, 0.61605995, 0.79413785, 0.44470094, 0.59233165, 0.21907845, 0.74397739, 0.13932407, 0.97449211, 0.94544103, 0.29460793, 0.56764963, 0.6801849, 0.68291527, 0.88359046, 0.61541802, 0.22375796, 0.64080903, 0.04653821, 0.2997725, 0.94637768, 0.54423001],
    [0.90943035, 0.15550262, 0.76891846, 0.62995532, 0.50510572, 0.53487555, 0.61725825, 0.47312694, 0.14623499, 0.59121257, 0.07370398, 0.58827683, 0.4549708, 0.85193557, 0.93018024, 0.86299409, 0.0716482, 0.10930161, 0.68079482, 0.25324265, 0.40182485, 0.44633653, 0.05981843, 0.24403982],
    [0.19465061, 0.74506745, 0.21069644, 0.84202837, 0.5528519, 0.58096288, 0.55121753, 0.17601211, 0.24843711, 0.1341042, 0.67184835, 0.90211264, 0.73810865, 0.31516976, 0.62451034, 0.26883166, 0.18529986, 0.8232977, 0.98018044, 0.41868656, 0.34887669, 0.27872525, 0.22495538, 0.66307258],
    [0.77653801, 0.00868638, 0.02363931, 0.54605812, 0.96579156, 0.21230106, 0.5082511, 0.74083571, 0.01008919, 0.21609747, 0.70075905, 0.6181533, 0.14922309, 0.96644625, 0.44282168, 0.14738375, 0.27980699, 0.26505433, 0.81851317, 0.5507746, 0.984833, 0.71641866, 0.12458188, 0.01910248]
 ])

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
    
    N        = opts['N']
    max_iter = opts['T']
    
    # Dimension
    dim = np.size(xtrain, 1)
    if np.size(lb) == 1:
        ub = ub * np.ones([1, dim], dtype='float')
        lb = lb * np.ones([1, dim], dtype='float')
        
    # Initialize position 
#     X      = init_position(lb, ub, N, dim)
    X=np.array([
    [0.81712661, 0.48032517, 0.87626186, 0.31240906, 0.72279953, 0.59860215, 0.67652183, 0.30980783, 0.16574585, 0.39905061, 0.3891661, 0.41026287, 0.44387246, 0.62263026, 0.5108728, 0.5579431, 0.43451723, 0.68855571, 0.6387885, 0.47948937, 0.10419698, 0.11663914, 0.78911899, 0.79973895],
    [0.58261204, 0.70528845, 0.24761107, 0.74074472, 0.06738671, 0.19470599, 0.64487998, 0.15220661, 0.73626057, 0.35653799, 0.16315237, 0.88412557, 0.18286777, 0.15895849, 0.60165138, 0.16390302, 0.77372776, 0.16124789, 0.32983866, 0.73015646, 0.61858715, 0.75824644, 0.76950679, 0.12933146],
    [0.47017066, 0.44006363, 0.89120809, 0.3122796, 0.56738505, 0.96607987, 0.19857489, 0.92103918, 0.87754604, 0.08548558, 0.94505616, 0.37370444, 0.80175219, 0.49749651, 0.64157115, 0.31639643, 0.13951592, 0.62198704, 0.56424379, 0.23923214, 0.61156845, 0.63577574, 0.44567691, 0.22300968],
    [0.04703935, 0.21787613, 0.41411416, 0.46160212, 0.27911282, 0.25251082, 0.81866785, 0.5355955, 0.02491992, 0.04868813, 0.47657589, 0.81063863, 0.89641021, 0.45653729, 0.72578035, 0.42370279, 0.75494582, 0.98825799, 0.90257897, 0.75718592, 0.04826878, 0.29523497, 0.72505082, 0.39161789],
    [0.88565321, 0.72658998, 0.51990431, 0.05644213, 0.47813499, 0.04258571, 0.38011785, 0.0618874, 0.53574755, 0.99964966, 0.08735456, 0.65250091, 0.76571808, 0.63631481, 0.0309884, 0.96138087, 0.10639721, 0.27915197, 0.13584615, 0.36957624, 0.63069091, 0.35278128, 0.17036862, 0.82928473],
    [0.445706, 0.48188196, 0.54419478, 0.76054361, 0.62053506, 0.41453254, 0.20995243, 0.3108316, 0.04891687, 0.62106274, 0.79853112, 0.91314756, 0.72615578, 0.48935635, 0.16700124, 0.43646308, 0.66779155, 0.52195935, 0.78558544, 0.62027135, 0.31671744, 0.9288923, 0.44906749, 0.446787],
     [0.62886705, 0.09680716, 0.41185349, 0.30785172, 0.63685322, 0.86031043, 0.38143149, 0.35253894, 0.26209149, 0.73860358, 0.10562831, 0.62987506, 0.51145608, 0.32970001, 0.63750583, 0.92199126, 0.22600279, 0.04235793, 0.72641843, 0.05655573, 0.3930913, 0.29297379, 0.17825936, 0.0616585],
    [0.42399699, 0.04621342, 0.82681422, 0.61605995, 0.79413785, 0.44470094, 0.59233165, 0.21907845, 0.74397739, 0.13932407, 0.97449211, 0.94544103, 0.29460793, 0.56764963, 0.6801849, 0.68291527, 0.88359046, 0.61541802, 0.22375796, 0.64080903, 0.04653821, 0.2997725, 0.94637768, 0.54423001],
    [0.90943035, 0.15550262, 0.76891846, 0.62995532, 0.50510572, 0.53487555, 0.61725825, 0.47312694, 0.14623499, 0.59121257, 0.07370398, 0.58827683, 0.4549708, 0.85193557, 0.93018024, 0.86299409, 0.0716482, 0.10930161, 0.68079482, 0.25324265, 0.40182485, 0.44633653, 0.05981843, 0.24403982],
    [0.19465061, 0.74506745, 0.21069644, 0.84202837, 0.5528519, 0.58096288, 0.55121753, 0.17601211, 0.24843711, 0.1341042, 0.67184835, 0.90211264, 0.73810865, 0.31516976, 0.62451034, 0.26883166, 0.18529986, 0.8232977, 0.98018044, 0.41868656, 0.34887669, 0.27872525, 0.22495538, 0.66307258],
    [0.77653801, 0.00868638, 0.02363931, 0.54605812, 0.96579156, 0.21230106, 0.5082511, 0.74083571, 0.01008919, 0.21609747, 0.70075905, 0.6181533, 0.14922309, 0.96644625, 0.44282168, 0.14738375, 0.27980699, 0.26505433, 0.81851317, 0.5507746, 0.984833, 0.71641866, 0.12458188, 0.01910248]
 ])
    
    # Binary conversion
    Xbin   = binary_conversion(X, thres, N, dim)
    
    # Fitness at first iteration
    fit    = np.zeros([N, 1], dtype='float')
    Xalpha = np.zeros([1, dim], dtype='float')
    Xbeta  = np.zeros([1, dim], dtype='float')
    Xdelta = np.zeros([1, dim], dtype='float')
    Falpha = float('inf')
    Fbeta  = float('inf')
    Fdelta = float('inf')
    
    for i in range(N):
        fit[i,0] = Fun(xtrain, ytrain, Xbin[i,:], opts)
        if fit[i,0] < Falpha:
            Xalpha[0,:] = X[i,:]
            Falpha      = fit[i,0]
            
        if fit[i,0] < Fbeta and fit[i,0] > Falpha:
            Xbeta[0,:]  = X[i,:]
            Fbeta       = fit[i,0]
            
        if fit[i,0] < Fdelta and fit[i,0] > Fbeta and fit[i,0] > Falpha:
            Xdelta[0,:] = X[i,:]
            Fdelta      = fit[i,0]
    
    # Pre
    curve = np.zeros([1, max_iter], dtype='float') 
    t     = 0
    
    curve[0,t] = Falpha.copy()
    print("Iteration:", t + 1)
    print("Best (GWO):", curve[0,t])
    t += 1
    
    while t < max_iter:  
      	# Coefficient decreases linearly from 2 to 0 
        a = 2 - t * (2 / max_iter) 
        
        for i in range(N):
            for d in range(dim):
                # Parameter C (3.4)
                C1     = 2 * rand()
                C2     = 2 * rand()
                C3     = 2 * rand()
                # Compute Dalpha, Dbeta & Ddelta (3.5)
                Dalpha = abs(C1 * Xalpha[0,d] - X[i,d]) 
                Dbeta  = abs(C2 * Xbeta[0,d] - X[i,d])
                Ddelta = abs(C3 * Xdelta[0,d] - X[i,d])
                # Parameter A (3.3)
                A1     = 2 * a * rand() - a
                A2     = 2 * a * rand() - a
                A3     = 2 * a * rand() - a
                # Compute X1, X2 & X3 (3.6) 
                X1     = Xalpha[0,d] - A1 * Dalpha
                X2     = Xbeta[0,d] - A2 * Dbeta
                X3     = Xdelta[0,d] - A3 * Ddelta
                # Update wolf (3.7)
                X[i,d] = (X1 + X2 + X3) / 3                
                # Boundary
                X[i,d] = boundary(X[i,d], lb[0,d], ub[0,d])
        
        # Binary conversion
        Xbin  = binary_conversion(X, thres, N, dim)
        
        # Fitness
        for i in range(N):
            fit[i,0] = Fun(xtrain, ytrain, Xbin[i,:], opts)
            if fit[i,0] < Falpha:
                Xalpha[0,:] = X[i,:]
                Falpha      = fit[i,0]
                
            if fit[i,0] < Fbeta and fit[i,0] > Falpha:
                Xbeta[0,:]  = X[i,:]
                Fbeta       = fit[i,0]
                
            if fit[i,0] < Fdelta and fit[i,0] > Fbeta and fit[i,0] > Falpha:
                Xdelta[0,:] = X[i,:]
                Fdelta      = fit[i,0]
        
        curve[0,t] = Falpha.copy()
        print("Iteration:", t + 1)
        print("Best (GWO):", curve[0,t])
        t += 1
    
                
    # Best feature subset
    Gbin       = binary_conversion(Xalpha, thres, 1, dim) 
    Gbin       = Gbin.reshape(dim)
    pos        = np.asarray(range(0, dim))    
    sel_index  = pos[Gbin == 1]
    num_feat   = len(sel_index)
    # Create dictionary
    gwo_data = {'sf': sel_index, 'c': curve, 'nf': num_feat}
    
    return gwo_data 


import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
# from FS.pso import jfs   # change this to switch algorithm 
import matplotlib.pyplot as plt


# load data
import pandas as pd
df=pd.read_csv('D:/PHD/todapprandom3103.csv')

df.columns

df.shape
data=df.to_numpy()
label=df['Label'].to_numpy()
feat=np.delete(data,24,axis=1)
print(label)
print(feat)

# split data into train & validation (70 -- 30)
xtrain, xtest, ytrain, ytest = train_test_split(feat, label, test_size=0.3, stratify=label)
fold = {'xt':xtrain, 'yt':ytrain, 'xv':xtest, 'yv':ytest}

# parameter
k    = 5     # k-value in KNN
N    = 11  # number of particles
T    = 15   # maximum number of iterations
opts = {'k':k, 'fold':fold, 'N':N, 'T':T}

# perform feature selection
fmdl = jfs(feat, label, opts)
sf   = fmdl['sf']

# model with selected features
num_train = np.size(xtrain, 0)
num_valid = np.size(xtest, 0)
x_train   = xtrain[:, sf]
y_train   = ytrain.reshape(num_train)  # Solve bug
x_valid   = xtest[:, sf]
y_valid   = ytest.reshape(num_valid)  # Solve bug

# mdl       = KNeighborsClassifier(n_neighbors = k) 
# mdl.fit(x_train, y_train)

from sklearn.tree import DecisionTreeClassifier

# Create the Decision Tree classifier object with gain ratio criterion
mdl = DecisionTreeClassifier(criterion='entropy', splitter='best')
mdl.fit(x_train, y_train)
y_pred    = mdl.predict(x_valid)
from sklearn.model_selection import KFold
from sklearn.model_selection import cross_val_score
kf = KFold(n_splits=10, shuffle=True, random_state=13)
# Perform cross-validation
Acc1 = cross_val_score(mdl, feat, label, cv=kf, scoring='accuracy')
Acc1av=np.mean(Acc1)



from sklearn.metrics import make_scorer, roc_auc_score, f1_score, confusion_matrix

# Load your dataset and define the features (feat) and labels (y)

# Define your classification mdl

# Define the number of folds for cross-validation
num_folds = 10

# Create custom scoring functions
auc_roc_scorer = make_scorer(roc_auc_score)
f1_scorer = make_scorer(f1_score)
sensitivity_scorer = make_scorer(lambda y_valid, y_pred: confusion_matrix(y_valid, y_pred)[1, 1] / (confusion_matrix(y_valid, y_pred)[1, 1] + confusion_matrix(y_valid, y_pred)[1, 0]))
specificity_scorer = make_scorer(lambda y_valid, y_pred: confusion_matrix(y_valid, y_pred)[0, 0] / (confusion_matrix(y_valid, y_pred)[0, 0] + confusion_matrix(y_valid, y_pred)[0, 1]))

# Calculate scores using cross-validation
auc_roc_scores = cross_val_score(mdl, feat, label, cv=num_folds, scoring=auc_roc_scorer)
f1_scores = cross_val_score(mdl, feat, label, cv=num_folds, scoring=f1_scorer)
sensitivity_scores = cross_val_score(mdl, feat, label, cv=num_folds, scoring=sensitivity_scorer)
specificity_scores = cross_val_score(mdl, feat, label, cv=num_folds, scoring=specificity_scorer)

# Calculate the average score for each metric
auc_roc_mean = auc_roc_scores.mean()
f1_mean = f1_scores.mean()
sensitivity_mean = sensitivity_scores.mean()
specificity_mean = specificity_scores.mean()

# Print the scores
print("AUC-ROC Score cv:", auc_roc_mean)
print("F1 Score cv:", f1_mean)
print("Sensitivity cv:", sensitivity_mean)
print("Specificity cv:", specificity_mean)
print("Accuracy1 cv:", 100 * Acc1)
print("Average Accuracy: ", Acc1av)

# accuracy

# Acc       = np.sum(y_valid == y_pred)  / num_valid
# print("Accuracy:", 100 * Acc)

# from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
# f1 = f1_score(y_valid, y_pred)
# auc_roc = roc_auc_score(y_valid, y_pred)
# tn, fp, fn, tp = confusion_matrix(y_valid, y_pred).ravel()
# sensitivity = tp / (tp + fn)
# specificity = tn / (tn + fp)
# print("Sensitivity:", sensitivity)
# print("Specificity:", specificity)
# print("F1 Score:", f1)
# print("AUC-ROC Score:", auc_roc)
# number of selected features
num_feat = fmdl['nf']
print("Feature Size:", num_feat)


# In[ ]:




