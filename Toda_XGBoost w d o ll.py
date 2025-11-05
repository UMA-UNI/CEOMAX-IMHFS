#!/usr/bin/env python
# coding: utf-8

# In[37]:


# PSO

import warnings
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
    

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
# from FS.pso import jfs   # change this to switch algorithm 
import matplotlib.pyplot as plt


# load data
import pandas as pd
df=pd.read_csv('D:/PHD/todapprandom3103.csv')
# df=pd.read_csv('D:/PHD/todapprandom1010t.csv')
df.columns
# df.drop(columns='Unnamed: 0',axis=1,inplace=True)
df.shape
data=df.to_numpy()
label=df['Label'].to_numpy()
feat=np.delete(data,24,axis=1)
print(label)
print(feat)


# split data into train & validation (70 -- 30)
xtrain, xtest, ytrain, ytest = train_test_split(feat, label, test_size=0.3, stratify=label, random_state=45)
# xtrain, xtest, ytrain, ytest = train_test_split(feat, label, test_size=0.3, stratify=label)
fold = {'xt':xtrain, 'yt':ytrain, 'xv':xtest, 'yv':ytest}

# parameter
k    = 5     # k-value in KNN
N    = 11    # number of particles
T    = 55  # maximum number of iterations
c1  = 2         # cognitive factor
c2  = 2         # social factor 
w   = 0.9       # inertia weight
opts = {'k':k, 'fold':fold, 'N':N, 'T':T, 'w':w, 'c1':c1, 'c2':c2}

# opts = {'k':k, 'fold':fold, 'N':N, 'T':T}

# perform feature selection
fmdl = jfs(feat, label, opts)
sf   = fmdl['sf']
print("Selected Features:", sf)


# model with selected features
num_train = np.size(xtrain, 0)
num_valid = np.size(xtest, 0)
x_train   = xtrain[:, sf]
y_train   = ytrain.reshape(num_train)  # Solve bug
x_valid   = xtest[:, sf]
y_valid   = ytest.reshape(num_valid)  # Solve bug

mdl     = XGBClassifier(colsample_bytree=0.7,
                        gamma=0.0,
                        learning_rate=0.05, 
                        max_depth=6,
                        min_child_weight=1,  
                        n_estimators=50, 
                        subsample=1.0,
                        eval_metric='logloss',
                        objective='binary:logistic')

mdl.fit(x_train, y_train)
from sklearn.model_selection import cross_val_score
# score3=cross_val_score(mdl, data,label, cv=3)
# print("CV Score", score3)

# score5=cross_val_score(mdl, data,label, cv=5)
# print("CV Score", score5)

# score10=cross_val_score(mdl, data,label, cv=10)
# print("CV Score", score10)

# accuracy
y_pred    = mdl.predict(x_valid)
Acc       = np.sum(y_valid == y_pred)  / num_valid
print("Accuracy:", 100 * Acc)

# number of selected features
num_feat = fmdl['nf']
print("Feature Size:", num_feat)

# plot convergence
curve   = fmdl['c']
curve   = curve.reshape(np.size(curve,1))
x       = np.arange(0, opts['T'], 1.0) + 1.0

fig, ax = plt.subplots()
ax.plot(x, curve, 'o-')
ax.set_xlabel('Number of Iterations')
ax.set_ylabel('Fitness')
ax.set_title('PSO')
ax.grid()
plt.show()
 

    
timer(start_time)


# In[30]:


# GWO

import warnings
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
    
    N        = opts['N']
    max_iter = opts['T']
    
    # Dimension
    dim = np.size(xtrain, 1)
    if np.size(lb) == 1:
        ub = ub * np.ones([1, dim], dtype='float')
        lb = lb * np.ones([1, dim], dtype='float')
        
    # Initialize position 
    X      = init_position(lb, ub, N, dim)
    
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
from xgboost import XGBClassifier


# error rate
def error_rate(xtrain, ytrain, x, opts):
    # parameters
   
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
    

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
# from FS.pso import jfs   # change this to switch algorithm 
import matplotlib.pyplot as plt


# load data
import pandas as pd
df=pd.read_csv('D:/PHD/todapprandom3103.csv')
# df=pd.read_csv('D:/PHD/todapprandom1010t.csv')
df.columns
# df.drop(columns='Unnamed: 0',axis=1,inplace=True)
df.shape
data=df.to_numpy()
label=df['Label'].to_numpy()
feat=np.delete(data,24,axis=1)
print(label)
print(feat)


# split data into train & validation (70 -- 30)
xtrain, xtest, ytrain, ytest = train_test_split(feat, label, test_size=0.3, stratify=label, random_state=3)
fold = {'xt':xtrain, 'yt':ytrain, 'xv':xtest, 'yv':ytest}

# parameter
N    = 11    # number of particles
T    = 55  # maximum number of iterations

opts = {'fold':fold, 'N':N, 'T':T}


# opts = {'k':k, 'fold':fold, 'N':N, 'T':T}

# perform feature selection
fmdl = jfs(feat, label, opts)
sf   = fmdl['sf']
print("Selected Features:", sf)

# model with selected features
num_train = np.size(xtrain, 0)
num_valid = np.size(xtest, 0)
x_train   = xtrain[:, sf]
y_train   = ytrain.reshape(num_train)  # Solve bug
x_valid   = xtest[:, sf]
y_valid   = ytest.reshape(num_valid)  # Solve bug

mdl     = XGBClassifier(colsample_bytree=0.7,
                        gamma=0.0,
                        learning_rate=0.05, 
                        max_depth=6,
                        min_child_weight=1,  
                        n_estimators=50, 
                        subsample=1.0,
                        eval_metric='logloss',
                        objective='binary:logistic')

mdl.fit(x_train, y_train)

# accuracy
y_pred    = mdl.predict(x_valid)
Acc       = np.sum(y_valid == y_pred)  / num_valid
print("Accuracy:", 100 * Acc)

# number of selected features
num_feat = fmdl['nf']
print("Feature Size:", num_feat)

# plot convergence
curve   = fmdl['c']
curve   = curve.reshape(np.size(curve,1))
x       = np.arange(0, opts['T'], 1.0) + 1.0

fig, ax = plt.subplots()
ax.plot(x, curve, 'o-')
ax.set_xlabel('Number of Iterations')
ax.set_ylabel('Fitness')
ax.set_title('GWO')
ax.grid()
plt.show()

timer(start_time)

        



# In[38]:


# # FA

# import warnings
# warnings.filterwarnings("ignore", category=UserWarning)
# %time
# from datetime import datetime

# def timer(start_time=None):
#     if not start_time:
#         start_time = datetime.now()
#         return start_time
#     elif start_time:
#         thour, temp_sec = divmod((datetime.now() - start_time).total_seconds(), 3600)
#         tmin, tsec = divmod(temp_sec, 60)
#         print('\n Time taken: %i hours %i minutes and %s seconds.' % (thour, tmin, round(tsec, 2)))
  
        
# start_time = timer(None)

# import numpy as np
# from numpy.random import rand
# # from FS.functionHO import Fun


# def init_position(lb, ub, N, dim):
#     X = np.zeros([N, dim], dtype='float')
#     for i in range(N):
#         for d in range(dim):
#             X[i,d] = lb[0,d] + (ub[0,d] - lb[0,d]) * rand()        
    
#     return X


# def init_velocity(lb, ub, N, dim):
#     V    = np.zeros([N, dim], dtype='float')
#     Vmax = np.zeros([1, dim], dtype='float')
#     Vmin = np.zeros([1, dim], dtype='float')
#     # Maximum & minimum velocity
#     for d in range(dim):
#         Vmax[0,d] = (ub[0,d] - lb[0,d]) / 2
#         Vmin[0,d] = -Vmax[0,d]
        
#     for i in range(N):
#         for d in range(dim):
#             V[i,d] = Vmin[0,d] + (Vmax[0,d] - Vmin[0,d]) * rand()
        
#     return V, Vmax, Vmin


# def binary_conversion(X, thres, N, dim):
#     Xbin = np.zeros([N, dim], dtype='int')
#     for i in range(N):
#         for d in range(dim):
#             if X[i,d] > thres:
#                 Xbin[i,d] = 1
#             else:
#                 Xbin[i,d] = 0
    
#     return Xbin


# def boundary(x, lb, ub):
#     if x < lb:
#         x = lb
#     if x > ub:
#         x = ub
    
#     return x
    

# def jfs(xtrain, ytrain, opts):
#     # Parameters
#     ub     = 1
#     lb     = 0
#     thres  = 0.5
#     alpha  = 1       # constant
#     beta0  = 1       # light amplitude
#     gamma  = 1       # absorbtion coefficient
#     theta  = 0.97    # control alpha
    
#     N          = opts['N']
#     max_iter   = opts['T']
#     if 'alpha' in opts:
#         alpha  = opts['alpha'] 
#     if 'beta0' in opts:
#         beta0  = opts['beta0'] 
#     if 'gamma' in opts:
#         gamma  = opts['gamma'] 
#     if 'theta' in opts:
#         theta  = opts['theta'] 
        
#     # Dimension
#     dim = np.size(xtrain, 1)
#     if np.size(lb) == 1:
#         ub = ub * np.ones([1, dim], dtype='float')
#         lb = lb * np.ones([1, dim], dtype='float')
        
#     # Initialize position 
#     X     = init_position(lb, ub, N, dim)
    
#     # Binary conversion
#     Xbin  = binary_conversion(X, thres, N, dim)
    
#     # Fitness at first iteration
#     fit   = np.zeros([N, 1], dtype='float')
#     Xgb   = np.zeros([1, dim], dtype='float')
#     fitG  = float('inf')
    
#     for i in range(N):
#         fit[i,0] = Fun(xtrain, ytrain, Xbin[i,:], opts)
#         if fit[i,0] < fitG:
#             Xgb[0,:] = X[i,:]
#             fitG     = fit[i,0]
    
#     # Pre
#     curve = np.zeros([1, max_iter], dtype='float') 
#     t     = 0
    
#     curve[0,t] = fitG.copy()
#     print("Generation:", t + 1)
#     print("Best (FA):", curve[0,t])
#     t += 1
        
#     while t < max_iter:  
#         # Alpha update
#         alpha = alpha * theta
#         # Rank firefly based on their light intensity
#         ind   = np.argsort(fit, axis=0)
#         FF    = fit.copy()
#         XX    = X.copy()
#         for i in range(N):
#             fit[i,0] = FF[ind[i,0]]
#             X[i,:]   = XX[ind[i,0],:]
        
#         for i in range(N):
#             # The attractiveness parameter
#             for j in range(N):
#                 # Update moves if firefly j brighter than firefly i
#                 if fit[i,0] > fit[j,0]: 
#                     # Compute Euclidean distance 
#                     r    = np.sqrt(np.sum((X[i,:] - X[j,:]) ** 2))
#                     # Beta (2)
#                     beta = beta0 * np.exp(-gamma * r ** 2)
#                     for d in range(dim):
#                         # Update position (3)
#                         eps    = rand() - 0.5
#                         X[i,d] = X[i,d] + beta * (X[j,d] - X[i,d]) + alpha * eps 
#                         # Boundary
#                         X[i,d] = boundary(X[i,d], lb[0,d], ub[0,d])

#                     # Binary conversion
#                     temp      = np.zeros([1, dim], dtype='float')
#                     temp[0,:] = X[i,:]  
#                     Xbin      = binary_conversion(temp, thres, 1, dim)
                    
#                     # fitness
#                     fit[i,0]  = Fun(xtrain, ytrain, Xbin[0,:], opts)
                    
#                     # best update        
#                     if fit[i,0] < fitG:
#                         Xgb[0,:] = X[i,:]
#                         fitG     = fit[i,0]
                
#         # Store result
#         curve[0,t] = fitG.copy()
#         print("Generation:", t + 1)
#         print("Best (FA):", curve[0,t])
#         t += 1            

            
#     # Best feature subset
#     Gbin       = binary_conversion(Xgb, thres, 1, dim) 
#     Gbin       = Gbin.reshape(dim)
#     pos        = np.asarray(range(0, dim))    
#     sel_index  = pos[Gbin == 1]
#     num_feat   = len(sel_index)
#     # Create dictionary
#     fa_data = {'sf': sel_index, 'c': curve, 'nf': num_feat}
    
#     return fa_data  

# import numpy as np
# from xgboost import XGBClassifier


# # error rate
# def error_rate(xtrain, ytrain, x, opts):
#     # parameters
    
#     fold  = opts['fold']
#     xt    = fold['xt']
#     yt    = fold['yt']
#     xv    = fold['xv']
#     yv    = fold['yv']
    
#     # Number of instances
#     num_train = np.size(xt, 0)
#     num_valid = np.size(xv, 0)
#     # Define selected features
#     xtrain  = xt[:, x == 1]
#     ytrain  = yt.reshape(num_train)  # Solve bug
#     xvalid  = xv[:, x == 1]
#     yvalid  = yv.reshape(num_valid)  # Solve bug   
#     # Training
    
#     mdl     = XGBClassifier(colsample_bytree=0.7,
#                         gamma=0.0,
#                         learning_rate=0.05, 
#                         max_depth=6,
#                         min_child_weight=1,  
#                         n_estimators=50, 
#                         subsample=1.0, eval_metric='logloss',objective='binary:logistic')

#     mdl.fit(xtrain, ytrain)
#     # Prediction
#     ypred   = mdl.predict(xvalid)
# #     acc     = np.sum(yvalid == ypred) / num_valid
# #     error   = 1 - acc
#     from sklearn.metrics import log_loss
#     error=log_loss(yvalid, ypred)

    
#     return error


# # Error rate & Feature size
# def Fun(xtrain, ytrain, x, opts):
#     # Parameters
#     alpha    = 0.99
#     beta     = 1 - alpha
#     # Original feature size
#     max_feat = len(x)
#     # Number of selected features
#     num_feat = np.sum(x == 1)
#     # Solve if no feature selected
#     if num_feat == 0:
#         cost  = 1
#     else:
#         # Get error rate
#         error = error_rate(xtrain, ytrain, x, opts)
#         # Objective function
#         cost  = alpha * error + beta * (num_feat / max_feat)
        
#     return cost
    

# import numpy as np
# import pandas as pd
# from sklearn.neighbors import KNeighborsClassifier
# from sklearn.model_selection import train_test_split
# # from FS.pso import jfs   # change this to switch algorithm 
# import matplotlib.pyplot as plt


# # load data
# import pandas as pd
# df=pd.read_csv('D:/PHD/todapprandom3103.csv')
# # df=pd.read_csv('D:/PHD/todapprandom1010t.csv')
# df.columns
# # df.drop(columns='Unnamed: 0',axis=1,inplace=True)
# df.shape
# data=df.to_numpy()
# label=df['Label'].to_numpy()
# feat=np.delete(data,24,axis=1)
# print(label)
# print(feat)


# # split data into train & validation (70 -- 30)
# xtrain, xtest, ytrain, ytest = train_test_split(feat, label, test_size=0.3, stratify=label, random_state=3)
# fold = {'xt':xtrain, 'yt':ytrain, 'xv':xtest, 'yv':ytest}

# # parameter

# N    = 11    # number of particles
# T    = 55   # maximum number of iterations
# alpha  = 1       # constant
# beta0  = 1       # light amplitude
# gamma  = 1       # absorbtion coefficient
# theta  = 0.97    # control alpha
# opts = {'fold':fold, 'N':N, 'T':T, 'alpha':alpha, 'beta0':beta0, 'gamma':gamma, 'theta':theta}

# # opts = {'k':k, 'fold':fold, 'N':N, 'T':T}

# # perform feature selection
# fmdl = jfs(feat, label, opts)
# sf   = fmdl['sf']
# print("Selected Features:", sf)

# # model with selected features
# num_train = np.size(xtrain, 0)
# num_valid = np.size(xtest, 0)
# x_train   = xtrain[:, sf]
# y_train   = ytrain.reshape(num_train)  # Solve bug
# x_valid   = xtest[:, sf]
# y_valid   = ytest.reshape(num_valid)  # Solve bug

# mdl     = XGBClassifier(colsample_bytree=0.7,
#                         gamma=0.0,
#                         learning_rate=0.05, 
#                         max_depth=6,
#                         min_child_weight=1,  
#                         n_estimators=50, 
#                         subsample=1.0,
#                         eval_metric='logloss',
#                         objective='binary:logistic')

# mdl.fit(x_train, y_train)

# # accuracy
# y_pred    = mdl.predict(x_valid)
# Acc       = np.sum(y_valid == y_pred)  / num_valid
# print("Accuracy:", 100 * Acc)

# # number of selected features
# num_feat = fmdl['nf']
# print("Feature Size:", num_feat)

# # plot convergence
# curve   = fmdl['c']
# curve   = curve.reshape(np.size(curve,1))
# x       = np.arange(0, opts['T'], 1.0) + 1.0

# fig, ax = plt.subplots()
# ax.plot(x, curve, 'o-')
# ax.set_xlabel('Number of Iterations')
# ax.set_ylabel('Fitness')
# ax.set_title('FA')
# ax.grid()
# plt.show()

# timer(start_time)


# In[40]:


# CS
import math
import warnings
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
    
# Levy Flight
def levy_distribution(beta, dim):
    # Sigma     
    nume  = math.gamma(1 + beta) * np.sin(np.pi * beta / 2)
    deno  = math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2)
    sigma = (nume / deno) ** (1 / beta) 
    # Parameter u & v 
    u     = np.random.randn(dim) * sigma
    v     = np.random.randn(dim)
    # Step 
    step  = u / abs(v) ** (1 / beta)
    LF    = 0.01 * step
    
    return LF


def jfs(xtrain, ytrain, opts):
    # Parameters
    ub     = 1
    lb     = 0
    thres  = 0.5
    Pa     = 0.25     # discovery rate
    alpha  = 1        # constant
    beta   = 1.5      # levy component
    
    N          = opts['N']
    max_iter   = opts['T']
    if 'Pa' in opts:
        Pa   = opts['Pa'] 
    if 'alpha' in opts:
        alpha   = opts['alpha'] 
    if 'beta' in opts:
        beta  = opts['beta'] 
        
    # Dimension
    dim = np.size(xtrain, 1)
    if np.size(lb) == 1:
        ub = ub * np.ones([1, dim], dtype='float')
        lb = lb * np.ones([1, dim], dtype='float')
        
    # Initialize position 
    X     = init_position(lb, ub, N, dim)
    
    # Binary conversion
    Xbin  = binary_conversion(X, thres, N, dim)
    
    # Fitness at first iteration
    fit   = np.zeros([N, 1], dtype='float')
    Xgb   = np.zeros([1, dim], dtype='float')
    fitG  = float('inf')
    
    for i in range(N):
        fit[i,0] = Fun(xtrain, ytrain, Xbin[i,:], opts)
        if fit[i,0] < fitG:
            Xgb[0,:] = X[i,:]
            fitG     = fit[i,0]
    
    # Pre
    curve = np.zeros([1, max_iter], dtype='float') 
    t     = 0
    
    curve[0,t] = fitG.copy()
    print("Generation:", t + 1)
    print("Best (CS):", curve[0,t])
    t += 1
        
    while t < max_iter:  
        Xnew  = np.zeros([N, dim], dtype='float') 
        
        # {1} Random walk/Levy flight phase
        for i in range(N):
            # Levy distribution
            L = levy_distribution(beta,dim)
            for d in range(dim):
                # Levy flight (1)
                Xnew[i,d] = X[i,d] + alpha * L[d] * (X[i,d] - Xgb[0,d]) 
                # Boundary
                Xnew[i,d] = boundary(Xnew[i,d], lb[0,d], ub[0,d])
      
        # Binary conversion
        Xbin = binary_conversion(Xnew, thres, N, dim)
        
        # Greedy selection
        for i in range(N):
            Fnew = Fun(xtrain, ytrain, Xbin[i,:], opts)
            if Fnew <= fit[i,0]:
                X[i,:]   = Xnew[i,:]
                fit[i,0] = Fnew             
                
            if fit[i,0] < fitG:
                Xgb[0,:] = X[i,:]
                fitG     = fit[i,0]
        
        # {2} Discovery and abandon worse nests phase
        J  = np.random.permutation(N)
        K  = np.random.permutation(N)
        Xj = np.zeros([N, dim], dtype='float')
        Xk = np.zeros([N, dim], dtype='float')
        for i in range(N):
            Xj[i,:] = X[J[i],:]
            Xk[i,:] = X[K[i],:]
        
        Xnew  = np.zeros([N, dim], dtype='float') 
        
        for i in range(N): 
            Xnew[i,:] = X[i,:]
            r         = rand()
            for d in range(dim):
                # A fraction of worse nest is discovered with a probability
                if rand() < Pa:
                    Xnew[i,d] = X[i,d] + r * (Xj[i,d] - Xk[i,d])
                
                # Boundary
                Xnew[i,d] = boundary(Xnew[i,d], lb[0,d], ub[0,d])
        
        # Binary conversion
        Xbin = binary_conversion(Xnew, thres, N, dim)
        
        # Greedy selection
        for i in range(N):
            Fnew = Fun(xtrain, ytrain, Xbin[i,:], opts)
            if Fnew <= fit[i,0]:
                X[i,:]   = Xnew[i,:]
                fit[i,0] = Fnew             
                
            if fit[i,0] < fitG:
                Xgb[0,:] = X[i,:]
                fitG     = fit[i,0]
                
        # Store result
        curve[0,t] = fitG.copy()
        print("Generation:", t + 1)
        print("Best (CS):", curve[0,t])
        t += 1            

            
    # Best feature subset
    Gbin       = binary_conversion(Xgb, thres, 1, dim) 
    Gbin       = Gbin.reshape(dim)
    pos        = np.asarray(range(0, dim))    
    sel_index  = pos[Gbin == 1]
    num_feat   = len(sel_index)
    # Create dictionary
    cs_data = {'sf': sel_index, 'c': curve, 'nf': num_feat}
    
    return cs_data  

import numpy as np
from xgboost import XGBClassifier


# error rate
def error_rate(xtrain, ytrain, x, opts):
    # parameters
    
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
    

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
# from FS.pso import jfs   # change this to switch algorithm 
import matplotlib.pyplot as plt


# load data
import pandas as pd
df=pd.read_csv('D:/PHD/todapprandom3103.csv')
# df=pd.read_csv('D:/PHD/todapprandom1010t.csv')
df.columns
# df.drop(columns='Unnamed: 0',axis=1,inplace=True)
df.shape
data=df.to_numpy()
label=df['Label'].to_numpy()
feat=np.delete(data,24,axis=1)
print(label)
print(feat)


# split data into train & validation (70 -- 30)
xtrain, xtest, ytrain, ytest = train_test_split(feat, label, test_size=0.3, stratify=label, random_state=3)
fold = {'xt':xtrain, 'yt':ytrain, 'xv':xtest, 'yv':ytest}

# parameter

N    = 11    # number of particles
T    = 55   # maximum number of iterations
Pa  = 0.25   # discovery rate
opts = { 'fold':fold, 'N':N, 'T':T, 'Pa':Pa}

# opts = {'k':k, 'fold':fold, 'N':N, 'T':T}

# perform feature selection
fmdl = jfs(feat, label, opts)
sf   = fmdl['sf']
print("Selected Features:", sf)

# model with selected features
num_train = np.size(xtrain, 0)
num_valid = np.size(xtest, 0)
x_train   = xtrain[:, sf]
y_train   = ytrain.reshape(num_train)  # Solve bug
x_valid   = xtest[:, sf]
y_valid   = ytest.reshape(num_valid)  # Solve bug

mdl     = XGBClassifier(colsample_bytree=0.7,
                        gamma=0.0,
                        learning_rate=0.05, 
                        max_depth=6,
                        min_child_weight=1,  
                        n_estimators=50, 
                        subsample=1.0,
                        eval_metric='logloss',
                        objective='binary:logistic')

mdl.fit(x_train, y_train)

# accuracy
y_pred    = mdl.predict(x_valid)
Acc       = np.sum(y_valid == y_pred)  / num_valid
print("Accuracy:", 100 * Acc)

# number of selected features
num_feat = fmdl['nf']
print("Feature Size:", num_feat)

# plot convergence
curve   = fmdl['c']
curve   = curve.reshape(np.size(curve,1))
x       = np.arange(0, opts['T'], 1.0) + 1.0

fig, ax = plt.subplots()
ax.plot(x, curve, 'o-')
ax.set_xlabel('Number of Iterations')
ax.set_ylabel('Fitness')
ax.set_title('CS')
ax.grid()
plt.show()

timer(start_time)


# In[34]:


# JA
import warnings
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
    ub     = 1
    lb     = 0
    thres  = 0.5
    
    N          = opts['N']
    max_iter   = opts['T']
        
    # Dimension
    dim = np.size(xtrain, 1)
    if np.size(lb) == 1:
        ub = ub * np.ones([1, dim], dtype='float')
        lb = lb * np.ones([1, dim], dtype='float')
        
    # Initialize position 
    X     = init_position(lb, ub, N, dim)
    
    # Binary conversion
    Xbin  = binary_conversion(X, thres, N, dim)
    
    # Fitness at first iteration
    fit   = np.zeros([N, 1], dtype='float')
    Xgb   = np.zeros([1, dim], dtype='float')
    fitG  = float('inf')
    
    for i in range(N):
        fit[i,0] = Fun(xtrain, ytrain, Xbin[i,:], opts)
        if fit[i,0] < fitG:
            Xgb[0,:] = X[i,:]
            fitG     = fit[i,0]
    
    # Pre
    curve = np.zeros([1, max_iter], dtype='float') 
    t     = 0
    
    curve[0,t] = fitG.copy()
    print("Generation:", t + 1)
    print("Best (JA):", curve[0,t])
    t += 1
    
    while t < max_iter:  
        Xnew  = np.zeros([N, dim], dtype='float') 
        
        # Identify best & worst in population
        idx_max = np.argmax(fit)
        Xw      = X[idx_max,np.newaxis,:].copy()
        idx_min = np.argmin(fit)
        Xb      = X[idx_min,np.newaxis,:].copy()       
          
        for i in range(N):
            for d in range(dim):
                # Random numbers
                r1 = rand();
                r2 = rand();
                # Position update (1)
                Xnew[i,d] = X[i,d] + r1 * (Xb[0,d] - abs(X[i,d])) - r2 * (Xw[0,d] - abs(X[i,d])) 
                # Boundary
                Xnew[i,d] = boundary(Xnew[i,d], lb[0,d], ub[0,d])
                
        # Binary conversion
        Xbin = binary_conversion(Xnew, thres, N, dim)
        
        # Greedy selection
        for i in range(N):
            Fnew = Fun(xtrain, ytrain, Xbin[i,:], opts)
            if Fnew < fit[i,0]:
                X[i,:]   = Xnew[i,:]
                fit[i,0] = Fnew             
                
            if fit[i,0] < fitG:
                Xgb[0,:] = X[i,:]
                fitG     = fit[i,0]
             
        # Store result
        curve[0,t] = fitG.copy()
        print("Generation:", t + 1)
        print("Best (JA):", curve[0,t])
        t += 1            

            
    # Best feature subset
    Gbin       = binary_conversion(Xgb, thres, 1, dim) 
    Gbin       = Gbin.reshape(dim)
    pos        = np.asarray(range(0, dim))    
    sel_index  = pos[Gbin == 1]
    num_feat   = len(sel_index)
    # Create dictionary
    ja_data = {'sf': sel_index, 'c': curve, 'nf': num_feat}
    
    return ja_data      

import numpy as np
from xgboost import XGBClassifier


# error rate
def error_rate(xtrain, ytrain, x, opts):
    # parameters
    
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
    

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
# from FS.pso import jfs   # change this to switch algorithm 
import matplotlib.pyplot as plt


# load data
import pandas as pd
df=pd.read_csv('D:/PHD/todapprandom3103.csv')
# df=pd.read_csv('D:/PHD/todapprandom1010t.csv')
df.columns
# df.drop(columns='Unnamed: 0',axis=1,inplace=True)
df.shape
data=df.to_numpy()
label=df['Label'].to_numpy()
feat=np.delete(data,24,axis=1)
print(label)
print(feat)


# split data into train & validation (70 -- 30)
xtrain, xtest, ytrain, ytest = train_test_split(feat, label, test_size=0.3, stratify=label, random_state=3)
fold = {'xt':xtrain, 'yt':ytrain, 'xv':xtest, 'yv':ytest}

# parameter


N    = 11    # number of particles
T    = 55   # maximum number of iterations
opts = { 'fold':fold, 'N':N, 'T':T}

# opts = {'k':k, 'fold':fold, 'N':N, 'T':T}

# perform feature selection
fmdl = jfs(feat, label, opts)
sf   = fmdl['sf']
print("Selected Features:", sf)

# model with selected features
num_train = np.size(xtrain, 0)
num_valid = np.size(xtest, 0)
x_train   = xtrain[:, sf]
y_train   = ytrain.reshape(num_train)  # Solve bug
x_valid   = xtest[:, sf]
y_valid   = ytest.reshape(num_valid)  # Solve bug

mdl     = XGBClassifier(colsample_bytree=0.7,
                        gamma=0.0,
                        learning_rate=0.05, 
                        max_depth=6,
                        min_child_weight=1,  
                        n_estimators=50, 
                        subsample=1.0,
                        eval_metric='logloss',
                        objective='binary:logistic')

mdl.fit(x_train, y_train)

# accuracy
y_pred    = mdl.predict(x_valid)
Acc       = np.sum(y_valid == y_pred)  / num_valid
print("Accuracy:", 100 * Acc)

# number of selected features
num_feat = fmdl['nf']
print("Feature Size:", num_feat)

# plot convergence
curve   = fmdl['c']
curve   = curve.reshape(np.size(curve,1))
x       = np.arange(0, opts['T'], 1.0) + 1.0

fig, ax = plt.subplots()
ax.plot(x, curve, 'o-')
ax.set_xlabel('Number of Iterations')
ax.set_ylabel('Fitness')
ax.set_title('JA')
ax.grid()
plt.show()

timer(start_time)


# In[35]:


import warnings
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
# from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier


# error rate
def error_rate(xtrain, ytrain, x, opts):
    # parameters
#     k     = opts['k']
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
#     mdl     = KNeighborsClassifier(n_neighbors = k)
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


import numpy as np
from numpy.random import rand
# from FS.functionHO import Fun


def init_position(lb, ub, N, dim):
    X = np.zeros([N, dim], dtype='float')
    for i in range(N):
        for d in range(dim):
            X[i,d] = lb[0,d] + (ub[0,d] - lb[0,d]) * rand()        
    
    return X


def binary_conversion(X, thres, N, dim):
    Xbin = np.zeros([N, dim], dtype='int')
    for i in range(N):
        for d in range(dim):
            if X[i,d] > thres:
                Xbin[i,d] = 1
            else:
                Xbin[i,d] = 0
    
    return Xbin


def roulette_wheel(prob):
    num = len(prob)
    C   = np.cumsum(prob)
    P   = rand()
    for i in range(num):
        if C[i] > P:
            index = i;
            break
    
    return index


def jfs(xtrain, ytrain, opts):
    # Parameters
    ub       = 1
    lb       = 0
    thres    = 0.5    
    CR       = 0.8     # crossover rate
    MR       = 0.01    # mutation rate
    
    N        = opts['N']
    max_iter = opts['T']
    if 'CR' in opts:
        CR   = opts['CR'] 
    if 'MR' in opts: 
        MR   = opts['MR']  
 
     # Dimension
    dim = np.size(xtrain, 1)
    if np.size(lb) == 1:
        ub = ub * np.ones([1, dim], dtype='float')
        lb = lb * np.ones([1, dim], dtype='float')
        
    # Initialize position 
    X     = init_position(lb, ub, N, dim)
    
    # Binary conversion
    X     = binary_conversion(X, thres, N, dim)
    
    # Fitness at first iteration
    fit   = np.zeros([N, 1], dtype='float')
    Xgb   = np.zeros([1, dim], dtype='int')
    fitG  = float('inf')
    
    for i in range(N):
        fit[i,0] = Fun(xtrain, ytrain, X[i,:], opts)
        if fit[i,0] < fitG:
            Xgb[0,:] = X[i,:]
            fitG     = fit[i,0]
    
    # Pre
    curve = np.zeros([1, max_iter], dtype='float')
    t     = 0
    
    curve[0,t] = fitG.copy()
    print("Generation:", t + 1)
    print("Best (GA):", curve[0,t])
    t += 1
    
    while t < max_iter:
        # Probability
        inv_fit = 1 / (1 + fit)
        prob    = inv_fit / np.sum(inv_fit) 
 
        # Number of crossovers
        Nc = 0
        for i in range(N):
            if rand() < CR:
              Nc += 1
              
        x1 = np.zeros([Nc, dim], dtype='int')
        x2 = np.zeros([Nc, dim], dtype='int')
        for i in range(Nc):
            # Parent selection
            k1      = roulette_wheel(prob)
            k2      = roulette_wheel(prob)
            P1      = X[k1,:].copy()
            P2      = X[k2,:].copy()
            # Random one dimension from 1 to dim
            index   = np.random.randint(low = 1, high = dim-1)
            # Crossover
            x1[i,:] = np.concatenate((P1[0:index] , P2[index:]))
            x2[i,:] = np.concatenate((P2[0:index] , P1[index:]))
            # Mutation
            for d in range(dim):
                if rand() < MR:
                    x1[i,d] = 1 - x1[i,d]
                    
                if rand() < MR:
                    x2[i,d] = 1 - x2[i,d]

        
        # Merge two group into one
        Xnew = np.concatenate((x1 , x2), axis=0)
        
        # Fitness
        Fnew = np.zeros([2 * Nc, 1], dtype='float')
        for i in range(2 * Nc):
            Fnew[i,0] = Fun(xtrain, ytrain, Xnew[i,:], opts)
            if Fnew[i,0] < fitG:
                Xgb[0,:] = Xnew[i,:]
                fitG     = Fnew[i,0]
                   
        # Store result
        curve[0,t] = fitG.copy()
        print("Generation:", t + 1)
        print("Best (GA):", curve[0,t])
        t += 1
        
        # Elitism 
        XX  = np.concatenate((X , Xnew), axis=0)
        FF  = np.concatenate((fit , Fnew), axis=0)
        # Sort in ascending order
        ind = np.argsort(FF, axis=0)
        for i in range(N):
            X[i,:]   = XX[ind[i,0],:]
            fit[i,0] = FF[ind[i,0]]
       
            
    # Best feature subset
    Gbin       = Xgb[0,:]
    Gbin       = Gbin.reshape(dim)
    pos        = np.asarray(range(0, dim))    
    sel_index  = pos[Gbin == 1]
    num_feat   = len(sel_index)
    # Create dictionary
    ga_data = {'sf': sel_index, 'c': curve, 'nf': num_feat}
    
    return ga_data 

import pandas as pd
# df=pd.read_csv('D:/PILOT STUDY A1/C39attr.csv')
df=pd.read_csv('D:/PHD/todapprandom3103.csv')

df.columns
# df.drop(columns='Unnamed: 0',axis=1,inplace=True)
df.shape

data=df.to_numpy()
# print(data)
label=df['Label'].to_numpy()
feat=np.delete(data,24,axis=1)
print(label)
print(feat)

import numpy as np
import pandas as pd
# from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
# from FS.pso import jfs   # change this to switch algorithm 
import matplotlib.pyplot as plt

# df=pd.read_csv('D:/PILOT STUDY A1/C39attr.csv')
df=pd.read_csv('D:/PHD/todapprandom3103.csv')
df.columns
# df.drop(columns='Unnamed: 0',axis=1,inplace=True)
df.shape

data=df.to_numpy()
# print(data)
label=df['Label'].to_numpy()
feat=np.delete(data,24,axis=1)

# split data into train & validation (70 -- 30)
xtrain, xtest, ytrain, ytest = train_test_split(feat, label, test_size=0.3, stratify=label, random_state=3)
fold = {'xt':xtrain, 'yt':ytrain, 'xv':xtest, 'yv':ytest}

# parameter
# k    = 5     # k-value in KNN
N    = 11    # number of particles
T    = 55   # maximum number of iterations
CR  = 0.8      # crossover rate
MR  = 0.01     # mutation rate
opts = {'fold':fold, 'N':N, 'T':T, 'CR':CR, 'MR':MR}

# opts = {'k':k, 'fold':fold, 'N':N, 'T':T}

# perform feature selection
fmdl = jfs(feat, label, opts)
sf   = fmdl['sf']
print("Selected Features:", sf)

# model with selected features
num_train = np.size(xtrain, 0)
num_valid = np.size(xtest, 0)
x_train   = xtrain[:, sf]
y_train   = ytrain.reshape(num_train)  # Solve bug
x_valid   = xtest[:, sf]
y_valid   = ytest.reshape(num_valid)  # Solve bug
mdl     = XGBClassifier(colsample_bytree=0.7,
                        gamma=0.0,
                        learning_rate=0.05, 
                        max_depth=6,
                        min_child_weight=1,  
                        n_estimators=50, 
                        subsample=1.0, eval_metric='logloss',objective='binary:logistic')
# mdl       = KNeighborsClassifier(n_neighbors = k) 
mdl.fit(x_train, y_train)

# accuracy
y_pred    = mdl.predict(x_valid)
Acc       = np.sum(y_valid == y_pred)  / num_valid
print("Accuracy:", 100 * Acc)

# number of selected features
num_feat = fmdl['nf']

print("Feature Size:", num_feat)

# plot convergence
curve   = fmdl['c']
curve   = curve.reshape(np.size(curve,1))
x       = np.arange(0, opts['T'], 1.0) + 1.0

fig, ax = plt.subplots()
ax.plot(x, curve, 'o-')
ax.set_xlabel('Number of Iterations')
ax.set_ylabel('Fitness')
ax.set_title('GA')
ax.grid()
plt.show()

timer(start_time)


# In[71]:


def CountFrequency(my_list):
 
    # Creating an empty dictionary
    freq = {}
    for item in my_list:
        if (item in freq):
            freq[item] += 1
        else:
            freq[item] = 1
 
    for key, value in freq.items():
        print("% d : % d" % (key, value))
 
 
# Driver function
if __name__ == "__main__":
    my_list = [0, 7, 11, 12, 13, 16, 17, 18,  21, 22, 23,
               2, 4, 6, 7, 14, 18, 21, 23,
                7, 15, 16, 17, 18,
                2, 4, 5, 7, 8, 10, 16, 17, 18,
                2, 7, 9, 16, 17, 18, 19, 23,
                1, 7, 10, 14, 16, 17, 18, 19,
                1, 3, 5, 7, 9, 12, 14, 16, 17, 18, 23,
                1, 3, 7, 16, 17, 18,
                0, 7, 9, 16, 17, 18, 22,
                1, 5, 6, 7, 16, 17, 18,
                0, 6, 7, 8, 16, 18, 23,
                3, 7, 15, 16, 17, 18,
                4, 5, 6, 9, 10, 14, 15, 16, 17, 18, 19,
                1, 3, 6, 7, 8, 9, 10, 12, 13, 17, 18, 21, 22, 23,
                0, 5, 7, 12, 13, 15, 16, 18, 22,
                4, 7, 9, 11, 16, 18, 19, 23,
                0, 2,  4, 6, 8, 16, 17, 18, 22, 23,
                3, 7, 8, 11, 12, 16, 17, 18, 22, 23,
                0, 1, 2, 3, 5, 7, 8, 9, 10, 11, 13, 14, 16, 17, 18, 19, 23,
                3, 7, 11, 16, 17, 18, 19, 23,
                6, 7, 13, 16, 17, 18, 20, 21, 22,
                2, 7, 9, 16, 17, 18, 20, 23,
                1, 6, 7, 8, 16, 17, 18, 21,
                7, 6, 16, 17, 18,
                6, 7, 11, 14, 16, 17, 18, 21, 22
                ]
 
    CountFrequency(my_list)
    


# In[72]:


import operator
d = {0 :  6,
 7 :  23,
 11 :  6,
 12 :  5,
 13 :  5,
 16 :  23,
 17 :  21,
 18 :  25,
 21 :  6,
 22 :  8,
 23 :  12,
 2 :  6,
 4 :  5,
 6 :  10,
 14 :  6,
 15 :  4,
 5 :  6,
 8 :  7,
 10 :  5,
 9 :  8,
 19 :  6,
 1 :  7,
 3 :  7,
 20 :  2}
print('Original dictionary : ',d)
print("\n")
sorted_d = sorted(d.items(), key=operator.itemgetter(1))
print('Dictionary in ascending order by value : ',sorted_d)
print("\n")
sorted_d = dict( sorted(d.items(), key=operator.itemgetter(1),reverse=True))
print('Dictionary in descending order by value : ',sorted_d) 
print("\n")


# In[28]:


import matplotlib.pyplot as plt
# f = plt.figure()
# f.set_figwidth(40)
# f.set_figheight(11)
# plt.figure(figsize=(20,20))
# plt.figure().set_figwidth(150)

plt.rcParams["figure.figsize"] = (10,8)

x1=[0,4,8,12]
y1=[6, 8, 4, 2]

x2=[0, 3, 9, 12, 15, 18]
y2=[2, 1, 9, 6, 4, 3]



fig, ax=plt.subplots()
ax.set_title("Multiple plots example")
ax.set_xlabel("X Axis")
ax.set_ylabel("Y Axis")

la1, =ax.plot(x1,y1,  marker="^",markersize=15, color="green")
la1.set_label("First Plot")

la2, =ax.plot(x2,y2, marker="X", markersize=15,color="blue")
la2.set_label("Second Plot")

ax.legend(labelspacing = 3)
plt.show()


# In[29]:


# PSO with cross entropy as objective function


import warnings
warnings.filterwarnings("ignore", category=UserWarning)
import pandas as pd
import numpy as np
# df=pd.read_csv('D:/PILOT STUDY A1/C39attr.csv')
df=pd.read_csv('D:/PHD/todapprandom3103.csv')

df.columns
# df.drop(columns='Unnamed: 0',axis=1,inplace=True)
df.shape

data=df.to_numpy()
# print(data)
label=df['Label'].to_numpy()
feat=np.delete(data,24,axis=1)
print(label)
print(feat)


import pandas as pd
# from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
# from FS.pso import jfs   # change this to switch algorithm 
import matplotlib.pyplot as plt

# df=pd.read_csv('D:/PILOT STUDY A1/C39attr.csv')
df=pd.read_csv('D:/PHD/todapprandom3103.csv')
df.columns
# df.drop(columns='Unnamed: 0',axis=1,inplace=True)
df.shape

data=df.to_numpy()
# print(data)
label=df['Label'].to_numpy()
feat=np.delete(data,24,axis=1)

# split data into train & validation (70 -- 30)
xtrain, xtest, ytrain, ytest = train_test_split(feat, label, test_size=0.3, stratify=label, random_state=7)
fold = {'xt':xtrain, 'yt':ytrain, 'xv':xtest, 'yv':ytest}

# parameter
# k    = 5     # k-value in KNN
N    = 11    # number of particles
T    = 55   # maximum number of iterations
CR  = 0.8      # crossover rate
MR  = 0.01     # mutation rate
opts = {'fold':fold, 'N':N, 'T':T, 'CR':CR, 'MR':MR}


sf   =[18, 7, 16, 17, 23, 6, 22,9] # after 
print("Selected Features:", sf)

# model with selected features
num_train = np.size(xtrain, 0)
num_valid = np.size(xtest, 0)
x_train   = xtrain[:, sf]
y_train   = ytrain.reshape(num_train)  # Solve bug
x_valid   = xtest[:, sf]
y_valid   = ytest.reshape(num_valid)  # Solve bug
mdl     = XGBClassifier(colsample_bytree=0.7,
                        gamma=0.0,
                        learning_rate=0.05, 
                        max_depth=6,
                        min_child_weight=1,  
                        n_estimators=50, 
                        subsample=1.0, eval_metric='logloss',objective='binary:logistic')
# mdl       = KNeighborsClassifier(n_neighbors = k) 
mdl.fit(x_train, y_train)

# accuracy
y_pred    = mdl.predict(x_valid)
Acc       = np.sum(y_valid == y_pred)  / num_valid
print("Accuracy:", 100 * Acc)

from sklearn.metrics import confusion_matrix
cfm=confusion_matrix(y_valid, y_pred)
TN, FP, FN, TP = cfm.ravel()

# import seaborn as sns
# # sns.heatmap(cfm, annot=True, cmap="OrRd")
# sns.heatmap(cfm, annot=True, cmap="Greens_r")
# from sklearn.metrics import confusion_matrix
# cfm=confusion_matrix(y_valid, y_pred)
# TN, FP, FN, TP = cfm.ravel()
import matplotlib.pyplot as plt
plt.figure(figsize=(5,5), dpi=100)
sns.set(font_scale=1.1)
import seaborn as sns
# ax = sns.heatmap(cfm, annot=True)
ax = sns.heatmap(cfm, annot=True, fmt='d', cmap="Greens_r")
ax.set_xlabel("Predicted Diagnosis", fontsize=10, labelpad=20)
ax.xaxis.set_ticklabels(['Negative', 'Positive'])

ax.set_ylabel("Actual Diagnosis", fontsize=10, labelpad=20)
ax.yaxis.set_ticklabels(['Negative', 'Positive'])
ax.set_title("Confusion Matrix for the APD Detection Model", fontsize=10)
plt.show

print("Classification Accuracy:", (TP + TN) / float(TP + TN + FP + FN))
# Classification Error: Overall, how does the classifier predict incorrectly (Misclassification Rate)

print("Misclassification Rate: ",(FP + FN) / float(TP + TN + FP + FN))

# Recall: When the actual value is positive, how often is the prediction correct?
recall = TP / float(TP + FN)
print("Recall:",TP / float(TP + FN))

# Specificity: When the actual value is negative, how often is the prediction correct?

print("Specificity",TN / float(TN + FP))

# Precision: When a positive value is predicted, how often is the prediction correct?
precision = TP / float(TP + FP)
print("Precision", TP / float(TP + FP))

# F1 Score

print("F1 Score:", (2 * (precision * recall) / (precision + recall)))

# Plotting ROC Curve

y_pred_prob = mdl.predict_proba(x_valid)[:, 1]
# IMPORTANT: first argument is true values, second argument is predicted probabilities
print("AUC Score:",roc_auc_score(y_valid, y_pred_prob))

# calculate cross-validated AUC
from sklearn.model_selection import cross_val_score
print("Cross-Validated AUC Score:",cross_val_score(mdl, feat, label, cv=10, scoring='roc_auc').mean())


from sklearn.metrics import matthews_corrcoef
print( "MCC : ", matthews_corrcoef(y_valid, y_pred))

lrp=TP/FP
print("lrp", lrp)

lrn=FN/TN
print("lrn", lrn)

dor=(TP*TN)/(FP*FN)
print("Diagnostic odds ratio:", dor)


# In[15]:



get_ipython().run_line_magic('matplotlib', 'inline')
import matplotlib.pyplot as plt

y_pred_prob = mdl.predict_proba(x_valid)[:, 1]
from sklearn.metrics import roc_curve, roc_auc_score
fpr, tpr, thresholds = roc_curve(y_valid, y_pred_prob)
plt.plot(fpr, tpr)
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.0])
plt.title('ROC curve for APD classifier')
plt.xlabel('False Positive Rate (1 - Specificity)')
plt.ylabel('True Positive Rate (Sensitivity)')
plt.grid(True)


# In[ ]:


# cmap = [Accent, Accent_r, Blues, Blues_r, BrBG, BrBG_r, BuGn, BuGn_r, BuPu, 
# BuPu_r, CMRmap, CMRmap_r, Dark2, Dark2_r, GnBu, GnBu_r, Greens, Greens_r, 
# Greys, Greys_r, OrRd, OrRd_r, Oranges, Oranges_r, PRGn, PRGn_r, Paired, Paired_r, 
# Pastel1, Pastel1_r, Pastel2, Pastel2_r, PiYG, PiYG_r, PuBu, PuBuGn, PuBuGn_r, 
# PuBu_r, PuOr, PuOr_r, PuRd, PuRd_r, Purples, Purples_r, RdBu, RdBu_r, RdGy, RdGy_r, 
# RdPu, RdPu_r, RdYlBu, RdYlBu_r, RdYlGn, RdYlGn_r, Reds, Reds_r, Set1, Set1_r, 
# Set2, Set2_r, Set3, Set3_r, Spectral, Spectral_r, Wistia, Wistia_r, YlGn, YlGnBu, 
# YlGnBu_r, YlGn_r, YlOrBr, YlOrBr_r, YlOrRd, YlOrRd_r, afmhot, afmhot_r, autumn,
# autumn_r, binary, binary_r, bone, bone_r, brg, brg_r, bwr, bwr_r, cividis, 
# cividis_r, cool, cool_r, coolwarm, coolwarm_r, copper, copper_r, cubehelix, 
# cubehelix_r, flag, flag_r, gist_earth, gist_earth_r, gist_gray, gist_gray_r,
# gist_heat, gist_heat_r, gist_ncar, gist_ncar_r, gist_rainbow, gist_rainbow_r, 
# gist_stern, gist_stern_r, gist_yarg, gist_yarg_r, gnuplot, gnuplot2, gnuplot2_r, 
# gnuplot_r, gray, gray_r, hot, hot_r, hsv, hsv_r, icefire, icefire_r, inferno, 
# inferno_r, jet, jet_r, magma, magma_r, mako, mako_r, nipy_spectral, nipy_spectral_r,
# ocean, ocean_r, pink, pink_r, plasma, plasma_r, prism, prism_r, rainbow, rainbow_r, 
# rocket, rocket_r, seismic, seismic_r, spring, spring_r, summer, summer_r, tab10, 
# tab10_r, tab20, tab20_r, tab20b, tab20b_r, tab20c, tab20c_r, terrain, terrain_r, 
# viridis, viridis_r, vlag, vlag_r, winter, winter_r]


# In[66]:


import pandas as pd
# df=pd.read_csv('D:/PILOT STUDY A1/C39attr.csv')
df=pd.read_csv('D:/PHD/todapprandom3103.csv')

df.columns
# df.drop(columns='Unnamed: 0',axis=1,inplace=True)
df.shape

data=df.to_numpy()
# print(data)
label=df['Label'].to_numpy()
feat=np.delete(data,24,axis=1)
print(label)
print(feat)

import numpy as np
import pandas as pd
# from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
# from FS.pso import jfs   # change this to switch algorithm 
import matplotlib.pyplot as plt

# df=pd.read_csv('D:/PILOT STUDY A1/C39attr.csv')
df=pd.read_csv('D:/PHD/todapprandom3103.csv')
df.columns
# df.drop(columns='Unnamed: 0',axis=1,inplace=True)
df.shape

data=df.to_numpy()
# print(data)
label=df['Label'].to_numpy()
feat=np.delete(data,24,axis=1)

# split data into train & validation (70 -- 30)
xtrain, xtest, ytrain, ytest = train_test_split(feat, label, test_size=0.3, stratify=label, random_state=7)
fold = {'xt':xtrain, 'yt':ytrain, 'xv':xtest, 'yv':ytest}

# parameter
# k    = 5     # k-value in KNN
N    = 11    # number of particles
T    = 55   # maximum number of iterations
CR  = 0.8      # crossover rate
MR  = 0.01     # mutation rate
opts = {'fold':fold, 'N':N, 'T':T, 'CR':CR, 'MR':MR}

# opts = {'k':k, 'fold':fold, 'N':N, 'T':T}

# perform feature selection


# fmdl = jfs(feat, label, opts)
sf   = [7, 18, 16, 17, 23, 11, 3, 12, 13, 2, 6, 14, 10, 1]
# sf   = [1, 5, 6, 7, 16, 17, 18]
print("Selected Features:", sf)

# model with selected features
num_train = np.size(xtrain, 0)
num_valid = np.size(xtest, 0)
x_train   = xtrain[:, sf]
y_train   = ytrain.reshape(num_train)  # Solve bug
x_valid   = xtest[:, sf]
y_valid   = ytest.reshape(num_valid)  # Solve bug
mdl     = XGBClassifier(colsample_bytree=0.7,
                        gamma=0.0,
                        learning_rate=0.05, 
                        max_depth=6,
                        min_child_weight=1,  
                        n_estimators=50, 
                        subsample=1.0, eval_metric='logloss',objective='binary:logistic')
# mdl       = KNeighborsClassifier(n_neighbors = k) 
mdl.fit(x_train, y_train)

# accuracy
y_pred    = mdl.predict(x_valid)
Acc       = np.sum(y_valid == y_pred)  / num_valid
print("Accuracy:", 100 * Acc)


# In[43]:


# # l1=[7, 18, 16, 17, 23, 11, 3, 12, 13, 2, 6, 14, 10, 1, 0, 21, 22, 8, 9, 19, 4, 5, 15, 20]
# l1=[7, 18, 16, 17, 23]
# l1=[7, 18, 16, 17, 23, 11, 3]
# l1=[7, 18, 16, 17, 23, 11, 3, 12, 13, 2, 6, 14, 10, 1, 0, 21, 22, 8, 9, 19, 4, 5, 15, 20]
# l1=[7, 18, 16, 17, 23, 11, 3, 12, 13, 2, 6, 14, 10, 1, 0, 21, 22, 8, 9, 19, 4, 5, 15, 20]
# l1=[7, 18, 16, 17, 23, 11, 3, 12, 13, 2, 6, 14, 10, 1, 0, 21, 22, 8, 9, 19, 4, 5, 15, 20]

# l1.sort()
# print(l1)


# In[74]:


# l1=[18, 7, 16, 17, 23, 6, 22, 9, 8, 1, 3, 0, 11, 21, 2, 14, 5, 19, 12, 13, 4, 10, 15, 20]
l1=[18, 7, 16, 17, 23, 6, 22, 9, 8, 1, 3, 0, 11, 21, 2, 14, 5, 19, 12, 13, 4, 10, 15, 20]
l1.sort()
print(l1)

