#!/usr/bin/env python
# coding: utf-8

# In[1]:


#PSO with Accuracy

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
    my_list = [
                0, 1, 7, 13, 15, 16, 17, 18, 19, 20, 21, 23,
                1, 7, 8, 12, 15, 16, 17, 18, 21, 23,
                3, 5, 6, 7, 9, 11, 12, 13, 16, 17, 18, 19, 23,
                3, 6, 7, 10, 14, 15, 16, 17, 18, 19, 23,
                6, 7, 9, 16, 17, 18, 19, 21, 23,
                1, 5, 6, 7, 17, 18, 19, 20, 22,
                0, 1, 2, 3, 4, 7, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23,
                0, 7, 10, 12, 13, 14, 16, 17, 18,
                2, 5, 6, 7, 11, 13, 14, 15, 16, 17, 18, 19, 21, 23,
                3, 7, 11, 13, 14, 16, 17, 18, 19, 23,
                0,4, 7, 9, 11, 17, 18, 22,
                1, 4, 7, 8, 9, 16, 17, 18, 22, 23,
                0,4, 5, 7, 9, 17, 18,
                3, 7, 9, 13, 14, 15, 16, 17, 18, 22, 23,
                0, 2, 7, 11, 12, 16, 17, 18, 21, 22, 23,
                0, 2, 7, 14, 16, 18, 23,
                6, 7, 12, 14, 15, 16, 17, 18, 19, 23,
                5, 7, 11, 13, 14, 16, 17, 18, 19, 21, 23,
                1, 4, 5, 7, 16, 17, 18,
                0, 1, 2, 7, 9, 12, 16, 17, 18, 21, 23,
                7, 14, 17, 18, 19,
                2, 3, 5, 7, 8, 16, 17, 18, 19, 20, 23,
                2, 3, 7, 11, 14, 16, 17, 18, 19, 23,
                3, 7, 9, 12, 13, 14, 16, 17, 18,
                4, 5, 7, 8, 12, 13, 16, 17, 18, 22

                ]
    
 
    CountFrequency(my_list)
    


# In[3]:


import operator
d = {0 :  8,
 1 :  7,
 7 :  25,
 13 :  10,
 15 :  6,
 16 :  21,
 17 :  24,
 18 :  25,
 19 :  13,
 20 :  3,
 21 :  8,
 23 :  17,
 8 :  4,
 12 :  9,
 3 :  8,
 5 :  8,
 6 :  6,
 9 :  8,
 11 :  7,
 10 :  2,
 14 :  12,
 22 :  7,
 2 :  7,
 4 :  6}
print('Original dictionary : ',d)
print("\n")
sorted_d = sorted(d.items(), key=operator.itemgetter(1))
print('Dictionary in ascending order by value : ',sorted_d)
print("\n")
sorted_d = dict( sorted(d.items(), key=operator.itemgetter(1),reverse=True))
print('Dictionary in descending order by value : ',sorted_d) 
print("\n")


# In[9]:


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
xtrain, xtest, ytrain, ytest = train_test_split(feat, label, test_size=0.3, stratify=label, random_state=3)
fold = {'xt':xtrain, 'yt':ytrain, 'xv':xtest, 'yv':ytest}

# parameter
# k    = 5     # k-value in KNN
N    = 11    # number of particles
T    = 55   # maximum number of iterations
CR  = 0.8      # crossover rate
MR  = 0.01     # mutation rate
opts = {'fold':fold, 'N':N, 'T':T, 'CR':CR, 'MR':MR}

sf   =[7, 18, 17, 16, 23, 19, 14, 13] # after 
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

from sklearn.metrics import confusion_matrix, roc_auc_score
cfm=confusion_matrix(y_valid, y_pred)
TN, FP, FN, TP = cfm.ravel()

import seaborn as sns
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


# In[10]:


# GWO Cross Entropy Objective Function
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
    my_list = [
                1, 7, 15, 17, 18, 23,
                3, 7, 16, 18, 20,
                7, 8, 17, 18, 19, 23,
                7, 13, 15, 17, 18, 21, 23,
                0, 7, 8, 15, 17, 18, 23,
                5, 7, 11, 17, 18, 19, 23,
                5, 7, 15, 17, 18, 19,
                7, 15, 17, 18, 19, 21, 22, 23,
                1, 7, 15, 17, 18, 23,
                4, 7, 10, 15, 16, 18, 20,
                0, 4, 7, 12, 13, 18, 20, 23,
                1, 7, 15, 17, 18, 21, 22,
                7, 13, 15, 17, 18, 20, 21, 23,
                1, 7, 17, 18, 19, 20, 21, 23,
                7, 10, 17, 18, 19, 23,
                2, 7, 10, 16, 17, 18,
                1, 7, 13, 17, 18, 22, 23,
                1, 7, 11, 13, 17, 18, 21, 23,
                7, 15, 16, 18, 19, 23,
                4, 5, 7, 11, 12, 16, 17, 18, 20,
                7, 12, 16, 18, 20,
                1, 2, 3, 4, 5, 7, 9, 10, 16, 17, 18,
                7, 8, 14, 15, 18, 20, 21, 23,
                1, 7, 15, 17, 18, 23,
                2, 7, 8, 12, 15, 18, 21, 23


                ]
    
 
    CountFrequency(my_list)
    


# In[12]:


import operator
d = {1 :  8,
 7 :  25,
 15 :  13,
 17 :  18,
 18 :  25,
 23 :  17,
 3 :  2,
 16 :  7,
 20 :  8,
 8 :  4,
 19 :  7,
 13 :  5,
 21 :  8,
 0 :  2,
 5 :  4,
 11 :  3,
 22 :  3,
 4 :  4,
 10 :  4,
 12 :  4,
 2 :  3,
 9 :  1,
 14 :  1}
print('Original dictionary : ',d)
print("\n")
sorted_d = sorted(d.items(), key=operator.itemgetter(1))
print('Dictionary in ascending order by value : ',sorted_d)
print("\n")
sorted_d = dict( sorted(d.items(), key=operator.itemgetter(1),reverse=True))
print('Dictionary in descending order by value : ',sorted_d) 
print("\n")


# In[13]:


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
xtrain, xtest, ytrain, ytest = train_test_split(feat, label, test_size=0.3, stratify=label, random_state=3)
fold = {'xt':xtrain, 'yt':ytrain, 'xv':xtest, 'yv':ytest}

# parameter
# k    = 5     # k-value in KNN
N    = 11    # number of particles
T    = 55   # maximum number of iterations
CR  = 0.8      # crossover rate
MR  = 0.01     # mutation rate
opts = {'fold':fold, 'N':N, 'T':T, 'CR':CR, 'MR':MR}

sf   =[7, 18, 17, 23, 15, 1, 20] # after 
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

from sklearn.metrics import confusion_matrix, roc_auc_score
cfm=confusion_matrix(y_valid, y_pred)
TN, FP, FN, TP = cfm.ravel()

import seaborn as sns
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


# GWO Accuracy Objective Function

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
    my_list = [
                
                2, 7, 10, 16, 17, 18, 19, 23,
                3, 7, 10, 11, 14, 16, 19, 20,
                2, 3, 7,9, 15, 16, 17, 18, 19, 23,
                7, 16, 17, 18,
                2, 7, 8, 9, 16, 17, 18, 23,
                0, 4, 7, 15, 16, 23,
                2, 7, 13, 17, 18, 19, 20, 21,
                2, 3, 7, 15, 16, 17, 18, 23,
                0, 1, 2, 4, 5, 7, 16, 17, 21, 22,
                7, 9, 14, 16, 17, 18, 19, 23,
                2, 4, 6, 7, 13, 17, 18,
                5, 7, 8, 11, 12, 15, 16, 17, 18,
                7, 17, 18, 22,
                2, 7, 14, 16, 17, 18, 19, 23,
                5, 7, 8, 10, 12, 15, 16, 17, 18,
                7, 16, 18, 20,
                7,15, 17, 18,
                6, 7, 8, 9, 14, 16, 17, 18, 20, 23,
                4, 7, 16, 17, 18,
                3, 7, 16, 17, 18, 19, 22, 23,
                1, 7, 8, 11, 13, 14,16, 17, 18,
                3, 4, 7, 8, 12, 17, 18, 19, 22,
                1, 7, 10, 16, 17, 19, 20, 23,
                5, 7, 8, 11, 15, 16, 17, 18, 22, 23,
                2, 7, 9, 16, 17, 18, 19, 23


                ]
    
 
    CountFrequency(my_list)
    


# In[17]:


import operator
d = {2 :  9,
 7 :  25,
 10 :  4,
 16 :  20,
 17 :  22,
 18 :  21,
 19 :  10,
 23 :  12,
 3 :  5,
 11 :  4,
 14 :  5,
 20 :  5,
 9 :  5,
 15 :  7,
 8 :  7,
 0 :  2,
 4 :  5,
 13 :  3,
 21 :  2,
 1 :  3,
 5 :  4,
 22 :  5,
 6 :  2,
 12 :  3}
print('Original dictionary : ',d)
print("\n")
sorted_d = sorted(d.items(), key=operator.itemgetter(1))
print('Dictionary in ascending order by value : ',sorted_d)
print("\n")
sorted_d = dict( sorted(d.items(), key=operator.itemgetter(1),reverse=True))
print('Dictionary in descending order by value : ',sorted_d) 
print("\n")


# In[18]:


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
xtrain, xtest, ytrain, ytest = train_test_split(feat, label, test_size=0.3, stratify=label, random_state=3)
fold = {'xt':xtrain, 'yt':ytrain, 'xv':xtest, 'yv':ytest}

# parameter
# k    = 5     # k-value in KNN
N    = 11    # number of particles
T    = 55   # maximum number of iterations
CR  = 0.8      # crossover rate
MR  = 0.01     # mutation rate
opts = {'fold':fold, 'N':N, 'T':T, 'CR':CR, 'MR':MR}

sf   =[7, 17, 18, 16, 23, 19, 2, 15] # after 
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

from sklearn.metrics import confusion_matrix, roc_auc_score
cfm=confusion_matrix(y_valid, y_pred)
TN, FP, FN, TP = cfm.ravel()

import seaborn as sns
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


# In[19]:


# JA Cross Entropy Objective Function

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
    my_list = [
                        
                1, 2, 4, 5, 7, 8, 15, 18, 20, 23,
                0, 4, 7, 14, 17, 18, 23,
                1, 3, 4, 7, 11, 18, 20, 22, 23,
                7, 15, 16, 17, 18,
                2, 3, 4, 7, 8, 11, 15, 16, 17, 18, 22,
                4, 7, 13, 14, 15, 16, 17, 18, 20, 22,
                3, 6, 7, 9, 12, 17, 18, 19, 21, 22,
                2, 7, 8, 16, 17, 18, 23,
                2, 3, 4, 5, 7, 11, 14, 15, 16, 17, 18, 20, 21,
                7, 8, 14, 15, 17, 18, 22, 23,
                1, 7, 14, 17, 18, 20, 21, 23,
                0, 5, 7, 10, 11, 13, 14, 15, 17, 18, 19, 22,
                7, 15, 16, 18, 19, 21,
                5, 7, 15, 16, 17, 18, 19, 20, 22,
                0, 1, 3, 7, 17, 18, 21, 22, 23,
                6, 7, 10, 13, 15, 17, 18, 19, 23,
                5, 7, 8, 11, 16, 17, 18, 21, 22, 23,
                5, 7, 9, 10, 14, 16, 17, 18, 20, 21,
                2, 7, 10, 16, 17, 18,
                3, 6, 7, 11, 15, 18, 20, 22, 23,
                0, 1, 2, 5, 6, 7, 17, 18, 19, 20, 23,
                0, 2, 5, 7, 8, 9, 13, 16, 17, 18, 20, 21, 22,
                2, 7, 8, 9, 10, 11, 14, 15, 16, 17, 18, 20, 22,
                0, 4, 5, 7, 16, 18, 19, 22, 23,
                0, 2, 5, 7, 11, 13, 14, 16, 17, 18, 23


                ]
    
 
    CountFrequency(my_list)
    


# In[20]:


import operator
d = {1 :  5,
 2 :  9,
 4 :  7,
 5 :  10,
 7 :  25,
 8 :  7,
 15 :  12,
 18 :  25,
 20 :  11,
 23 :  13,
 0 :  7,
 14 :  9,
 17 :  20,
 3 :  6,
 11 :  8,
 22 :  13,
 16 :  14,
 13 :  5,
 6 :  4,
 9 :  4,
 12 :  1,
 19 :  7,
 21 :  8,
 10 :  5}
print('Original dictionary : ',d)
print("\n")
sorted_d = sorted(d.items(), key=operator.itemgetter(1))
print('Dictionary in ascending order by value : ',sorted_d)
print("\n")
sorted_d = dict( sorted(d.items(), key=operator.itemgetter(1),reverse=True))
print('Dictionary in descending order by value : ',sorted_d) 
print("\n")


# In[23]:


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
xtrain, xtest, ytrain, ytest = train_test_split(feat, label, test_size=0.3, stratify=label, random_state=3)
fold = {'xt':xtrain, 'yt':ytrain, 'xv':xtest, 'yv':ytest}

# parameter
# k    = 5     # k-value in KNN
N    = 11    # number of particles
T    = 55   # maximum number of iterations
CR  = 0.8      # crossover rate
MR  = 0.01     # mutation rate
opts = {'fold':fold, 'N':N, 'T':T, 'CR':CR, 'MR':MR}

sf   =[7, 18, 17, 16, 23,22, 15, 20, 5, 2, 14, 11] # after 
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

from sklearn.metrics import confusion_matrix, roc_auc_score
cfm=confusion_matrix(y_valid, y_pred)
TN, FP, FN, TP = cfm.ravel()

import seaborn as sns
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


# In[24]:


# JA Accuracy Objective Function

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
    my_list = [
                
                1, 7, 9, 14, 15, 16, 17, 18, 22, 23,
                4, 7, 8, 11, 12, 14, 16, 17, 18,
                2, 7, 8, 9, 11, 16, 17, 18, 21, 22, 23,
                3, 7, 9, 11, 16, 17, 18,
                2, 3, 7, 13, 15, 17, 18, 19,
                2, 3, 7, 11, 16, 17, 18,
                2, 7, 11, 16, 17,18, 19, 20, 23,
                1, 7, 8, 11, 14, 16, 17, 18, 22, 23,
                1, 7, 11, 12, 15, 16, 17, 18, 19, 23,
                1, 6, 7, 10, 11, 16, 18, 19,
                5, 7, 8, 9, 11, 14, 16, 17, 18,
                7, 16, 17, 23,
                4, 7, 10, 11, 12, 14, 15, 16, 17, 18, 19,
                2, 5, 7, 8, 11, 12, 16, 17, 18, 21,
                0, 7, 8, 9, 15, 16, 17,  18, 21, 23,
                1, 7, 10, 12, 16, 17, 18, 19, 23,
                6, 7, 11, 12, 13, 16, 17, 18, 19, 23,
                0, 7, 11, 13, 14, 16, 17, 18, 19, 21, 23,
                7, 8, 9, 16, 17, 18, 19, 23,
                2, 7, 9, 15, 16, 17, 18, 21,
                0, 1, 5, 7, 8, 9, 12, 13, 16, 17, 18, 19, 23,
                4, 7, 8, 10, 12, 14, 15, 16, 17, 18, 20,
                0, 2, 3, 4, 5, 7, 13, 14, 15, 16, 17, 18, 19, 21, 22, 23,
                0, 2, 7, 13, 15, 16, 17, 18, 19, 23,
                4, 6, 7, 9, 12, 16, 17, 18, 19, 23


                ]
    
 
    CountFrequency(my_list)
    


# In[25]:


import operator
d = { 1 :  6,
 7 :  25,
 9 :  9,
 14 :  8,
 15 :  9,
 16 :  24,
 17 :  24,
 18 :  24,
 22 :  4,
 23 :  15,
 4 :  5,
 8 :  9,
 11 :  13,
 12 :  9,
 2 :  8,
 21 :  6,
 3 :  4,
 13 :  6,
 19 :  13,
 20 :  2,
 6 :  3,
 10 :  4,
 5 :  4,
 0 :  5}
print('Original dictionary : ',d)
print("\n")
sorted_d = sorted(d.items(), key=operator.itemgetter(1))
print('Dictionary in ascending order by value : ',sorted_d)
print("\n")
sorted_d = dict( sorted(d.items(), key=operator.itemgetter(1),reverse=True))
print('Dictionary in descending order by value : ',sorted_d) 
print("\n")


# In[26]:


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
xtrain, xtest, ytrain, ytest = train_test_split(feat, label, test_size=0.3, stratify=label, random_state=3)
fold = {'xt':xtrain, 'yt':ytrain, 'xv':xtest, 'yv':ytest}

# parameter
# k    = 5     # k-value in KNN
N    = 11    # number of particles
T    = 55   # maximum number of iterations
CR  = 0.8      # crossover rate
MR  = 0.01     # mutation rate
opts = {'fold':fold, 'N':N, 'T':T, 'CR':CR, 'MR':MR}

sf   =[7, 16, 17, 18, 23, 11, 19, 9, 15, 8] # after 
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

from sklearn.metrics import confusion_matrix, roc_auc_score
cfm=confusion_matrix(y_valid, y_pred)
TN, FP, FN, TP = cfm.ravel()

import seaborn as sns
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


# In[27]:


# CS Cross Entropy Objective Function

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
    my_list = [
                
                1, 3, 4, 6, 9, 10, 12,13, 16, 17, 18, 19,
                1, 6, 7, 15, 16, 17, 18, 23,
                0, 7, 9, 11, 16, 17, 18,
                3, 5, 7, 13, 16, 17, 18, 20, 23,
                2, 7, 8, 12, 16, 17, 18,
                2, 3, 7, 10, 12, 15, 17, 18, 23,
                0, 2, 5, 7, 8, 14, 18, 19, 20, 23,
                7, 10, 15, 16, 18, 21,
                0, 2, 3, 4, 7, 14, 17, 18, 23,
                7, 8, 14, 15, 17, 18, 19, 20, 21, 23,
                2, 4, 7, 10, 17, 18, 19, 23,
                1,3,4,7,8, 10, 11, 15, 17, 18, 19, 23,
                0, 5, 7, 12, 13, 15, 17, 18, 21, 22, 23,
                5, 7, 10, 11, 18, 19, 22, 23,
                6, 8, 11, 12, 18, 23,
                0, 1, 7, 15, 17, 18, 19, 23,
                2, 5, 7, 11, 12, 14, 15, 17, 18, 19, 22, 23,
                1, 7, 11, 15, 17, 18, 19, 23,
                0, 1, 5, 7, 8, 11, 13, 15,17, 18,
                5, 7, 8, 14, 16, 17, 18, 19, 20, 22,
                1, 6, 7, 10, 12, 15, 17, 18, 19, 20, 23,
                0, 5, 7, 11, 16, 18, 19,
                1, 3, 5, 7, 8, 14, 17, 18, 19, 20, 23,
                5, 7, 9, 17, 18, 19, 21, 23,
                0, 4, 7, 10, 17, 18, 19, 23


                ]
    
 
    CountFrequency(my_list)
    


# In[28]:


import operator
d = {1 :  8,
 3 :  6,
 4 :  5,
 6 :  4,
 9 :  3,
 10 :  8,
 12 :  7,
 13 :  4,
 16 :  8,
 17 :  20,
 18 :  25,
 19 :  15,
 7 :  23,
 15 :  11,
 23 :  18,
 0 :  8,
 11 :  8,
 5 :  10,
 20 :  6,
 2 :  6,
 8 :  8,
 14 :  6,
 21 :  4,
 22 :  4}
print('Original dictionary : ',d)
print("\n")
sorted_d = sorted(d.items(), key=operator.itemgetter(1))
print('Dictionary in ascending order by value : ',sorted_d)
print("\n")
sorted_d = dict( sorted(d.items(), key=operator.itemgetter(1),reverse=True))
print('Dictionary in descending order by value : ',sorted_d) 
print("\n")


# In[29]:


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
xtrain, xtest, ytrain, ytest = train_test_split(feat, label, test_size=0.3, stratify=label, random_state=3)
fold = {'xt':xtrain, 'yt':ytrain, 'xv':xtest, 'yv':ytest}

# parameter
# k    = 5     # k-value in KNN
N    = 11    # number of particles
T    = 55   # maximum number of iterations
CR  = 0.8      # crossover rate
MR  = 0.01     # mutation rate
opts = {'fold':fold, 'N':N, 'T':T, 'CR':CR, 'MR':MR}

sf   =[18, 7, 17, 23, 19, 15, 5, 1, 10] # after 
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

from sklearn.metrics import confusion_matrix, roc_auc_score
cfm=confusion_matrix(y_valid, y_pred)
TN, FP, FN, TP = cfm.ravel()

import seaborn as sns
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


# In[30]:


# CS Accuracy Objective Function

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
    my_list = [
                
                    2, 3, 7, 11, 12, 17, 18, 19, 20, 23,
                    2, 7, 11, 15, 16, 17, 18, 23,
                    2, 6, 7, 8, 11, 12, 14, 16, 17,
                    4, 7, 8, 9, 10, 12, 17, 18, 19, 21,
                    4, 9, 8, 11, 12, 13, 15, 16, 17, 18, 22,
                    2, 5, 7, 9, 11, 16, 17, 18, 21, 23,
                    5, 7, 8, 11, 13, 14, 16, 17, 18, 19, 21, 23,
                    0, 1, 2, 7, 11, 16, 17, 18, 19, 21, 23,
                    2, 3, 6, 7, 12, 16, 17, 18, 19, 20, 23,
                    0, 4, 7, 8, 16,
                    1,2,6, 7, 9, 11, 15, 16, 17, 18, 19, 20, 21, 23,
                    5, 7, 11, 12, 14, 16, 17, 18, 19, 23,
                    6, 7, 8, 9, 10,12,14, 16, 17, 18, 20,
                    3, 4, 7, 8, 12, 18, 20,
                    1, 3, 7, 9, 10, 13, 14, 15, 16, 17, 19,
                    1, 2, 3, 7, 9, 16, 17, 18, 27, 23,
                    0, 1, 4, 7, 8, 9, 15, 17, 18, 21,
                    0, 1, 4, 6, 7, 9, 11, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
                    1, 2, 3, 4, 5, 9, 10, 14, 16, 17, 19, 21,
                    0, 2, 7, 13, 14, 16, 17, 18, 19, 23,
                    1, 3, 7, 13, 15,16, 17, 18, 19, 23,
                    5, 7, 8, 14, 16, 17, 18, 23,
                    0, 2, 3, 7, 14, 15, 16, 17, 19, 20, 22, 23,
                    0, 7, 9, 11, 13, 15, 16, 17, 18, 19, 22, 23,
                    4, 7, 9, 14, 15, 16, 17, 18, 19, 20, 23


                ]
    
 
    CountFrequency(my_list)
    


# In[31]:


import operator
d = {2 :  11,
 3 :  8,
 7 :  23,
 11 :  11,
 12 :  8,
 17 :  23,
 18 :  20,
 19 :  15,
 20 :  8,
 23 :  16,
 15 :  10,
 16 :  21,
 6 :  5,
 8 :  9,
 14 :  11,
 4 :  8,
 9 :  12,
 10 :  4,
 21 :  8,
 13 :  6,
 22 :  4,
 5 :  5,
 0 :  7,
 1 :  8,
 27 :  1}
print('Original dictionary : ',d)
print("\n")
sorted_d = sorted(d.items(), key=operator.itemgetter(1))
print('Dictionary in ascending order by value : ',sorted_d)
print("\n")
sorted_d = dict( sorted(d.items(), key=operator.itemgetter(1),reverse=True))
print('Dictionary in descending order by value : ',sorted_d) 
print("\n")


# In[32]:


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
xtrain, xtest, ytrain, ytest = train_test_split(feat, label, test_size=0.3, stratify=label, random_state=3)
fold = {'xt':xtrain, 'yt':ytrain, 'xv':xtest, 'yv':ytest}

# parameter
# k    = 5     # k-value in KNN
N    = 11    # number of particles
T    = 55   # maximum number of iterations
CR  = 0.8      # crossover rate
MR  = 0.01     # mutation rate
opts = {'fold':fold, 'N':N, 'T':T, 'CR':CR, 'MR':MR}

sf   =[7, 17, 16, 18, 23, 19, 9, 2, 11, 14] # after 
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

from sklearn.metrics import confusion_matrix, roc_auc_score
cfm=confusion_matrix(y_valid, y_pred)
TN, FP, FN, TP = cfm.ravel()

import seaborn as sns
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


# In[33]:


# GA Cross Entropy Objective Function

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
    my_list = [
                
                    1, 7, 8, 10, 15, 18, 19, 23,
                    3, 7, 12, 17, 18, 23,
                    1, 2, 5, 7, 17, 18, 22, 23,
                    0, 3, 7, 15, 16, 18,
                    1, 5, 7, 11, 15, 17, 18, 20, 22, 23,
                    1, 4, 7,  10, 15, 17, 18, 19, 23,
                    5, 7, 10, 12, 17, 18, 23,
                    2, 7, 12, 15, 17, 18, 19, 23,
                    0, 1, 6, 7, 10, 12, 13, 14, 16, 17, 18, 20,
                    3, 7, 14, 15, 16, 18, 19, 21, 22,
                    1, 5, 7, 10, 13, 14, 17, 18, 20, 23,
                    0, 1, 2, 4, 5, 7, 10, 14, 15, 16, 18, 19, 21,
                    0, 5, 7, 17, 18, 20, 22, 23,
                    0, 5, 6, 7, 8, 10, 14, 17, 18, 19,
                    7, 16, 18, 19, 20,
                    1, 2, 5, 7, 8, 10, 11, 14, 16, 17, 18, 20,
                    0, 1, 5, 6, 7, 10, 12, 13, 16, 17, 18, 20, 21,
                    2, 7, 8, 9, 10, 12, 13, 14, 16, 17, 18, 19, 21,
                    0, 1, 2, 4, 7, 10, 12, 13, 15, 17, 18, 23,
                    6, 7, 10, 17, 18, 19, 23,
                    4, 7, 10, 12, 17, 18, 20, 23,
                    5, 6, 10, 15, 18, 19, 23,
                    7, 17, 18, 28,
                    6, 7, 10, 14, 18, 19, 20,
                    7, 17, 18, 23
                ]
    
 
    CountFrequency(my_list)
    


# In[34]:


import operator
d = {1 :  10,
 7 :  24,
 8 :  4,
 10 :  15,
 15 :  9,
 18 :  25,
 19 :  11,
 23 :  14,
 3 :  3,
 12 :  8,
 17 :  18,
 2 :  6,
 5 :  10,
 22 :  4,
 0 :  7,
 16 :  8,
 11 :  2,
 20 :  9,
 4 :  4,
 6 :  6,
 13 :  5,
 14 :  8,
 21 :  4,
 9 :  1,
 28 :  1}
print('Original dictionary : ',d)
print("\n")
sorted_d = sorted(d.items(), key=operator.itemgetter(1))
print('Dictionary in ascending order by value : ',sorted_d)
print("\n")
sorted_d = dict( sorted(d.items(), key=operator.itemgetter(1),reverse=True))
print('Dictionary in descending order by value : ',sorted_d) 
print("\n")


# In[35]:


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
xtrain, xtest, ytrain, ytest = train_test_split(feat, label, test_size=0.3, stratify=label, random_state=3)
fold = {'xt':xtrain, 'yt':ytrain, 'xv':xtest, 'yv':ytest}

# parameter
# k    = 5     # k-value in KNN
N    = 11    # number of particles
T    = 55   # maximum number of iterations
CR  = 0.8      # crossover rate
MR  = 0.01     # mutation rate
opts = {'fold':fold, 'N':N, 'T':T, 'CR':CR, 'MR':MR}

sf   =[18, 7, 17, 10, 23, 19, 1, 5, 15] # after 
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

from sklearn.metrics import confusion_matrix, roc_auc_score
cfm=confusion_matrix(y_valid, y_pred)
TN, FP, FN, TP = cfm.ravel()

import seaborn as sns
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


# In[38]:


# GA Accuracy Objective Function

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
    my_list = [
                7, 15, 17, 18, 
                2, 4, 7, 9, 11, 16, 17, 18, 19, 23,
                1, 5, 6, 7, 12, 16, 17, 18, 19, 22, 23,
                3, 7, 8, 13, 14, 16, 17, 18, 20, 22,
                0, 3, 4, 7, 9, 11, 12, 13, 16, 17, 18, 19, 23,
                2, 3, 7, 13, 16, 17, 18, 19, 21,
                2, 5, 7, 11, 14, 16, 17, 18, 19, 23,
                4, 7, 9, 11, 12, 16, 17, 18, 19, 20,
                1, 3, 4, 7, 8, 9, 12, 13, 16, 17, 18, 19, 23,
                3, 5, 7, 8, 9, 12, 16, 17, 18,
                3, 7, 8, 12, 13, 16, 17, 18, 19, 23,
                1, 2, 4, 7, 9, 10, 11, 12, 17, 18, 19, 20,
                2, 7, 11, 16, 17, 18, 19, 20, 23,
                7, 10, 11, 14, 16, 17, 23,
                3, 7, 9, 11, 15, 16, 17, 18, 19, 23,
                5, 7, 8, 9, 12, 13, 16, 17, 18,
                3, 5, 7, 12, 13, 17, 18, 20,
                2, 7, 8, 12, 14, 15, 16, 17, 18, 19, 21, 23,
                0, 2, 4, 5, 7, 11, 13, 14, 15, 16, 17, 18, 19,
                1, 2, 5, 6, 7, 8, 11, 15, 16, 17, 18, 19, 23,
                6, 7, 12, 14, 15, 16, 17, 18, 19, 23,
                7, 17, 18,
                7, 10, 11, 16, 19, 22, 23,
                1, 4, 6, 7, 8, 15, 16, 18, 19, 20, 21, 22,
                0, 1, 3, 5, 7, 8, 11, 13, 14, 16, 18, 20, 21, 23

                ]
    
 
    CountFrequency(my_list)
    


# In[39]:


import operator
d = {7 :  25,
 15 :  7,
 17 :  22,
 18 :  23,
 2 :  8,
 4 :  7,
 9 :  8,
 11 :  12,
 16 :  21,
 19 :  17,
 23 :  14,
 1 :  6,
 5 :  8,
 6 :  4,
 12 :  11,
 22 :  4,
 3 :  9,
 8 :  9,
 13 :  9,
 14 :  7,
 20 :  7,
 0 :  3,
 21 :  4,
 10 :  3}
print('Original dictionary : ',d)
print("\n")
sorted_d = sorted(d.items(), key=operator.itemgetter(1))
print('Dictionary in ascending order by value : ',sorted_d)
print("\n")
sorted_d = dict( sorted(d.items(), key=operator.itemgetter(1),reverse=True))
print('Dictionary in descending order by value : ',sorted_d) 
print("\n")


# In[40]:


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
xtrain, xtest, ytrain, ytest = train_test_split(feat, label, test_size=0.3, stratify=label, random_state=3)
fold = {'xt':xtrain, 'yt':ytrain, 'xv':xtest, 'yv':ytest}

# parameter
# k    = 5     # k-value in KNN
N    = 11    # number of particles
T    = 55   # maximum number of iterations
CR  = 0.8      # crossover rate
MR  = 0.01     # mutation rate
opts = {'fold':fold, 'N':N, 'T':T, 'CR':CR, 'MR':MR}

sf   =[7, 18, 17, 16, 19, 23, 11, 12, 3, 8] # after 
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

from sklearn.metrics import confusion_matrix, roc_auc_score
cfm=confusion_matrix(y_valid, y_pred)
TN, FP, FN, TP = cfm.ravel()

import seaborn as sns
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


# In[ ]:




