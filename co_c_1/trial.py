import copy, math
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
w=0
b=0
data=pd.read_csv("Student_Performance.csv")
data["Extracurricular Activities"]=data["Extracurricular Activities"].map({"Yes":1 , "No":0})
df=data.to_numpy()
X_train=df[0:1000,:-1]
Y_train=df[0:1000,-1]
X_test=df[1000:1010,:-1]
Y_test=df[1000:1010,-1]
print(X_train.shape)
plt.subplot(1, 5, 1)
plt.scatter(X_train[:,0],Y_train)
plt.subplot(1, 5, 2)
plt.scatter(X_train[:,1],Y_train)
plt.subplot(1, 5, 3)
plt.scatter(X_train[:,2],Y_train)
plt.subplot(1, 5, 4)
plt.scatter(X_train[:,3],Y_train)
plt.subplot(1, 5, 5)
plt.scatter(X_train[:,4],Y_train)
plt.show()