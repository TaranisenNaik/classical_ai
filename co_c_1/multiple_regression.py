import copy
import math
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
w = 0
b = 0
data = pd.read_csv("Student_Performance.csv")
data["Extracurricular Activities"] = data["Extracurricular Activities"].map({
                                                                            "Yes": 1, "No": 0})
df = data.to_numpy()
X_train = df[0:2000, :-1]
Y_train = df[0:2000, -1]
X_test = df[1000:1010, :-1]
Y_test = df[1000:1010, -1]
# X_train = np.array([[2104, 5, 1, 45], [1416, 3, 2, 40], [852, 2, 1, 35]])
# Y_train = np.array([460, 232, 178])
print(X_train.shape, Y_train.shape)
w = np.zeros(X_train.shape[1])
b = 0
print(w)


def predict(w, x, b):
    y = np.dot(w, x)+b
    return y


def cost(w, b, x, y):
    cost_s = 0
    m = x.shape[0]
    for i in range(m):
        l = (np.dot(w, x[i])+b-y[i])**2
        cost_s += l
    cost_s /= (2*m)
    return cost_s


def gradiant(w, b, x, y):

    s = x.shape[0]
    dw = np.zeros(X_train.shape[1])
    db = 0
    for i in range(s):
        dw += (np.dot(w, x[i])+b-y[i])*x[i]
        db += (np.dot(w, x[i])+b-y[i])
    dw /= s
    db /= s
    return dw, db


alpha = 5.0e-6


def gradient_descent(x, y, alpha, w, b):
    dw, db = gradiant(w, b, x, y)
    w = w-alpha*dw
    b = b-alpha*db
    return w, b


loss = cost(w, b, X_train, Y_train)
i = 0
print(i, "loss", loss, "w", w, "b", b)
cond = True
while (cond):
    i += 1
    w, b = gradient_descent(X_train, Y_train, alpha, w, b)

    new_loss = cost(w, b, X_train, Y_train)
    if loss-new_loss < 1:
        cond = False
    loss = new_loss
    print(i, "loss", loss, "w", w, "b", b)
    plt.scatter(i, loss)
for i in range(10):
    print(Y_test[i], predict(w, X_test[i], b))
# plt.show()


# w1=np.array([ 0.39133535, 18.75376741, -53.36032453, -26.42131618])
# b1=785.1811367994083
# print(cost(w1,b1,X_train, Y_train))
# tmp_dj_db, tmp_dj_dw = gradiant(w1,b1,X_train, Y_train)
# print(f'dj_db at initial w,b: {tmp_dj_db}')
# print(f'dj_dw at initial w,b: \n {tmp_dj_dw}')
