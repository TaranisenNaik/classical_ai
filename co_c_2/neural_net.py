import numpy as np
import matplotlib.pyplot as plt
import coffy_data as data
X = np.array(data.X)
Y = np.array(data.Y)


def sigmoid(z):
    y = 1/(1+np.exp(-z))
    return y


g = sigmoid


def my_dense(a_in, W, b):

    a_out = g(np.matmul(a_in, W)+b)
    return a_out


def my_sequential(x, W1, b1, W2, b2):
    a1 = my_dense(x,  W1, b1)
    a2 = my_dense(a1, W2, b2)
    return (a2)


W1_tmp = np.array([[-8.93,  0.29, 12.9], [-0.1,  -7.32, 10.81]])
b1_tmp = np.array([-9.82, -9.28,  0.96])
W2_tmp = np.array([[-31.18], [-27.59], [-32.56]])
b2_tmp = np.array([15.41])


def my_predict(X, W1, b1, W2, b2):
    m = X.shape[0]
    p = np.zeros((m, 1))
    for i in range(m):
        p[i, 0] = my_sequential(X[i], W1, b1, W2, b2)
    return (p)


X_tst = np.array([
    [200, 13.9],  # postive example
    [200, 17]])   # negative example

# remember to normalize
predictions = my_predict(X, W1_tmp, b1_tmp, W2_tmp, b2_tmp)
yhat = np.zeros_like(predictions)
for i in range(len(predictions)):
    if predictions[i] >= 0.5:
        yhat[i] = 1
    else:
        yhat[i] = 0
print(f"decisions = \n{yhat}")
# print(X.shape,W1_tmp.shape)
# x=np.array([185.31763812365773,12.693964573656494])
# y_pred=seq(x,W1_tmp,b1_tmp,W2_tmp,b2_tmp)
# print(y_pred)
# for i in range(Y.shape[0]):
#     print(Y[i],y_pred[i])
