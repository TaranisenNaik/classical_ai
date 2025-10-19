import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
w = 0
b = 0
data = pd.read_csv("Salary_dataset.csv")
x_train = np.array(data["YearsExperience"])
y_train = np.array(data["Salary"])
# x_train = np.array([1.0, 2.0])
# y_train = np.array([300.0, 500.0])


def predict(w, x, b):
    s = x.shape[0]
    y = np.zeros(s)
    for i in range(s):
        y[i] = w*x[i]+b
    return y


def cost(w, b, x, y):
    cost_s = 0
    m = x.shape[0]
    for i in range(m):
        l = (w*x[i]+b-y[i])**2
        cost_s += l
    cost_s /= (2*m)
    return cost_s


def gradiant(w, b, x, y):
    dw = 0
    db = 0
    s = x.shape[0]
    for i in range(s):
        dw += (w*x[i]+b-y[i])*x[i]
        db += (w*x[i]+b-y[i])
    dw /= s
    db /= s
    return dw, db


alpha = 0.01


def gradient_descent(x, y, alpha, w, b):
    dw, db = gradiant(w, b, x, y)
    w = w-alpha*dw
    b = b-alpha*db
    return w, b


loss = cost(w, b, x_train, y_train)
i = 0
print(i, "loss", loss, "w", w, "b", b)
cond = True
while (cond):
    i += 1
    w, b = gradient_descent(x_train, y_train, alpha, w, b)

    new_loss = cost(w, b, x_train, y_train)
    if loss-new_loss < 1:
        cond = False
    loss = new_loss
    print(i, "loss", loss, "w", w, "b", b)
    y_predict = predict(w, x_train, b)
    # plt.plot(x_train,y_predict,c='r')


y_predict = predict(w, x_train, b)
plt.plot(x_train, y_predict, c='b')
plt.scatter(x_train, y_train)
plt.show()
