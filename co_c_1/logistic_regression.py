import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

x_train = np.array([0., 1, 2, 3, 4, 5])
y_train = np.array([0,  0, 0, 1, 1, 1])
def sigmoid(z):
    y=1/(1+np.exp(-z))
    return y
