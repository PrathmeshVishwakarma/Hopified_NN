import numpy as np
from tensorflow.keras.datasets import mnist
import matplotlib.pyplot as plt

(x_train, y_train), (x_test, y_test) = mnist.load_data()

zero = x_train[1]
zero = np.where(zero > 127, 1, -1).flatten()
one = x_train[8]
one = np.where(one > 127, 1, -1).flatten()
two = x_train[199]
two = np.where(two > 127, 1, -1).flatten()
three = x_train[7]
three = np.where(three > 127, 1, -1).flatten()
four = x_train[2]
four = np.where(four > 127, 1, -1).flatten()
five = x_train[316]
five = np.where(five > 127, 1, -1).flatten()
six = x_train[18]
six = np.where(six > 127, 1, -1).flatten()
seven = x_train[599]
seven = np.where(seven > 127, 1, -1).flatten()
eight = x_train[46]
eight = np.where(eight > 127, 1, -1).flatten()
nine = x_train[22]
nine = np.where(nine > 127, 1, -1).flatten()
# digits = np.array([zero, one, two, three, four, five, six, seven, eight, nine])
digits = np.array([four, five])

w = np.zeros((28*28, 28*28))
for digit in digits:
    w += np.outer(digit, digit)
np.fill_diagonal(w, 0)  # no self-connections

np.save("weights.npy", w)