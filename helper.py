import matplotlib.pyplot as plt
import numpy as np


def show_array(img): # Visualize images(array)
    side = int(np.sqrt(img.shape[0]))
    img = img.reshape((side, side))
    # print(img.shape)
    plt.imshow(img, cmap="gray")
    plt.show()

def reconstruct_image(w, state, steps=10):
    n = len(state)
    state = state.copy()
    for _ in range(steps):
        for i in range(n):  # asynchronous update
            s = np.dot(w[i], state)
            state[i] = 1 if s >= 0 else -1
    return state