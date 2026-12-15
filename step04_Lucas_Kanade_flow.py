from step01_load import load_video
import cv2
import numpy as np
import matplotlib.pyplot as plt


def lucas_kanade(Ix, Iy, It, row, column, half=2, check = False):
    # Lucas-Kanade on one window centred on (row, column).
    # Every pixel in the window gives one equation, Ix*u + Iy*v = -It (brightness constancy plus
    # a first-order Taylor expansion). The window has more equations than unknowns, so least
    # squares picks the (u, v) whose total squared miss is smallest.
    rows = slice(row - half, row + half + 1)       # slice(a, b) means the same as a:b inside brackets
    cols = slice(column - half, column + half + 1) # half = 2 gives a 5x5 window, 25 pixels

    # A has one row per pixel. Column 1 holds the x slopes and multiplies u, column 2 holds the
    # y slopes and multiplies v. .ravel() reads each 5x5 block row by row, so the same position
    # in every list is the same pixel.
    A = np.column_stack((Ix[rows, cols].ravel(), Iy[rows, cols].ravel()))   # shape (25, 2)
    b = -It[rows, cols].ravel()                                             # shape (25,), minus the time derivative

    sol = np.linalg.lstsq(A, b, rcond=None)[0]       # least squares, solved through a QR factorisation
    if check:
        sol_normal = np.linalg.solve(A.T @ A, A.T @ b)   # the same answer from the normal equations A^T A x = A^T b
        return sol, sol_normal, A.T @ A                  # A^T A holds sum Ix^2, sum IxIy and sum Iy^2 for the window
    return sol, None, A.T @ A

if __name__ == "__main__":
    frames, fps = load_video('data/still.mov')

    # Blur before taking derivatives. On sharp texture the slope changes within one pixel, and the
    # central-difference Ix no longer matches the one-sided It from the roll. A blurred frame keeps
    # the slope nearly constant over the 1 px shift, so It = -Ix*u holds.
    blur = True
    f0 = frames[0]                                   # first frame
    if blur:
        f0 = cv2.GaussianBlur(f0, (5, 5), 0)         # 5x5 Gaussian; sigma 0 lets OpenCV pick it from the size (about 1.1 px)

    # Synthetic test: the same frame moved 1 px to the right, so the true motion is (u, v) = (1, 0).
    # np.roll wraps the last column round to column 0, so column 0 is not real motion; keep windows away from it.
    f1 = np.roll(f0, 1, axis=1)

    Iy, Ix = np.gradient(f0)   # brightness gradient of f0 (central differences): rows first (y, down), then columns (x, right)
    It = f1 - f0               # time derivative as the frame difference (a one-sided difference)

    # Task 3: one 5x5 window at several centres in the textured bottom strip.
    # (87, 62) has gradients pointing many ways and recovers (1, 0). (85, 40) sits across
    # horizontal bands, its gradients point mostly up and down, and the horizontal motion is poorly measured.
    for row, column in [(87, 62), (85, 40), (90, 100), (88, 20)]:
        sol, sol_normal, M = lucas_kanade(Ix, Iy, It, row, column)
        print(f"window ({row}, {column}): u = {sol[0]:.3f}, v = {sol[1]:.3f} px/frame | "
              f"normal equations agree: {np.allclose(sol, sol_normal)} | "
              f"sum Ix^2 = {M[0, 0]:.0f}, sum Iy^2 = {M[1, 1]:.0f}, sum IxIy = {M[0, 1]:.0f}")

    for i in [(87, 62), (85, 40), (77, 100)]:
        values, vecs = np.linalg.eigh(lucas_kanade(Ix, Iy, It, *i)[2])   # eigenvalues and eigenvectors of A^T A
        print(f"window {i}: eigenvalues = {values}, eigenvectors = {vecs}")

    print(f"edge window (77, 100): (u, v) = {lucas_kanade(Ix, Iy, It, 77, 100)[0]}")   # accurate here only because f1 is a perfect copy

    # Task 4, noise run. Real video is never a perfect copy, so add random noise of sigma brightness
    # levels to f1, solve again, and repeat 200 times. The noise goes straight into It, so into b.
    # Theory: the spread of the answers along a window's weak direction (the eigenvector of the
    # smaller eigenvalue of A^T A) should be about sigma / sqrt(lambda_min).
    rng = np.random.default_rng(0)        # fixed seed, so a rerun gives the same numbers
    sigma = 1.0
    windows = [(87, 62), (85, 40), (77, 100)]
    solutions = {w: [] for w in windows}  # one list of 200 answers per window
    for trial in range(200):
        It_noisy = (f1 + rng.normal(0, sigma, f1.shape)) - f0   # same shift, new noise each trial
        for w in windows:
            solutions[w].append(lucas_kanade(Ix, Iy, It_noisy, *w)[0])

    for w in windows:
        sols = np.array(solutions[w])                            # shape (200, 2): one (u, v) per trial
        values, vecs = np.linalg.eigh(lucas_kanade(Ix, Iy, It, *w)[2])
        weak = vecs[:, 0]                                        # weak direction: eigenvector of the smaller eigenvalue
        spread_weak = np.std(sols @ weak)                        # spread of the answers measured along that direction
        print(f"window {w}: spread of u = {np.std(sols[:, 0]):.3f}, spread of v = {np.std(sols[:, 1]):.3f} | "
              f"along the weak direction = {spread_weak:.3f}, predicted sigma / sqrt(lambda_min) = {sigma / np.sqrt(values[0]):.3f}")

    # Task 2 picture: the three derivatives on one shared scale, so their brightness can be compared directly
    lim = max(np.abs(Ix).max(), np.abs(Iy).max(), np.abs(It).max())

    fig, ax = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)   # 2 rows, 2 columns of panels
    ax[0, 0].imshow(f0, cmap="gray")
    ax[0, 0].set_title("f0 (blurred)" if blur else "f0")
    ax[0, 1].imshow(Ix, cmap="gray", vmin=-lim, vmax=lim)
    ax[0, 1].set_title("Ix (brightness slope to the right)")
    ax[1, 0].imshow(Iy, cmap="gray", vmin=-lim, vmax=lim)
    ax[1, 0].set_title("Iy (brightness slope downwards)")
    ax[1, 1].imshow(It, cmap="gray", vmin=-lim, vmax=lim)
    ax[1, 1].set_title("It = f1 - f0")
    plt.show()
