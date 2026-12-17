from step01_load import load_video
import cv2
from step04_Lucas_Kanade_flow import lucas_kanade
import numpy as np

def lucas_kanade_solve(frames, fps, blur = True):

    vector_field = np.full((frames.shape[1], frames.shape[2], frames.shape[0], 2), np.nan) # H, W, T, 2: u, v
    if blur:
        for i in range(len(frames)):
            frames[i] = cv2.GaussianBlur(frames[i], (5, 5), 0) # 5x5 Gaussian; sigma 0 lets OpenCV pick it from the size (about 1.1 px)

    #loop for the video, frame by frame
    for i in range(len(frames) - 1):
        print(f"pair {i + 1} of {len(frames) - 1}", end="\r")   # progress on one line; the full clip takes several minutes
        It = frames[i + 1] - frames[i]  # time derivative as the frame difference (a one-sided difference)
        Iy, Ix = np.gradient(frames[i])  # brightness gradient of frame

        #loop for a frame, pixel by pixel
        for row in range(2, frames[i].shape[0] - 2):
            for column in range(2, frames[i].shape[1] - 2):
                sol, _, gram = lucas_kanade(Ix, Iy, It, row, column)
                values, _ = np.linalg.eigh(gram)
                lamda_min = values[0]
                if lamda_min > 12: 
                    vector_field[row, column, i] = sol
                else :
                    vector_field[row, column, i] = np.nan # ignore result if too much noise in the window

    print()                    # end the progress line
    return vector_field        # after the frame loop, not inside it, so every pair is solved first

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    
    import os

    frames, fps = load_video('data/walk.mov')

    # Test on a known motion first: frame 0 and the same frame moved 1 px to the right, so every
    # arrow that is drawn should point right with length 1. Passed on 15 Dec, so the default is now
    # the whole video. Set test = True to go back to the rolled pair.
    test = False
    if test:
        frames = np.stack((frames[0], np.roll(frames[0], 1, axis=1)), axis=0)

    # The whole clip takes several minutes, so the result is saved once and loaded on later runs.
    # Set recompute = True after changing the solver (the threshold, the blur, the mask), or the old
    # saved field is shown. float32 halves the file, about 70 MB for still.mov; data/ is not committed.
    recompute = False
    flow_path = 'data/lk_flow_walk.npy'
    if not test and not recompute and os.path.exists(flow_path):
        vector_field = np.load(flow_path)
        print(f"loaded {flow_path}")
    else:
        # The solver blurs the frames it is given in place, so hand it a copy and keep the originals to draw on.
        vector_field = lucas_kanade_solve(frames.copy(), fps)   # shape (H, W, T, 2): u is [..., 0], v is [..., 1]
        if not test:
            np.save(flow_path, vector_field.astype(np.float32))
            print(f"saved {flow_path}")

    step = 8                                   # one arrow every 8 pixels, or the picture is unreadable
    H, W = frames.shape[1], frames.shape[2]
    rows, cols = np.mgrid[0:H:step, 0:W:step]  # row and column of every pixel where an arrow starts

    fig, ax = plt.subplots()
    img = ax.imshow(frames[0], cmap='gray')
    # quiver takes x (columns) first, then y (rows): the opposite of array indexing.
    # angles='xy' with scale_units='xy' draws each arrow from (x, y) to (x + u, y + v) in pixels, so a
    # positive v points down the image, the same way the rows count. scale=0.1 draws the arrows 10 times
    # their true length, since the motions are about 1 px. NaN vectors are simply not drawn.
    q = ax.quiver(cols, rows,
                  vector_field[::step, ::step, 0, 0], vector_field[::step, ::step, 0, 1],
                  color='red', angles='xy', scale_units='xy', scale=0.1)
    ax.set_title('pair 0')

    def update(i):
        img.set_data(frames[i])     # frame i, drawn with the flow from the pair (i, i + 1)
        q.set_UVC(vector_field[::step, ::step, i, 0], vector_field[::step, ::step, i, 1])
        ax.set_title(f'pair {i}')
        return img, q

    n_pairs = len(frames) - 1
    # Keep the name anim: an animation that is not stored in a variable is thrown away and never plays.
    # interval is the time between frames in milliseconds, so 1000 / fps plays at real speed.
    anim = FuncAnimation(fig, update, frames=n_pairs, interval=1000 / fps)
    # anim.save('data/flow.gif', writer='pillow', fps=fps)   # uncomment to keep a copy
    plt.show()
