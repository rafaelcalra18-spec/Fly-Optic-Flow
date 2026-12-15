from step01_load import load_video
import cv2
import numpy as np

def farneback_solve(frames):
    vector_field = np.full((frames.shape[1], frames.shape[2], frames.shape[0], 2), np.nan) # H, W, T, 2: u, v

    #loop for the video, frame by frame
    for i in range(len(frames) - 1):
        print(f"pair {i + 1} of {len(frames) - 1}", end="\r")   # progress on one line; the full clip takes several minutes
        flow = cv2.calcOpticalFlowFarneback(frames[i], frames[i + 1], None, 0.5, 3, 15, 3, 5, 1.2, 0)
        vector_field[:, :, i] = flow

    print()                    # end the progress line
    return vector_field        # after the frame loop, not inside it, so every pair is solved first

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    import os
    frames, fps = load_video('data/still.mov')

    # The whole clip takes several minutes, so the result is saved once and loaded on later runs.
    # Set recompute = True after changing the solver (the threshold, the blur, the mask), or the old
    # saved field is shown. float32 halves the file, about 70 MB for still.mov; data/ is not committed.
    recompute = True
    flow_path = 'data/fb_flow_still.npy'
    if not recompute and os.path.exists(flow_path):
        vector_field = np.load(flow_path)
        print(f"loaded {flow_path}")
    else:
        vector_field = farneback_solve(frames.copy())   # shape (H, W, T, 2): u is [..., 0], v is [..., 1]
        np.save(flow_path, vector_field.astype(np.float32))

    step = 8                                   # one arrow every 8 pixels, or the picture is unreadable
    H, W = frames.shape[1], frames.shape[2]
    rows, cols = np.mgrid[0:H:step, 0:W:step]  # row and column of every pixel where an arrow starts

    # How much longer than true size the arrows are drawn: scale=0.1 draws them 10 times longer,
    # right for still.mov (about 0.4 px/frame). turn.mov moves up to about 5 px/frame, so use 0.5 there,
    # or the arrows run off the picture.
    scale = 0.1

    fig, ax = plt.subplots()
    img = ax.imshow(frames[0], cmap='gray')
    # quiver takes x (columns) first, then y (rows): the opposite of array indexing.
    # angles='xy' with scale_units='xy' draws each arrow from (x, y) to (x + u, y + v) in pixels, so a
    # positive v points down the image, the same way the rows count. Farneback has no mask, so every
    # pixel gets an arrow, including its guesses on flat wall.
    q = ax.quiver(cols, rows,
                  vector_field[::step, ::step, 0, 0], vector_field[::step, ::step, 0, 1],
                  color='red', angles='xy', scale_units='xy', scale=scale)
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
    # anim.save('data/fb_flow.gif', writer='pillow', fps=fps)   # uncomment to keep a copy
    plt.show()
