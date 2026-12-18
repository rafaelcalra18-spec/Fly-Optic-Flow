import numpy as np
import matplotlib.pyplot as plt
import cv2
from step03_lowpass import lowpass

def Reichardt_solve(frames, fps, tau):
    # frames: 3D array of shape (T, H, W)
    # fps: frames per second
    # tau: time constant for lowpass filter

    num_frames, height, width = frames.shape
    times = np.arange(num_frames) / fps  # time vector

    # Initialize arrays for the Reichardt output and lowpass filtered signals
    R_field = np.full((height, width, num_frames, 2), np.nan)  # H, W, T, 2: Rh, Rv
    lp_frames = lowpass(frames, tau, fps) # T, H, W
    lp_frames = np.transpose(lp_frames, (1, 2, 0)) # H, W, T
    frames = np.transpose(frames, (1, 2, 0)) # H, W, T

    R_field[:, :-1, :, 0] = lp_frames[:, :-1, :] * frames[:, 1:, :] - frames[:, :-1, :] * lp_frames[:, 1:, :]
    R_field[:-1, :, :, 1] = lp_frames[:-1, :, :] * frames[1:, :, :] - frames[:-1, :, :] * lp_frames[1:, :, :]

    return R_field


if __name__ == "__main__":
    fps, tau = 30, 0.1                  # tau = 3 frames
    T, H, W = 200, 64, 64
    lam, v, c = 16, 1, 0.5              # stripe width (px), speed (px/frame), contrast

    # Vertical stripes moving right: frames[t, y, x] = 1 + c cos(2 pi (x - v t) / lam)
    t = np.arange(T)[:, None, None]
    x = np.arange(W)[None, None, :]
    frames = np.broadcast_to(1 + c * np.cos(2 * np.pi * (x - v * t) / lam), (T, H, W)).astype(float)

    R_field = Reichardt_solve(frames, fps, tau)

    start = int(20 * tau * fps)         # skip the start-up: 60 frames
    print("R_h:", np.nanmean(R_field[:, :, start:, 0]))
    print("R_v:", np.nanmean(R_field[:, :, start:, 1]))