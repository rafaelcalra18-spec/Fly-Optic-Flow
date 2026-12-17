import numpy as np
import matplotlib.pyplot as plt
from step03_lowpass import lowpass


def reichardt_test(v, lamda, dx, times, tau, fps, c):
    w = 2 * np.pi * v / lamda        # temporal frequency of the grating at a receptor
    phi = 2 * np.pi * dx / lamda     # phase lag of B behind A

    A = 1 + c * np.cos(w * times)          # whole signal at receptor A
    B = 1 + c * np.cos(w * times - phi)    # whole signal at receptor B

    lpA = lowpass(A, tau, fps)             # filter each whole signal once
    lpB = lowpass(B, tau, fps)

    R = lpA * B - lpB * A                  # both arms, element by element
    return R, A, B, lpA, lpB


if __name__ == "__main__":
    fps = 100000
    times = np.arange(0, 5, 1/ fps)       # 5 s, so plenty of periods remain after 20 tau
    v, lamda, dx, tau, c = 1.0, 0.1, 0.025, 0.1, 1.0

    R, A, B, lpA, lpB = reichardt_test(v, lamda, dx, times, tau, fps, c)

    fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True)
    ax1.plot(times, B, label="B")
    ax1.plot(times, lpA, label="LP(A)")
    ax1.legend()
    ax2.plot(times, R)
    ax2.axvline(20 * tau, color="gray", ls="--")   # end of the start-up
    ax2.set_xlabel("time (s)")
    ax2.set_ylabel("R(t)")
    #plt.show()
    phi = 2 * np.pi * dx / lamda 
    w = 2 * np.pi * v / lamda  
    prediction = c**2 *np.sin(phi)*(w*tau)/(1+(w*tau)**2) # analytical prediction of the Reichardt output
    R_av = np.average(R[int(20*tau*fps):]) # average after the start-up
    print(f"Average R: {R_av}")
    print(f"Prediction: {prediction}")