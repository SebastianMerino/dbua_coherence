from pathlib import Path
import numpy as np
import jax.numpy as jnp
from jax import jit
from das import das
from paths import time_of_flight
from scipy.io import loadmat, savemat
from tqdm import tqdm
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
from jaxopt import OptaxSolver
import optax
from losses import *
import time
import jax

N_ITERS = 301
LEARNING_RATE = 10
ASSUMED_C = 1420  # [m/s]

# B-mode limits in m
BMODE_X_MIN = -12e-3
BMODE_X_MAX = 12e-3
BMODE_Z_MIN = 0e-3
BMODE_Z_MAX = 40e-3

# Sound speed grid in m
SOUND_SPEED_X_MIN = -12e-3
SOUND_SPEED_X_MAX = 12e-3
SOUND_SPEED_Z_MIN = 0e-3
SOUND_SPEED_Z_MAX = 40e-3
SOUND_SPEED_NXC = 19
SOUND_SPEED_NZC = 31

# Phase estimate kernel size in samples
NXK, NZK = 5, 5

# Phase estimate patch grid size in samples
NXP, NZP = 34, 34
PHASE_ERROR_X_MIN = -20e-3
PHASE_ERROR_X_MAX = 20e-3
PHASE_ERROR_Z_MIN = 4e-3
PHASE_ERROR_Z_MAX = 44e-3

# Loss options
# -"pe" for phase error
# -"sb" for speckle brightness
# -"cf" for coherence factor
# -"lc" for lag one coherence
# -"lmc" for lag m coherence
# -"slsc" for slsc coherence

LOSS = "slscg"
MAX_LAG = 5

# Data options:
# (Constant Phantoms)
# - 1420
# - 1465
# - 1480
# - 1510
# - 1540
# - 1555
# - 1570
# (Heterogeneous Phantoms)
# - inclusion
# - inclusion_layer
# - four_layer
# - two_layer
# - checker2
# - checker8

SAMPLE = "two_layer"

CTRUE = {
    "1420": 1420,
    "1465": 1465,
    "1480": 1480,
    "1510": 1510,
    "1540": 1540,
    "1555": 1555,
    "1570": 1570,
    "inclusion": 0,
    "inclusion_layer": 0,
    "four_layer": 0,
    "two_layer": 0,
    "checker2": 0,
    "checker8": 0
}


# Refocused plane wave datasets from base dataset directory
DATA_DIR = Path("./data")


def imagesc(xc, y, img, dr, **kwargs):
    """MATLAB style imagesc"""
    dx = xc[1] - xc[0]
    dy = y[1] - y[0]
    ext = [xc[0] - dx / 2, xc[-1] + dx / 2, y[-1] + dy / 2, y[0] - dy / 2]
    im = plt.imshow(img, vmin=dr[0], vmax=dr[1], extent=ext, **kwargs)
    plt.colorbar()
    return im

def load_dataset(sample):
    mdict = loadmat(f"{DATA_DIR}/{sample}.mat")
    iqdata = mdict["iqdata"]
    fs = mdict["fs"][0, 0]  # Sampling frequency
    fd = mdict["fd"][0, 0]  # Demodulation frequency
    dsf = mdict["dsf"][0, 0]  # Downsampling factor
    t = mdict["t"]  # time vector
    t0 = mdict["t0"]  # time zero of transmit
    elpos = mdict["elpos"]  # element position
    return iqdata, t0, fs, fd, elpos, dsf, t

def create_patch_image(xp, zp, brightness, resolution=500):
    """
    Create an image from scattered patches on a black background.
    """
    # Remove the first dimension
    xp_2d = np.array(xp[0])  # Shape: (289, 25)
    zp_2d = np.array(zp[0])  # Shape: (289, 25)
    
    # Determine image bounds
    x_min, x_max = xp_2d.min(), xp_2d.max()
    z_min, z_max = zp_2d.min(), zp_2d.max()
    
    # Add small padding
    pad = 0.5
    x_min, x_max = x_min - pad, x_max + pad
    z_min, z_max = z_min - pad, z_max + pad
    
    # Create image grid
    x_img = np.linspace(x_min, x_max, resolution)
    z_img = np.linspace(z_min, z_max, resolution)
    
    # Initialize black image
    img = np.zeros((resolution, resolution))
    
    # Pixel size
    dx = x_img[1] - x_img[0]
    dz = z_img[1] - z_img[0]
    
    # Place brightness values at corresponding pixel locations
    for patch_idx in range(xp_2d.shape[0]):
        for pixel_idx in range(xp_2d.shape[1]):
            x_val = xp_2d[patch_idx, pixel_idx]
            z_val = zp_2d[patch_idx, pixel_idx]
            b_val = brightness[patch_idx, pixel_idx]
            
            # Find nearest pixel
            ix = int((x_val - x_min) / dx)
            iz = int((z_val - z_min) / dz)
            
            # Bounds check
            if 0 <= ix < resolution and 0 <= iz < resolution:
                img[iz, ix] = b_val
    
    return x_img, z_img, img

def compute_patch_gradients(brightness, xk, zk, NXK, NZK):
    """
    Compute gradients within each patch.
    Returns gradient arrays of shape (289, 25) for both x and z directions.
    """
    n_patches = brightness.shape[0]
    
    # Reshape brightness to (n_patches, NXK, NZK) for gradient computation
    brightness_patches = brightness.reshape(n_patches, NXK, NZK)
    
    # Get pixel spacing from kernel coordinates
    dx = (xk[1, 0] - xk[0, 0]) if NXK > 1 else 1.0
    dz = (zk[0, 1] - zk[0, 0]) if NZK > 1 else 1.0
    
    # Compute gradients for each patch
    grad_x = np.zeros_like(brightness_patches)
    grad_z = np.zeros_like(brightness_patches)
    
    for i in range(n_patches):
        # np.gradient returns [grad_along_axis0, grad_along_axis1]
        gy, gx = np.gradient(brightness_patches[i], dz, dx)
        grad_x[i] = gx
        grad_z[i] = gy
    
    # Reshape back to (289, 25)
    grad_x_flat = grad_x.reshape(n_patches, -1)
    grad_z_flat = grad_z.reshape(n_patches, -1)
    
    return grad_x_flat, grad_z_flat


def main(sample, loss_name):

    assert (
        sample in CTRUE
    ), f'The data sample string was "{sample}".\
                            \nOptions are {", ".join(CTRUE.keys()).lstrip(" ,")}.'

    # Get IQ data, time zeros, sampling and demodulation frequency, and element positions
    iqdata, t0, fs, fd, elpos, _, _ = load_dataset(sample)
    xe, _, ze = jnp.array(elpos)
    print(fd)
    wl0 = ASSUMED_C / fd  # wavelength (λ)

    # B-mode image dimensions
    xi = jnp.arange(BMODE_X_MIN, BMODE_X_MAX, wl0 / 3)
    zi = jnp.arange(BMODE_Z_MIN, BMODE_Z_MAX, wl0 / 3)
    nxi, nzi = xi.size, zi.size
    xi, zi = np.meshgrid(xi, zi, indexing="ij")

    # Sound speed grid dimensions
    xc = jnp.linspace(SOUND_SPEED_X_MIN, SOUND_SPEED_X_MAX, SOUND_SPEED_NXC)
    zc = jnp.linspace(SOUND_SPEED_Z_MIN, SOUND_SPEED_Z_MAX, SOUND_SPEED_NZC)
    dxc, dzc = xc[1] - xc[0], zc[1] - zc[0]

    # Kernels to use for loss calculations (2λ x 2λ patches)
    xk, zk = np.meshgrid((jnp.arange(NXK) - (NXK - 1) / 2) * wl0 / 2,
                         (jnp.arange(NZK) - (NZK - 1) / 2) * wl0 / 2,
                         indexing="ij")

    # Kernel patch centers, distributed throughout the field of view
    xpc, zpc = np.meshgrid(
        np.linspace(PHASE_ERROR_X_MIN, PHASE_ERROR_X_MAX, NXP),
        np.linspace(PHASE_ERROR_Z_MIN, PHASE_ERROR_Z_MAX, NZP),
        indexing="ij")

    # Explicit broadcasting. Dimensions will be [elements, pixels, patches]
    xe = jnp.reshape(xe, (-1, 1, 1))
    ze = jnp.reshape(ze, (-1, 1, 1))
    xp = jnp.reshape(xpc, (1, -1, 1)) + jnp.reshape(xk, (1, 1, -1))
    zp = jnp.reshape(zpc, (1, -1, 1)) + jnp.reshape(zk, (1, 1, -1))
    xp = xp + 0 * zp  # Manual broadcasting
    zp = zp + 0 * xp  # Manual broadcasting
    print('xp shape:', xp.shape)
    print('zp shape:', zp.shape)
    print('xi shape:', xi.shape)
    print('zi shape:', zi.shape)

    # Compute time-of-flight for each {image, patch} pixel to each element
    def tof_image(c): return time_of_flight(
        xe, ze, xi, zi, xc, zc, c, fnum=0.5, npts=64)

    def tof_patch(c): return time_of_flight(
        xe, ze, xp, zp, xc, zc, c, fnum=0.5, npts=64)

    def makeImage(c):
        t = tof_image(c)
        env = jnp.abs(das(iqdata, t - t0, t, fs, fd))
        slsc = slsc_m(iqdata, t - t0, t, fs, fd, M=MAX_LAG)
        return env, slsc

    def makeImagePatch(c):
        t = tof_patch(c)
        env = jnp.abs(das(iqdata, t - t0, t, fs, fd))
        slsc = slsc_m(iqdata, t - t0, t, fs, fd, M=MAX_LAG)
        return env, slsc


    # Initial survey of losses vs. global sound speed
    c = ASSUMED_C * jnp.ones((SOUND_SPEED_NXC, SOUND_SPEED_NZC))

    # Create the figure writer
    fig, _ = plt.subplots(1, 2, figsize=[12, 4])

    # Create the image axes for plotting
    ximm = xi[:, 0] * 1e3
    zimm = zi[0, :] * 1e3
    xcmm = xc * 1e3
    zcmm = zc * 1e3
    bdr = [-45, +5]
    cdr = np.array([-50, +50]) + \
        CTRUE[sample] if CTRUE[sample] > 0 else [1400, 1600]
    cmap = "turbo"

    # Create a nice figure on first call, update on subsequent calls
    def makeFigure(cimg, i, handles=None):
        nximg,nzimg = nxi, nzi
        b,slscimg = makeImage(cimg)

        if handles is None:
            bmax = np.max(b)
        else:
            hbi, hci, hbt, hct, bmax = handles
        bimg = b / bmax
        bimg = bimg + 1e-10 * (bimg == 0)  # Avoid nans
        bimg = 20 * np.log10(bimg)
        bimg = np.reshape(bimg, (nximg,nzimg)).T

        slscimg = slscimg / np.max(slscimg)
        slscimg = np.reshape(slscimg, (nximg,nzimg)).T

        cimg = np.reshape(cimg, (SOUND_SPEED_NXC, SOUND_SPEED_NZC)).T

        # On the first time, create the figure
        fig.clf()
        plt.subplot(131)
        hbi = imagesc(ximm, zimm, bimg, bdr, cmap="bone",
                        interpolation="bicubic")
        hbt = plt.title("B-mode")
        plt.xlim(ximm[0], ximm[-1])
        plt.ylim(zimm[-1], zimm[0])

        plt.subplot(132)
        hbi = imagesc(ximm, zimm, slscimg, [0,1], cmap="bone",
                        interpolation="bicubic")
        hbt = plt.title("SLSC")
        plt.xlim(ximm[0], ximm[-1])
        plt.ylim(zimm[-1], zimm[0])

        plt.subplot(133)
        hci = imagesc(xcmm, zcmm, cimg, cdr, cmap=cmap,
                        interpolation="bicubic")
        if CTRUE[sample] > 0:  # When ground truth is provided, show the error
            hct = plt.title(
                "Iteration %d: MAE %.2f"
                % (i, np.mean(np.abs(cimg - CTRUE[sample])))
            )
        else:
            hct = plt.title("Iteration %d: Mean value %.2f" %
                            (i, np.mean(cimg)))

        plt.xlim(ximm[0], ximm[-1])
        plt.ylim(zimm[-1], zimm[0])


        fig.tight_layout()
        savemat(f"scratch/slsc_{sample}_m{MAX_LAG}_full.mat", {
            'ximm': ximm,
            'zimm': zimm,
            'xcmm': xcmm,
            'zcmm': zcmm,
            'c': c,
            'bimg': bimg,
            'slsc': slscimg})
        plt.savefig(f"scratch/slsc_{sample}_m{MAX_LAG}_full.png")
        return hbi, hci, hbt, hct, bmax

    # Create a nice figure on first call, update on subsequent calls
    def makeFigurePatch(cimg, i, handles=None):
        b,slscimg = makeImagePatch(cimg)
        print("Image patch shape: ", b.shape)
        if handles is None:
            bmax = np.max(b)
        else:
            hbi, hci, hbt, hct, bmax = handles
        bimg = b / bmax

        ximgpatch, zimgpatch, bimgpatch = create_patch_image(xp*1e3, zp*1e3, bimg, resolution=250)
        bimgpatch = bimgpatch + 1e-10 * (bimgpatch == 0)  # Avoid nans
        bimgpatch = 20 * np.log10(bimgpatch)

        slscimg = slscimg / np.max(slscimg)

        ximgpatch, zimgpatch, slscimgpatch = create_patch_image(xp*1e3, zp*1e3, slscimg, resolution=250)
        cimg = np.reshape(cimg, (SOUND_SPEED_NXC, SOUND_SPEED_NZC)).T

        # On the first time, create the figure
        fig.clf()
        plt.subplot(131)
        hbi = imagesc(ximgpatch, zimgpatch, bimgpatch, bdr, cmap="bone",
                        interpolation="bicubic")
        hbt = plt.title("B-mode")

        plt.subplot(132)
        hbi = imagesc(ximgpatch, zimgpatch, slscimgpatch, [0,1], cmap="bone",
                        interpolation="bicubic")
        hbt = plt.title("SLSC")

        plt.subplot(133)
        hci = imagesc(xcmm, zcmm, cimg, cdr, cmap=cmap,
                        interpolation="bicubic")
        if CTRUE[sample] > 0:  # When ground truth is provided, show the error
            hct = plt.title(
                "Iteration %d: MAE %.2f"
                % (i, np.mean(np.abs(cimg - CTRUE[sample])))
            )
        else:
            hct = plt.title("Iteration %d: Mean value %.2f" %
                            (i, np.mean(cimg)))

        fig.tight_layout()
        savemat(f"scratch/slsc_{sample}_m{MAX_LAG}_patch.mat", {
            'xp': xp,
            'zp': zp,
            'xcmm': xcmm,
            'zcmm': zcmm,
            'c': c,
            'bimg': bimg,
            'slsc': slscimg,
            'img_patches': slscimgpatch})
        plt.savefig(f"scratch/slsc_{sample}_m{MAX_LAG}_patch.png")
        return hbi, hci, hbt, hct, bmax

   # Create a nice figure on first call, update on subsequent calls
    def makeFigureGradientPatch(cimg, i, handles=None):
        bimg, slscimg = makeImagePatch(cimg)
        slscimg = slscimg / np.max(slscimg)
        ximgpatch, zimgpatch, slscimgpatch = create_patch_image(xp*1e3, zp*1e3, slscimg, resolution=250)

        grad_x, grad_z = compute_patch_gradients(slscimg, xk, zk, NXK, NZK)
        _, _, slscxpatch = create_patch_image(xp*1e3, zp*1e3, grad_x, resolution=250)
        _, _, slsczpatch = create_patch_image(xp*1e3, zp*1e3, grad_z, resolution=250)
        gradRange = [np.min((np.min(slscxpatch),np.min(slsczpatch))),\
                     np.max((np.max(slscxpatch),np.max(slsczpatch)))]

        cimg = np.reshape(cimg, (SOUND_SPEED_NXC, SOUND_SPEED_NZC)).T

        # On the first time, create the figure
        fig.clf()
        plt.subplot(131)
        imagesc(ximgpatch, zimgpatch, slscimgpatch, [0,1], cmap="bone",
                        interpolation="bicubic")
        plt.title("SLSC")

        plt.subplot(132)
        imagesc(ximgpatch, zimgpatch, slscxpatch, gradRange, cmap="bone",
                        interpolation="bicubic")
        plt.title("SLSC grad x")

        plt.subplot(133)
        imagesc(ximgpatch, zimgpatch, slsczpatch, gradRange, cmap="bone",
                        interpolation="bicubic")
        plt.title("SLSC grad z")

        fig.tight_layout()
        savemat(f"scratch/slsc_{sample}_m{MAX_LAG}_patch_grad.mat", {
            'xp': xp,
            'zp': zp,
            'xcmm': xcmm,
            'zcmm': zcmm,
            'c': c,
            'bimg': bimg,
            'slsc': slscimg,
            'grad_x': grad_x,
            'grad_z': grad_z})
        plt.savefig(f"scratch/slsc_{sample}_m{MAX_LAG}_patch_grad.png")
        return None
    # Initialize figure
    # makeFigure(c, 0)
    makeFigurePatch(c, 0)
    makeFigureGradientPatch(c, 0)

    return c


if __name__ == "__main__":
    main(SAMPLE, LOSS)

    # # Run all examples
    # for sample in CTRUE.keys():
    #     print(sample)
    #     main(sample, LOSS)

