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
ASSUMED_C = 1540  # [m/s]

# B-mode limits in m
BMODE_X_MIN = -6e-3
BMODE_X_MAX = 6e-3
BMODE_Z_MIN = 5e-3
BMODE_Z_MAX = 30e-3

# Sound speed grid in m
SOUND_SPEED_X_MIN = -6e-3
SOUND_SPEED_X_MAX = 6e-3
SOUND_SPEED_Z_MIN = 5e-3
SOUND_SPEED_Z_MAX = 30e-3
SOUND_SPEED_NXC = 13
SOUND_SPEED_NZC = 21

# Phase estimate kernel size in samples
NXK, NZK = 5, 5

# Phase estimate patch grid size in samples
NXP, NZP = 17, 17
PHASE_ERROR_X_MIN = -15e-3
PHASE_ERROR_X_MAX = 15e-3
PHASE_ERROR_Z_MIN = 5e-3
PHASE_ERROR_Z_MAX = 35e-3

# Loss options
# -"pe" for phase error3
# -"sb" for speckle brightness
# -"cf" for coherence factor
# -"lc" for lag one coherence
# -"lmc" for lag m coherence
# -"slsc" for slsc coherence

LOSS = "slsc"
MAX_LAG = 25
REG_PARAM = 0.1
FILTER = True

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

SAMPLE = "Ref_A_plane_1_L115"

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
    "checker8": 0,
    "Ref_A_plane_1_L115": 1528.7,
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

def filter_iq_data(iqdata):
    """
    Apply Hilbert-based negative frequency suppression along the 3rd dimension.
    
    Parameters:
    -----------
    iqdata : numpy.ndarray
        3D array of IQ data with shape (dim1, dim2, dim3)
    
    Returns:
    --------
    iqdata_filtered : numpy.ndarray
        Filtered IQ data with same shape as input
    """
    # Get data dimensions
    dim1, dim2, dim3 = iqdata.shape
    
    # Preallocate filtered data
    iqdata_filtered = np.zeros_like(iqdata)
    
    # Apply Hilbert-based negative frequency suppression along 3rd dimension
    for i in range(dim1):
        for j in range(dim2):
            signal = iqdata[i, j, :]
            
            # FFT
            N = len(signal)
            S = np.fft.fft(signal)
            
            # Zero out negative frequencies
            # FFT structure: [DC, pos freq, Nyquist (if even), neg freq]
            # Keep DC and positive frequencies, zero negative frequencies
            H = np.zeros(N)
            H[0] = 1  # DC
            H[1:N//2] = 2  # Positive frequencies (doubled to preserve energy)
            if N % 2 == 0:
                H[N//2] = 1  # Nyquist (if N is even)
            # Negative frequencies remain 0
            
            # Apply filter
            S_filtered = S * H
            
            # Back to time domain
            iqdata_filtered[i, j, :] = np.fft.ifft(S_filtered)
    
    print(f'Single-Sideband Filter applied to data of size: {dim1} x {dim2} x {dim3}')
    
    return iqdata_filtered

def plot_iq_spectra(iqdata, iqdata_filtered, fs, fd, output_filename='iq_spectrum_comparison.png'):
    """
    Plot IQ spectra before and after filtering.
    
    Parameters:
    -----------
    iqdata : numpy.ndarray
        Original 3D IQ data with shape (dim1, dim2, dim3)
    iqdata_filtered : numpy.ndarray
        Filtered 3D IQ data with shape (dim1, dim2, dim3)
    fs : float
        Sampling frequency in Hz
    fd : float
        Doppler/baseband frequency in Hz
    output_filename : str, optional
        Name of the output file (default: 'iq_spectrum_comparison.png')
    """
    # Create scratch directory if it doesn't exist
    scratch_dir = Path('scratch')
    scratch_dir.mkdir(exist_ok=True)
    
    # Get data dimensions
    dim1, dim2, dim3 = iqdata.shape
    
    # Select a sample pixel to display (center pixel)
    px_i = dim1 // 2
    px_j = dim2 // 2
    
    # Extract time series for this pixel
    signal_original = iqdata[px_i, px_j, :]
    signal_filtered = iqdata_filtered[px_i, px_j, :]
    
    # Calculate FFTs for plotting
    N = dim3
    freq = np.arange(-N//2, N//2) * (fs / N)
    
    # Original spectrum
    fft_original = np.fft.fftshift(np.fft.fft(signal_original))
    power_original = 20 * np.log10(np.abs(fft_original) + np.finfo(float).eps)
    
    # Filtered spectrum
    fft_filtered = np.fft.fftshift(np.fft.fft(signal_filtered))
    power_filtered = 20 * np.log10(np.abs(fft_filtered) + np.finfo(float).eps)
    
    # Create figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Plot original spectrum
    ax1.plot(freq / 1e6, power_original, 'b-', label='Original')
    ax1.axvline(0, color='g', linestyle='--', linewidth=1.5, label='Baseband (fd)')
    ax1.grid(True)
    ax1.set_xlabel('Frequency (MHz)')
    ax1.set_ylabel('Power (dB)')
    ax1.set_title(f'Original IQ Spectrum (pixel [{px_i},{px_j}])')
    
    # Shade negative frequencies
    ylims = ax1.get_ylim()
    ax1.axvspan(freq[0] / 1e6, 0, alpha=0.15, color='r', label='f < fd (to remove)')
    ax1.legend()
    
    # Plot filtered spectrum
    ax2.plot(freq / 1e6, power_filtered, 'b-', label='Filtered')
    ax2.axvline(0, color='g', linestyle='--', linewidth=1.5, label='Baseband (fd)')
    ax2.grid(True)
    ax2.set_xlabel('Frequency (MHz)')
    ax2.set_ylabel('Power (dB)')
    ax2.set_title(f'Filtered IQ Spectrum - Negative Freq Removed (pixel [{px_i},{px_j}])')
    ax2.legend()
    
    plt.tight_layout()
    
    # Save figure
    output_path = scratch_dir / output_filename
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f'Figure saved to: {output_path}')
    
    # Display info
    print('\nSingle-Sideband Filter:')
    print(f'Baseband = fd = {fd/1e6:.2f} MHz')
    print(f'Removed: all negative frequencies (f < fd in original signal)')
    print(f'Kept: all positive frequencies (f > fd in original signal)')
    print(f'Data size: {dim1} x {dim2} x {dim3}')
    
    plt.close()


def main(sample, loss_name):

    assert (
        sample in CTRUE
    ), f'The data sample string was "{sample}".\
                            \nOptions are {", ".join(CTRUE.keys()).lstrip(" ,")}.'

    # Get IQ data, time zeros, sampling and demodulation frequency, and element positions
    iqdata, t0, fs, fd, elpos, _, _ = load_dataset(sample)
    if FILTER:
        iqdata_filtered = filter_iq_data(iqdata)
        plot_iq_spectra(iqdata, iqdata_filtered, fs, fd)
        iqdata = iqdata_filtered
        new_sample = sample + "_filtered"   
        CTRUE[new_sample] = CTRUE[sample]
        sample = new_sample

    xe, _, ze = jnp.array(elpos)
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

    # Compute time-of-flight for each {image, patch} pixel to each element
    def tof_image(c): return time_of_flight(
        xe, ze, xi, zi, xc, zc, c, fnum=0.5, npts=64)

    def tof_patch(c): return time_of_flight(
        xe, ze, xp, zp, xc, zc, c, fnum=0.5, npts=64)

    def makeImage(c):
        t = tof_image(c)
        return jnp.abs(das(iqdata, t - t0, t, fs, fd))

    def loss_wrapper(func, c):
        t = tof_patch(c)
        return (func)(iqdata, t - t0, t, fs, fd)

    def loss_wrapper_new(func, c, m=1):
        t = tof_patch(c)
        return (func)(iqdata, t - t0, t, fs, fd, m)

    # Define loss functions
    lc_loss = jit(lambda c: 1 - jnp.mean(loss_wrapper(lag_one_coherence, c)))
    lmc_loss = jit(lambda c: 1 - jnp.mean(loss_wrapper_new(lag_m_coherence, c, m=MAX_LAG)))
    slscm_loss = jit(lambda c: 1 - jnp.mean(loss_wrapper_new(slsc_m, c, m=MAX_LAG)))
    cf_loss = jit(lambda c: 1 - jnp.mean(loss_wrapper(coherence_factor, c)))
    sb_loss = jit(lambda c: 1 - loss_wrapper(speckle_brightness, c))

    @jit
    def pe_loss(c):
        t = tof_patch(c)
        dphi = phase_error(iqdata, t - t0, t, fs, fd)
        valid = dphi != 0
        dphi = jnp.where(valid, jnp.where(valid, dphi, jnp.nan), jnp.nan)
        return jnp.nanmean(jnp.log1p(jnp.square(100 * dphi)))

    tv = jit(lambda c: REG_PARAM * total_variation(c) * dxc * dzc)

    def loss(c):
        if loss_name == "sb":  # Speckle brightness
            return sb_loss(c) + tv(c) * 1e2
        elif loss_name == "lc":  # Lag one coherence
            return lc_loss(c) + tv(c) * 1e2
        elif loss_name == "cf":  # Coherence factor
            return cf_loss(c) + tv(c) * 1e2
        elif loss_name == "pe":  # Phase error
            return pe_loss(c) + tv(c) * 1e2
        elif loss_name == "lmc":  # Lag 7 coherence
            return lmc_loss(c) + tv(c) * 1e2
        elif loss_name == "slsc":  # slsc Lag 7
            return slscm_loss(c) + tv(c) * 1e2

        else:
            NotImplementedError

    # Initial survey of losses vs. global sound speed
    c = ASSUMED_C * jnp.ones((SOUND_SPEED_NXC, SOUND_SPEED_NZC))

    # find optimal global sound speed for initalization
    c0 = np.linspace(1340, 1740, 201)
    dlmc = np.array(
        [lmc_loss(cc * jnp.ones((SOUND_SPEED_NXC, SOUND_SPEED_NZC))) for cc in c0])
    # Use the sound speed with the optimal phase error to initialize sound speed map
    c = c0[np.argmin(dlmc)] * jnp.ones((SOUND_SPEED_NXC, SOUND_SPEED_NZC))

    # Create the optimizer
    opt = OptaxSolver(opt=optax.amsgrad(LEARNING_RATE),
                      fun=loss)  # Stochastic optimizer
    state = opt.init_state(c)

    # Create the figure writer
    fig, _ = plt.subplots(1, 2, figsize=[9, 4])
    vobj = FFMpegWriter(fps=30)
    vobj.setup(fig, f"videos/{sample}_opt_{loss_name}_m{MAX_LAG}.mp4", dpi=144)

    # Create the image axes for plotting
    ximm = xi[:, 0] * 1e3
    zimm = zi[0, :] * 1e3
    xcmm = xc * 1e3
    zcmm = zc * 1e3
    bdr = [-45, +5]
    cdr = np.array([-50, +50]) + \
        CTRUE[sample] if CTRUE[sample] > 0 else [1400, 1600]
    cmap = "seismic" if CTRUE[sample] > 0 else "jet"

    # Create a nice figure on first call, update on subsequent calls
    def makeFigure(cimg, i, handles=None):
        b = makeImage(cimg)
        if handles is None:
            bmax = np.max(b)
        else:
            hbi, hci, hbt, hct, bmax = handles
        bimg = b / bmax
        bimg = bimg + 1e-10 * (bimg == 0)  # Avoid nans
        bimg = 20 * np.log10(bimg)
        bimg = np.reshape(bimg, (nxi, nzi)).T
        cimg = np.reshape(cimg, (SOUND_SPEED_NXC, SOUND_SPEED_NZC)).T

        if handles is None:
            # On the first call, report the fps of jax
            tic = time.perf_counter_ns()
            for _ in range(30):
                b = makeImage(cimg)
            b.block_until_ready()
            toc = time.perf_counter_ns()
            print("jaxbf runs at %.1f fps." % (100.0 / ((toc - tic) * 1e-9)))

            # On the first time, create the figure
            fig.clf()
            plt.subplot(121)
            hbi = imagesc(ximm, zimm, bimg, bdr, cmap="bone",
                          interpolation="bicubic")
            hbt = plt.title(
                "LMC: %.2f, SLSC: %.3f, PE: %.3f" % (
                    lmc_loss(c), slscm_loss(c), pe_loss(c))
            )
            plt.xlim(ximm[0], ximm[-1])
            plt.ylim(zimm[-1], zimm[0])
            plt.subplot(122)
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
            return hbi, hci, hbt, hct, bmax
        else:
            hbi.set_data(bimg)
            hci.set_data(cimg)
            hbt.set_text(
                "LMC: %.2f, SLSC: %.3f, PE: %.3f" % (
                    lmc_loss(c), slscm_loss(c), pe_loss(c))
            )
            if CTRUE[sample] > 0:
                hct.set_text(
                    "Iteration %d: MAE %.2f"
                    % (i, np.mean(np.abs(cimg - CTRUE[sample])))
                )
            else:
                hct.set_text("Iteration %d: Mean value %.2f" %
                             (i, np.mean(cimg)))

        plt.savefig(f"scratch/{sample}.png")

    # Initialize figure
    handles = makeFigure(c, 0)

    # Optimization loop
    for i in tqdm(range(N_ITERS)):
        c_old = c.copy()
        c, state = opt.update(c, state)

        # Debug: Check for NaNs
        if jnp.any(jnp.isnan(c)):
            print(f"NaN detected in c at iteration {i}")
            print(f"Number of NaNs: {jnp.sum(jnp.isnan(c))}")
            print(f"NaN locations (first few): {jnp.argwhere(jnp.isnan(c))[:10]}")
            
            # Check gradient
            grad_fn = jax.grad(loss)
            grad = grad_fn(c_old)
            print(f"NaNs in gradient: {jnp.sum(jnp.isnan(grad))}")
            print(f"Gradient range: [{jnp.nanmin(grad)}, {jnp.nanmax(grad)}]")
            break

        makeFigure(c, i + 1, handles)  # Update figure
        vobj.grab_frame()  # Add to video writer
    vobj.finish()  # Close video writer

    # Saving to matfile
    savemat(f"results/{sample}_{loss_name}_m{MAX_LAG}.mat", {
        'ximm': ximm,
        'zimm': zimm,
        'xcmm': xcmm,
        'zcmm': zcmm,
        'c': c,
        'bimg': makeImage(c)})

    return c


if __name__ == "__main__":
    main(SAMPLE, LOSS)

    # # Run all examples
    # for sample in CTRUE.keys():
    #     print(sample)
    #     main(sample, LOSS)

