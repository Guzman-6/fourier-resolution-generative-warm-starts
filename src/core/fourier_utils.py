import numpy as np


def low_pass_reconstruct_n(design, target_coefficients):
    """Reconstruct a design keeping approximately N lowest-frequency coefficients."""

    # Fourier transform
    fourier = np.fft.fftshift(np.fft.fft2(design))

    # Frequency coordinates
    fy = np.fft.fftshift(np.fft.fftfreq(design.shape[0]))
    fx = np.fft.fftshift(np.fft.fftfreq(design.shape[1]))
    FX, FY = np.meshgrid(fx, fy)

    # Distance from zero frequency
    frequency_radius = np.sqrt(FX**2 + FY**2)

    # Find the radius of the target-th lowest-frequency coefficient
    sorted_radii = np.sort(frequency_radius.ravel())
    cutoff_radius = sorted_radii[target_coefficients - 1]

    # Keep all coefficients at or below that frequency
    mask = frequency_radius <= cutoff_radius

    # Remove high frequencies
    filtered_fourier = fourier * mask

    # Inverse Fourier transform
    reconstructed = np.fft.ifft2(
        np.fft.ifftshift(filtered_fourier)
    ).real

    return reconstructed, mask, cutoff_radius