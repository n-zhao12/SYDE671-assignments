"""Part A: single-scale Lucas–Kanade optical flow."""

import numpy as np
from scipy.ndimage import uniform_filter

if __package__:
    from .flow_utils import OUTPUT_DIR, image_derivatives, image_pairs, save_quiver
else:
    from flow_utils import OUTPUT_DIR, image_derivatives, image_pairs, save_quiver


WINDOWS = {
    "synth": (9, 15),
    "sphere": (15, 21),
    "corridor": (15, 21),
}


def optical_flow(I1, I2, windowSize, threshold=0.01):
    """Return Lucas–Kanade flow (u, v) from I1 to I2 in pixels per frame.

    The inputs are same-shaped grayscale images in [0, 1]. Window dimensions
    are given as (width, height). Pixels with insufficient gradient evidence
    have both components set to zero.
    """
    width, height = windowSize
    if any(not isinstance(size, (int, np.integer)) or size < 1 for size in (width, height)):
        raise ValueError("Window width and height must be positive integers.")
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("The eigenvalue threshold must be finite and nonnegative.")

    ix, iy, it = image_derivatives(I1, I2)

    def window_sum(values):
        # Zero padding omits terms outside the image. For an even window,
        # the current pixel is at the right/bottom of the two center positions.
        return width * height * uniform_filter(values, (height, width), mode="constant")

    xx = window_sum(ix * ix)
    xy = window_sum(ix * iy)
    yy = window_sum(iy * iy)
    xt = -window_sum(ix * it)
    yt = -window_sum(iy * it)

    trace = xx + yy
    gap = np.hypot(xx - yy, 2 * xy)
    min_eigenvalue = (trace - gap) / 2
    max_eigenvalue = (trace + gap) / 2
    valid = (min_eigenvalue >= threshold) & (
        min_eigenvalue > np.finfo(float).eps * max_eigenvalue
    )

    determinant = xx[valid] * yy[valid] - xy[valid] ** 2
    u = np.zeros_like(ix)
    v = np.zeros_like(iy)
    u[valid] = (yy[valid] * xt[valid] - xy[valid] * yt[valid]) / determinant
    v[valid] = (xx[valid] * yt[valid] - xy[valid] * xt[valid]) / determinant
    return u, v


def main():
    for dataset, first, second in image_pairs():
        for size in WINDOWS[dataset]:
            u, v = optical_flow(first, second, (size, size))
            save_quiver(
                first, u, v, f"Lucas–Kanade · {dataset.capitalize()} · {size} × {size}",
                OUTPUT_DIR / f"lk_{dataset}_{size}x{size}.png",
            )


if __name__ == "__main__":
    main()
