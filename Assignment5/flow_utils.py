"""Image preparation and quiver plotting for the optical flow experiments."""

from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import correlate1d


DATA_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = DATA_DIR / "output"
IMAGE_PAIRS = (
    ("synth", "synth_000.pgm", "synth_001.pgm"),
    ("sphere", "sphere.0.ppm", "sphere.1.ppm"),
    ("corridor", "bt.000.pgm", "bt.001.pgm"),
)


def read_grayscale(path):
    """Read the course's 8-bit and 16-bit PGM and RGB PPM files as floats."""
    with Image.open(path) as image:
        if image.mode == "I" or image.mode.startswith("I;16"):
            return np.asarray(image, dtype=np.float64) / 65535
        return np.asarray(image.convert("L"), dtype=np.float64) / 255


def image_pairs():
    for dataset, first, second in IMAGE_PAIRS:
        yield (
            dataset,
            read_grayscale(DATA_DIR / dataset / first),
            read_grayscale(DATA_DIR / dataset / second),
        )


def image_derivatives(first, second):
    """Compute spatial derivatives at the midpoint between the frames."""
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    if first.ndim != 2 or first.shape != second.shape or first.size == 0:
        raise ValueError("Input frames must be nonempty grayscale images of the same shape.")
    if not all(np.all((0 <= image) & (image <= 1)) for image in (first, second)):
        raise ValueError("Input intensities must be finite and in [0, 1].")

    midpoint = (first + second) / 2
    central_difference = (-0.5, 0.0, 0.5)
    ix = correlate1d(midpoint, central_difference, axis=1, mode="nearest")
    iy = correlate1d(midpoint, central_difference, axis=0, mode="nearest")
    return ix, iy, second - first


def save_quiver(image, u, v, title, path, arrow_gain=4):
    """Save a sampled flow overlay in image coordinates."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    stride = max(1, round(min(image.shape) / 24))
    rows, cols = np.mgrid[stride // 2 : image.shape[0] : stride,
                          stride // 2 : image.shape[1] : stride]
    u_sampled = u[rows, cols]
    v_sampled = v[rows, cols]
    moving = (u_sampled != 0) | (v_sampled != 0)

    figure = Figure(figsize=(6, 6), layout="constrained")
    FigureCanvasAgg(figure)
    ax = figure.subplots()
    ax.imshow(image, cmap="gray", vmin=0, vmax=1)
    ax.quiver(
        cols[moving], rows[moving], u_sampled[moving], v_sampled[moving],
        angles="xy", scale_units="xy", scale=1 / arrow_gain,
        color="#55e8ff", edgecolor="#09344b", linewidth=0.25, width=0.003,
    )
    ax.set_xlim(-0.5, image.shape[1] - 0.5)
    ax.set_ylim(image.shape[0] - 0.5, -0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title)
    ax.set_xlabel(f"Arrow lengths shown at {arrow_gain:g}× the estimated displacement")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=160)
