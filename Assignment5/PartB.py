"""Part B: Horn–Schunck optical flow."""

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

if __package__:
    from .flow_utils import OUTPUT_DIR, image_derivatives, image_pairs, save_quiver
else:
    from flow_utils import OUTPUT_DIR, image_derivatives, image_pairs, save_quiver


ARROW_GAIN = {"synth": 4, "sphere": 32, "corridor": 12}


def _path_laplacian(length):
    """Build the Laplacian for differences between neighboring pixels on a line."""
    degree = np.full(length, 2.0)
    degree[0] -= 1
    degree[-1] -= 1
    off_diagonal = -np.ones(length - 1)
    return sparse.diags((off_diagonal, degree, off_diagonal), (-1, 0, 1), format="csr")


def optical_flow(I1, I2, smoothness=150.0):
    """Return Horn–Schunck flow (u, v) from I1 to I2 in pixels per frame.

    The inputs are same-shaped grayscale images in [0, 1]. Smoothness is
    the lambda multiplying the squared neighbor differences in the energy.
    """
    if not np.isfinite(smoothness) or smoothness <= 0:
        raise ValueError("The smoothness weight must be finite and positive.")
    ix, iy, it = image_derivatives(I1, I2)
    height, width = ix.shape
    gradients = np.column_stack((ix.ravel(), iy.ravel()))
    eigenvalues, eigenvectors = np.linalg.eigh(gradients.T @ gradients)
    if eigenvalues[-1] == 0:
        return np.zeros_like(ix), np.zeros_like(iy)

    # Each horizontal or vertical neighbor pair contributes one term.
    laplacian = smoothness * sparse.kronsum(
        _path_laplacian(width), _path_laplacian(height), format="csr"
    )
    temporal = it.ravel()
    if eigenvalues[0] <= np.finfo(float).eps * eigenvalues[-1]:
        # A constant flow perpendicular to all gradients is unconstrained.
        # Choose zero for that component and solve along the observable direction.
        direction = eigenvectors[:, -1]
        projected = gradients @ direction
        system = laplacian + sparse.diags(projected ** 2)
        magnitude = spsolve(system, -projected * temporal).reshape(ix.shape)
        return magnitude * direction[0], magnitude * direction[1]

    gx, gy = gradients.T
    cross = sparse.diags(gx * gy)
    system = sparse.bmat(
        [[laplacian + sparse.diags(gx ** 2), cross],
         [cross, laplacian + sparse.diags(gy ** 2)]],
        format="csc",
    )
    rhs = np.concatenate((-gx * temporal, -gy * temporal))
    u, v = spsolve(system, rhs).reshape((2, height, width))
    return u, v


def main():
    for dataset, first, second in image_pairs():
        for smoothness in (150, 15):
            u, v = optical_flow(first, second, smoothness)
            save_quiver(
                first, u, v, f"Horn–Schunck · {dataset.capitalize()} · λ = {smoothness}",
                OUTPUT_DIR / f"hs_{dataset}_lambda{smoothness}.png",
                arrow_gain=ARROW_GAIN[dataset],
            )


if __name__ == "__main__":
    main()
