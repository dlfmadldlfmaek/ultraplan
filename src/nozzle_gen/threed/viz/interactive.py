"""Interactive 3D viewer using plotly (drag-to-rotate in Jupyter/Colab)."""
from __future__ import annotations

import numpy as np

from nozzle_gen.threed import (
    IDX_NOZZLE_LEN,
    NTHETA,
    NX,
)


def plotly_surface(contour: np.ndarray, params=None, title: str | None = None):
    """Return a plotly Figure with an interactive 3D surface of the nozzle.

    Usage in Colab:
        fig = plotly_surface(contour, params, title="sample 0")
        fig.show()

    plotly is preinstalled in Colab; importing it lazily here keeps the
    rest of the package free of plotly as a hard dependency.
    """
    import plotly.graph_objects as go  # local import

    if params is not None and params[IDX_NOZZLE_LEN] > 0:
        L = float(params[IDX_NOZZLE_LEN])
    else:
        L = 1.0
    x = np.linspace(0.0, L, NX)
    theta = np.linspace(0.0, 2.0 * np.pi, NTHETA + 1)
    closed = np.concatenate([contour, contour[:1, :]], axis=0)
    X = np.broadcast_to(x[None, :], closed.shape)
    Y = closed * np.cos(theta[:, None])
    Z = closed * np.sin(theta[:, None])

    fig = go.Figure(data=[go.Surface(
        x=X, y=Y, z=Z,
        colorscale="Viridis", showscale=False,
        opacity=0.95,
    )])
    fig.update_layout(
        title=title or "rocket nozzle",
        scene=dict(
            xaxis_title="x (m)",
            yaxis_title="y (m)",
            zaxis_title="z (m)",
            aspectmode="data",
        ),
        margin=dict(l=0, r=0, t=40, b=0),
    )
    return fig
