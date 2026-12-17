import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patheffects import withStroke
from ferreus_rbf import RBFInterpolator
from ferreus_rbf.interpolant_config import (
    RBFKernelType,
    InterpolantSettings,
)

np.random.seed(102)

# Define some random values at random points in [0, 1]^2
points = np.random.random((10, 2))
point_values = np.random.random(10)

# Define some random gradients at separate random points
gradient_points = np.random.random((8, 2))
angles = 2.0 * np.pi * np.random.random(8)
gradients = 5.0 * np.column_stack((np.cos(angles), np.sin(angles)))

# Select the cubic RBF kernel, the only one that supports gradient points
interpolant_settings = InterpolantSettings(RBFKernelType.Cubic)

# Setup and solve the RBF without the gradient points
without_gradients = RBFInterpolator(
    points,
    point_values,
    interpolant_settings,
)

# Setup and solve the RBF with the gradient points
with_gradients = RBFInterpolator(
    points,
    point_values,
    interpolant_settings,
    gradient_points=gradient_points,
    gradients=gradients,
)

# Build a 2D grid of target points in [0, 1]^2 to evaluate the RBFs at
n = 100
x_coords = np.linspace(0.0, 1.0, n)
y_coords = np.linspace(0.0, 1.0, n)
X, Y = np.meshgrid(x_coords, y_coords)
target_points = np.column_stack((X.ravel(), Y.ravel()))

# Evaluate both RBFs at the target points
Z_without = without_gradients.evaluate(target_points).reshape(n, n)
Z_with = with_gradients.evaluate(target_points).reshape(n, n)

# Plot contours of both with the same levels, and the value points in the colours of their
# values on the same scale
fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharex=True, sharey=True, layout="constrained")
levels = np.linspace(min(Z_without.min(), Z_with.min()), max(Z_without.max(), Z_with.max()), 25)
colors = plt.get_cmap("viridis")(plt.Normalize(levels[0], levels[-1])(point_values))
for ax, title, Z in (
    (axes[0], "Without gradient points", Z_without),
    (axes[1], "With gradient points", Z_with),
):
    contours = ax.contourf(X, Y, Z, levels=levels, cmap="viridis")
    ax.contour(X, Y, Z, levels=levels, colors="black", linewidths=0.4)
    ax.scatter(*points.T, s=60, color=colors, edgecolor="white", zorder=3, label="Value points")
    for point, value, color in zip(points, point_values, colors):
        ax.annotate(
            f"{value:.2f}",
            point,
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            color=color,
            fontsize=10,
            fontweight="bold",
            path_effects=[withStroke(linewidth=2, foreground="white")],
        )
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_aspect("equal")

# The gradients point uphill, at right angles to the contours
axes[1].quiver(*gradient_points.T, *gradients.T, color="white", zorder=3, label="Gradient points")
axes[0].set_ylabel("y")
fig.colorbar(contours, ax=axes, label="Value", ticks=np.arange(-5.0, 5.0, 0.5))
fig.legend(*axes[1].get_legend_handles_labels(), loc="outside lower center", ncols=2, facecolor="lightgrey")
plt.show()
