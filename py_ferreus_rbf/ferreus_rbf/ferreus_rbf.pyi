'''
/////////////////////////////////////////////////////////////////////////////////////////////
//
// Stubs file for Python bindings of the RBFInterpolator module that enables typehints in IDE's.
//
// Created on: 15 Nov 2025     Author: Daniel Owen 
//
// Copyright (c) 2025, Maptek Pty Ltd. All rights reserved. Licensed under the MIT License. 
//
/////////////////////////////////////////////////////////////////////////////////////////////
'''

from typing import Optional
import numpy as np
import numpy.typing as npt
from ferreus_rbf.config import Params
from ferreus_rbf.progress import Progress
from ferreus_rbf.interpolant_config import InterpolantSettings
from ferreus_rbf.isosurfacing import Mesh as Mesh, BoundaryClosure as BoundaryClosure

def get_evaluation_extents(
    extents: npt.NDArray[np.float64],
    resolution: float,
    *,
    sampling_transform: npt.NDArray[np.float64] | None = None,
) -> list[float]:
    """Return world-coordinate bounds covering all lattice evaluation points.

    Parameters
    ----------
    extents : npt.NDArray[np.float64]
        Finite clipping bounds [xmin, ymin, zmin, xmax, ymax, zmax], shape (6,).
    resolution : float
        Finite, positive world-space sampling resolution.
    sampling_transform : npt.NDArray[np.float64] | None, optional
        Optional affine transform applied to the sampling lattice to control its
        orientation and relative spacing. Provide the 3 x 3 linear part of the
        transform from world coordinates to sampling coordinates.
        If None, the default lattice is used. The resolution controls the overall
        sampling distance, so uniform scaling of the transform has no effect.

        This is useful for surfaces with a strong directional trend. Aligning the lattice with the
        structure allows finer sampling across thin features and coarser sampling along smoother directions.

    Returns
    -------
    list[float]
        Six world-coordinate bounds covering the lattice points sampled during
        extraction, which can extend beyond the clipping bounds. Use these bounds
        when preparing an evaluator for the same resolution and transform.

    Raises
    ------
    ValueError
        If the bounds, resolution, or sampling transform are invalid.
    """
    ...

class GlobalTrend:
    """
    Defines an anisotropy transform for an RBF problem by specifying
    principal directions and scaling ratios.
     
    The variant to use depends on the dimensionality of the RBF problem:  
     
    - ``GlobalTrend.one`` - for **1D problems**, with a single principal axis.  
    - ``GlobalTrend.two`` - for **2D problems**, with two axes lying in a plane,
      oriented by a rotation angle.  
    - ``GlobalTrend.three`` - for **3D problems**, with a full orientation
      defined by sequential rotations.
     
    Each variant encodes the relative scaling (ratios) along its principal axes,
    providing a compact way to represent anisotropy and directional stretching
    appropriate for the problem dimension.
     
    This is particularly useful when the input data shows a clear
    directional continuity or trend: by increasing the relative
    weighting along that direction, interpolation can better reflect
    the structure present in the data.
     
    **Note:** All angles are specified in **degrees**.    
    """    
    @classmethod
    def one(cls, major_ratio: float) -> "GlobalTrend": 
        """
        A 1D global trend.

        Represents anisotropy with a single scaling ratio along one principal axis.

        Parameters
        ----------
        major_ratio : float
            Scaling ratio along the principal axis.

        Returns
        -------
        GlobalTrend
        """
        ...
    
    @classmethod
    def two(cls, rotation_angle: float, major_ratio: float, minor_ratio: float) -> "GlobalTrend": 
        """
        A 2D global trend.

        Defined within the XY plane, oriented by a rotation angle.
        Two scaling ratios describe the major and minor axes lying in the rotated space.

        Parameters
        ----------
        rotation_angle : float
            Rotation angle in degrees (positive = clockwise).
        major_ratio : float
            Scaling ratio along the major axis, aligned with the rotation direction.
        minor_ratio : float
            Scaling ratio along the minor axis, perpendicular to the rotation direction within the plane.

        Returns
        -------
        GlobalTrend
        """
        ...
    
    @classmethod
    def three(
        cls,
        dip: float,
        dip_direction: float,
        pitch: float,
        major_ratio: float,
        semi_major_ratio: float,
        minor_ratio: float
    ) -> "GlobalTrend": 
        r"""
        A 3D global trend.

        Rotation conventions:  

         - Left-hand rule for rotations (positive = clockwise).  
         - Rotation sequence is Z-X-Z'.
        
        ```text
             +Z     +Y
             ^      ^
             |     /
             |    /
             |   /
             |  /
             | /
             |/
             o- - - - - - - -> +X
        ```
        
        Terminology:  

        - `dip_direction`: azimuth angle in the XY plane.  
        - `dip`: tilt angle from horizontal toward the dip direction.  
        - `strike`: dip_direction - 90 (perpendicular to dip direction).  
        - `pitch`: rotation within the tilted plane, measured from strike.  

        After the Z and X rotations, the plane is tilted; `pitch`
        rotates within that plane about the new Z' axis.
        
        ```text
                  +Z'
                  ^
                   \
                    \       strike
                     o - - - - - - - - - > -X'
                    /                   /
                   /                   /
                  / - - - - - - - - - /
              dipdir        \ pitch /
                /            \     /
               v              \   /
              +Y' - - - - - - - - -
        ```

        Parameters
        ----------
        dip : float
            Tilt angle in degrees from horizontal toward `dip_direction`.
        dip_direction : float
            Azimuth angle in degrees in the XY plane, defining tilt direction.
        pitch : float
            Rotation in degrees within the tilted plane, measured from strike.
        major_ratio : float
            Scaling ratio along the major axis (aligned with pitch).
        semi_major_ratio : float
            Scaling ratio along the semi-major axis (perpendicular to pitch within the plane).
        minor_ratio : float
            Scaling ratio along the minor axis (aligned with the plane normal).

        Returns
        -------
        GlobalTrend
        """
        ...

class RBFTestFunctions:
    r"""
    Various RBF test functions.

    3D test functions ``f1_3d``-``f8_3d`` are implemented from [1].

    # References
    1. Bozzini, Mira & Rossini, Milvia. (2002). *Testing methods for 3D scattered data interpolation.* 20, 111-135.
    """

    @staticmethod
    def franke_2d(points: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        r"""
        Franke's two-dimensional test function:

        $$
        \begin{aligned}
        F(x,y) &= 
        \tfrac{3}{4}\exp\!\left[
            -\frac{(9x-2)^2 + (9y-2)^2}{4}
        \right] \\[6pt]
        &\quad+ \tfrac{3}{4}\exp\!\left[
            -\frac{(9x+1)^2}{49}
            -\frac{(9y+1)^2}{10}
        \right] \\[6pt]
        &\quad+ \tfrac{1}{2}\exp\!\left[
            -\frac{(9x-7)^2 + (9y-3)^2}{4}
        \right] \\[6pt]
        &\quad- \tfrac{1}{5}\exp\!\left[
            -(9x-4)^2 - (9y-7)^2
        \right]
        \end{aligned}
        $$

        Parameters
        ----------
        points : (N, 2) float64 ndarray
            Points in the unit square ``[0, 1]^2``.

        Returns
        -------
        (N,) float64 ndarray
            Function values at the input points.
        """
        ...

    @staticmethod
    def f1_3d(points: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        r"""
        3D Franke-like test function:

        $$
        \begin{aligned}
        F(x,y,z) &= 
        \tfrac{3}{4}\exp\!\left[
            -\frac{(9x-2)^2 + (9y-2)^2 + (9z-2)^2}{4}
        \right] \\[6pt]
        &\quad+ \tfrac{3}{4}\exp\!\left[
            -\frac{(9x+1)^2}{49}
            -\frac{(9y+1)^2}{10}
            -\frac{(9z+1)^2}{10}
        \right] \\[6pt]
        &\quad+ \tfrac{1}{2}\exp\!\left[
            -\frac{(9x-7)^2 + (9y-3)^2 + (9z-5)^2}{4}
        \right] \\[6pt]
        &\quad- \tfrac{1}{5}\exp\!\left[
            -(9x-4)^2 - (9y-7)^2 - (9z-5)^2
        \right]
        \end{aligned}
        $$

        Parameters
        ----------
        points : (N, 3) float64 ndarray
            Points in the unit cube ``[0, 1]^3``.

        Returns
        -------
        (N,) float64 ndarray
            Function values at the input points.
        """
        ...

    @staticmethod
    def f2_3d(points: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        r"""
        $$
        F(x,y,z) = 
        \frac{
            \tanh(9z - 9x - 9y) + 1
        }{
            9
        }
        $$

        Parameters
        ----------
        points : (N, 3) float64 ndarray
            Points in the unit cube ``[0, 1]^3``.

        Returns
        -------
        (N,) float64 ndarray
        """
        ...

    @staticmethod
    def f3_3d(points: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        r"""
        $$
        F(x,y,z) =
        \frac{
            \cos(6z)\,\bigl(1.25 + \cos(5.4y)\bigr)
        }{
            6 + 6(3x - 1)^2
        }
        $$

        Parameters
        ----------
        points : (N, 3) float64 ndarray
            Points in the unit cube ``[0, 1]^3``.

        Returns
        -------
        (N,) float64 ndarray
        """
        ...

    @staticmethod
    def f4_3d(points: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        r"""
        $$
        F(x,y,z) =
        \frac{1}{3}\,
        \exp\!\left[
            -\frac{81}{16}
            \bigl(
                (x-\tfrac{1}{2})^2 +
                (y-\tfrac{1}{2})^2 +
                (z-\tfrac{1}{2})^2
            \bigr)
        \right]
        $$

        Parameters
        ----------
        points : (N, 3) float64 ndarray
            Points in the unit cube ``[0, 1]^3``.

        Returns
        -------
        (N,) float64 ndarray
        """
        ...

    @staticmethod
    def f5_3d(points: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        r"""
        $$
        F(x,y,z) =
        \frac{1}{3}\,
        \exp\!\left[
            -\frac{81}{4}
            \bigl(
                (x-\tfrac{1}{2})^2 +
                (y-\tfrac{1}{2})^2 +
                (z-\tfrac{1}{2})^2
            \bigr)
        \right]
        $$

        Parameters
        ----------
        points : (N, 3) float64 ndarray
            Points in the unit cube ``[0, 1]^3``.

        Returns
        -------
        (N,) float64 ndarray
        """
        ...

    @staticmethod
    def f6_3d(points: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        r"""
        $$
        F(x,y,z) =
        \frac{
            \sqrt{
                64 -
                81\bigl[
                    (x-\tfrac{1}{2})^2 +
                    (y-\tfrac{1}{2})^2 +
                    (z-\tfrac{1}{2})^2
                \bigr]
            }
        }{
            9
        }
        - \tfrac{1}{2}
        $$

        Parameters
        ----------
        points : (N, 3) float64 ndarray
            Points in the unit cube ``[0, 1]^3``.

        Returns
        -------
        (N,) float64 ndarray
        """
        ...

    @staticmethod
    def f7_3d(points: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        r"""
        Sigmoidal test function:

        $$
        F(x,y,z) =
        \frac{
            1
        }{
            \sqrt{
                1 + 2\exp\!\bigl(
                    -3\bigl(\sqrt{x^2 + y^2 + z^2} - 6.7\bigr)
                \bigr)
            }
        }
        $$

        Parameters
        ----------
        points : (N, 3) float64 ndarray
            Points in the unit cube ``[0, 1]^3``.

        Returns
        -------
        (N,) float64 ndarray
        """
        ...

    @staticmethod
    def f8_3d(points: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        r"""
        Peak function (independent of ``z``):

        $$
        \begin{aligned}
        F(x,y,z) &= 
        50\,\exp\!\left[
            -200\bigl((x-0.3)^2 + (y-0.3)^2\bigr)
        \right] \\[6pt]
        &\quad+ \exp\!\left[
            -50\bigl((x-0.5)^2 + (y-0.5)^2\bigr)
        \right]
        \end{aligned}
        $$

        Parameters
        ----------
        points : (N, 3) float64 ndarray
            Points in the unit cube ``[0, 1]^3``.

        Returns
        -------
        (N,) float64 ndarray
        """
        ...

class Coefficients:
    """
    Solved coefficients of an RBF system.
    """

    @property
    def point_coefficients(self) -> npt.NDArray[np.float64]:
        """Access the RBF coefficients for the source points.

        Returns
        ------- 
        npt.NDArray[np.float64]
            Array with shape (N, M), where N is the number of source points
            and M is the number of columns of values.
        """
        ...

    @property
    def poly_coefficients(self) -> Optional[npt.NDArray[np.float64]]:
        """Access the RBF coefficients for the Polynomial drift terms.

        Returns
        -------
        Optional[npt.NDArray[np.float64]] 
            Array with shape (B, M), if enabled, where B is the basis size 
            (number of polynomial terms added to the system) and M is the 
            number of columns of values.
        """
        ...

    @property
    def gradient_coefficients(self) -> Optional[npt.NDArray[np.float64]]:
        """Access the RBF coefficients for the gradient points.

        Returns
        -------
        Optional[npt.NDArray[np.float64]]
            Array with shape (M, D), if gradient points were given, where M is
            the number of gradient points and D is the dimensionality.
        """
        ...

class RBFInterpolator:
    """
    Radial basis function (RBF) interpolator.

    An ``RBFInterpolator`` represents a fitted RBF model built from input
    data points, their associated values, and a chosen kernel. Once
    constructed, it can be used to evaluate interpolated values at new
    locations, or serialized for later reuse.

    The interpolator stores:

    - The original input points and values.  
    - The solved RBF and polynomial coefficients.  
    - Kernel settings and solver parameters used during fitting.  
    - Optional global trend transforms (e.g. anisotropy/scaling/rotation).  
    - An optional direct or Fast Multipole Method (FMM) evaluator for efficient queries.
    """
    def __init__(
        self,
        points: npt.NDArray[np.float64],
        values: npt.NDArray[np.float64],
        interpolant_settings: InterpolantSettings,
        *,
        params: Optional[Params] = None,
        global_trend: Optional[GlobalTrend] = None,
        gradient_points: Optional[npt.NDArray[np.float64]] = None,
        gradients: Optional[npt.NDArray[np.float64]] = None,
        progress_callback: Optional[Progress] = None,
    ) -> None:
        """
        Parameters
        ----------
        points : npt.NDArray[np.float64]
            Coordinates of the input data points with shape (N, D), where N is the number of points
            and D is the dimensionality.
        values : npt.NDArray[np.float64]
            Observed values at the input source point locations with shape (N,) for scalar
            values or (N, K) for one or more value columns.
        interpolant_settings : InterpolantSettings
            Settings used to configure the interpolator.
        params : Optional[Params], optional
            Solver and algorithm parameters, by default None
        global_trend : Optional[GlobalTrend], optional
            Optional global trend transform (anisotropy / rotation), by default None
        gradient_points : Optional[npt.NDArray[np.float64]], optional
            Coordinates with shape (M, D) at which the gradient of the interpolant is
            constrained, making this a Hermite RBF interpolator, by default None.
            Must be given together with ``gradients``. Only supported with the cubic
            kernel and a single value column. The fitting accuracy applies to values and gradients
            alike; with a [`GlobalTrend`][ferreus_rbf.GlobalTrend] it applies to the gradients
            along the axes of the trend. Gradient points that duplicate one another are
            removed, keeping the first, unless ``test_unique`` is off in
            [`Params`][ferreus_rbf.config.Params].
        gradients : Optional[npt.NDArray[np.float64]], optional
            Gradient of the interpolant at each gradient point with shape (M, D),
            by default None
        progress_callback : Optional[Progress]
            Optional callback for reporting solver progress, by default None            
        """
        ...

    @property
    def source_points(self) -> npt.NDArray[np.float64]:
        """Access the stored source points from the interpolator

        Returns
        -------
        npt.NDArray[np.float64]
            Array of the source points with shape (N, D), where N is the number of source points
            and D is the dimenstionality.
        """
        ...

    @property
    def source_values(self) -> npt.NDArray[np.float64]:
        """Access the stored source values from the interpolator

        Returns
        -------
        npt.NDArray[np.float64]
            Array of interpolated values with shape (N,) for scalar values or (N, M) for
            multiple value columns.
        """
        ...

    @property
    def coefficients(self) -> Coefficients:
        """Access solved RBF coefficients.
        
        Returns
        -------
        Coefficients
            The solved RBF coefficients.
        """
        ...


    def evaluate(
        self,
        targets: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """Evaluate the interpolant at `target_points` using a **one-shot** evaluator.

        This is the most convenient way to evaluate a single batch: it builds a
        temporary evaluator, evaluates, and discards it. Direct evaluation is used
        below Params.direct_eval_threshold; otherwise an FMM tree is used. If a
        `global_trend` is present, the target points are transformed for evaluation.

        For FMM, extents are computed as the **union** of source and target point
        bounding boxes to ensure all targets can be assigned to tree boxes.

        Parameters
        ----------
        targets : npt.NDArray[np.float64]
            Coordinates of the target data points with shape (N, D), where N is the number of points
            and D is the dimensionality.

        Returns
        -------
        values : npt.NDArray[np.float64]
            Array of interpolated values with shape (N,) for scalar values or (N, M) for
            multiple value columns.
        """
        ...

    def evaluate_with_gradients(
        self,
        targets: npt.NDArray[np.float64],
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Evaluate the interpolant and its gradient at `target_points` using a **one-shot** evaluator.

        This is the most convenient way to evaluate a single batch: it builds a
        temporary evaluator, evaluates, and discards it. Direct evaluation is used
        below Params.direct_eval_threshold; otherwise an FMM tree is used. If a
        `global_trend` is present, the target points are transformed for evaluation.

        For FMM, extents are computed as the **union** of source and target point
        bounding boxes to ensure all targets can be assigned to tree boxes.

        Parameters
        ----------
        targets : npt.NDArray[np.float64]
            Coordinates of the target data points with shape (N, D), where N is the number of points
            and D is the dimensionality.

        Returns
        -------
        values : npt.NDArray[np.float64]
            Array of interpolated values with shape (N,) for scalar values or (N, M) for
            multiple value columns.
        gradient : npt.NDArray[np.float64]
            Array of interpolated gradients with shape (N, D x M), where N is the number of target points,
            D is the dimensionality and M is the number of columns of values interpolated.    
            The gradient values are stored in batches of D columns, so the first D columns are for each dimension
            of the first column of values evaluated, the second D columns are for each dimension of the second column
            of values evaluated etc.
        """
        ...

    def evaluate_at_source(self, *, add_nugget: bool = False) -> npt.NDArray[np.float64]:
        """Evaluate the interpolant **at the original source points**.

        Useful for **convergence checks** and diagnostics.

        Parameters
        ----------
        add_nugget : Optional[bool], optional
            Whether to add the nugget effect back to the result, by default False
            
            When `add_nugget = True`, the diagonal “nugget” term is added back so the evaluated
            values should match the input samples to within the solver's tolerance (undoing any
            smoothing from the nugget).
            
            When `add_nugget = False`, you observe the smoothed/regularised fit.
            
        Returns
        -------
        values : npt.NDArray[np.float64]
            Array of interpolated values with shape (N,) for scalar values or (N, M) for
            multiple value columns.
        
        Notes
        -----
        This path uses a sparse/leaf-only evaluation strategy optimized for source-point queries.
        """
        ...

    def build_evaluator(self, extents: Optional[npt.NDArray[np.float64]] = None) -> None:
        """Build and store a direct or FMM evaluator for **repeated evaluations**.

        Below Params.direct_eval_threshold, direct evaluation ignores extents
        and accepts targets anywhere. Extent restrictions apply only to FMM.

        Use this when you'll call [`evaluate_targets`][ferreus_rbf.RBFInterpolator.evaluate_targets] many times (e.g. during
        isosurfacing or interactive probing). The evaluator is constructed once and
        saved inside the interpolator.

        Parameters
        ----------
        extents : Optional[npt.NDArray[np.float64]], optional
            AABB extents to build the evaluator `[min_0.., max_0..]`, by default None.
            If None, extents are derived from the (transformed, if applicable) source points.
        """
        ...

    def build_grid_evaluator(self, extents: list[float], spacing: list[float]) -> None:
        """Build and store a direct or FMM evaluator for **repeated grid evaluations**.

        Use this when you'll call
        [`evaluate_grid_targets`][ferreus_rbf.RBFInterpolator.evaluate_grid_targets] or
        [`evaluate_grid_targets_with_gradients`][ferreus_rbf.RBFInterpolator.evaluate_grid_targets_with_gradients]
        many times (e.g. during isosurfacing or interactive probing). The evaluator
        is constructed once and saved inside the interpolator.

        Below Params.direct_eval_threshold, direct evaluation accepts targets anywhere.
        Extent restrictions apply only to FMM. The FMM domain is built from the **union**
        of source and requested grid bounds, with local coefficients prepared for reuse.
        When no `global_trend` is present, the grid also guides FMM evaluator tree refinement.

        Parameters
        ----------
        extents : list[float]
            World-coordinate grid bounds `[min_0.., max_0..]`, with two bounds per axis.
            The bounds must be finite and ordered, and the dimensionality must match
            the interpolator.
        spacing : list[float]
            Positive, finite sample spacing on each axis. Samples begin at the lower
            bounds; the final sample may fall short of the upper bound.

        Raises
        ------
        ValueError
            If the bounds or spacing are invalid, the grid dimensionality differs from
            the interpolator, or the sample count exceeds the supported index range.

        Notes
        -----
        For FMM, the requested bounds must cover all future grid targets. If a
        `global_trend` is present, the evaluator domain is transformed consistently
        with the source points. Subsequent grid evaluations return an error if targets
        cannot be assigned to the stored tree boxes.
        """
        ...

    def evaluate_grid(self, extents: list[float], spacing: list[float]) -> npt.NDArray[np.float64]:
        """Evaluate the interpolant on a regular grid using a **one-shot** evaluator.

        This is the most convenient way to evaluate a single grid: it builds a
        temporary evaluator, evaluates, and discards it. Direct evaluation is used
        below Params.direct_eval_threshold; otherwise an FMM tree is used. If a
        `global_trend` is present, grid targets are transformed for evaluation.

        For FMM, extents are computed as the **union** of source and requested grid
        bounding boxes to ensure all targets can be assigned to tree boxes.

        Parameters
        ----------
        extents : list[float]
            World-coordinate grid bounds `[min_0.., max_0..]`, with two bounds per axis.
            The bounds must be finite and ordered, and the dimensionality must match
            the interpolator.
        spacing : list[float]
            Positive, finite sample spacing on each axis. Samples begin at the lower
            bounds; the final sample may fall short of the upper bound.

        Returns
        -------
        values : npt.NDArray[np.float64]
            Array of interpolated values with shape `grid_shape` for scalar values or
            `grid_shape + (M,)` for multiple value columns, where M is the number of
            columns of values interpolated. Each grid axis has
            `floor((max_i - min_i) / spacing_i) + 1` samples, subject to floating-point
            rounding at the upper bound. Spatial axes follow the order of `extents`
            and `spacing`, with the last spatial axis varying fastest (C order).

        Raises
        ------
        ValueError
            If the bounds or spacing are invalid, the grid dimensionality differs from
            the interpolator, or the sample count exceeds the supported index range.
            Also raised if grid targets cannot be assigned to the FMM tree boxes.

        Notes
        -----
        Target coordinates are generated as needed, without storing the complete
        coordinate matrix. The returned value array is fully allocated.
        For repeated evaluations, prefer
        [`build_grid_evaluator`][ferreus_rbf.RBFInterpolator.build_grid_evaluator] +
        [`evaluate_grid_targets`][ferreus_rbf.RBFInterpolator.evaluate_grid_targets] to amortize setup cost.
        """
        ...

    def evaluate_grid_with_gradients(self, extents: list[float], spacing: list[float]) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Evaluate the interpolant and its gradient on a regular grid using a **one-shot** evaluator.

        This is the most convenient way to evaluate a single grid: it builds a
        temporary evaluator, evaluates, and discards it. Direct evaluation is used
        below Params.direct_eval_threshold; otherwise an FMM tree is used. If a
        `global_trend` is present, grid targets are transformed for evaluation.

        For FMM, extents are computed as the **union** of source and requested grid
        bounding boxes to ensure all targets can be assigned to tree boxes.

        Parameters
        ----------
        extents : list[float]
            World-coordinate grid bounds `[min_0.., max_0..]`, with two bounds per axis.
            The bounds must be finite and ordered, and the dimensionality must match
            the interpolator.
        spacing : list[float]
            Positive, finite sample spacing on each axis. Samples begin at the lower
            bounds; the final sample may fall short of the upper bound.

        Returns
        -------
        values : npt.NDArray[np.float64]
            Array of interpolated values with shape `grid_shape` for scalar values or
            `grid_shape + (M,)` for multiple value columns, where M is the number of
            columns of values interpolated. Each grid axis has
            `floor((max_i - min_i) / spacing_i) + 1` samples, subject to floating-point
            rounding at the upper bound. Spatial axes follow the order of `extents`
            and `spacing`, with the last spatial axis varying fastest (C order).
        gradients : npt.NDArray[np.float64]
            Array of interpolated gradients with shape `grid_shape + (D,)` for scalar
            values or `grid_shape + (M, D)` for multiple value columns, where D is the
            dimensionality and M is the number of columns of values interpolated.
            The final axis contains the gradient components in coordinate-axis order.

        Raises
        ------
        ValueError
            If the bounds or spacing are invalid, the grid dimensionality differs from
            the interpolator, or the sample count exceeds the supported index range.
            Also raised if grid targets cannot be assigned to the FMM tree boxes.
            Also raised if the kernel does not support gradient evaluation.

        Notes
        -----
        Target coordinates are generated as needed, without storing the complete
        coordinate matrix. The returned value and gradient arrays are fully allocated.
        For repeated evaluations, prefer
        [`build_grid_evaluator`][ferreus_rbf.RBFInterpolator.build_grid_evaluator] +
        [`evaluate_grid_targets_with_gradients`][ferreus_rbf.RBFInterpolator.evaluate_grid_targets_with_gradients] to amortize setup cost.
        """
        ...

    def evaluate_grid_targets(self, extents: list[float], spacing: list[float]) -> npt.NDArray[np.float64]:
        """Evaluate the interpolant on a regular grid using the **stored** evaluator.

        Build the evaluator first with
        [`build_grid_evaluator`][ferreus_rbf.RBFInterpolator.build_grid_evaluator] or
        [`build_evaluator`][ferreus_rbf.RBFInterpolator.build_evaluator].
        This is the fast path for repeated calls. If a `global_trend` is present,
        grid targets are transformed consistently with the stored evaluator.

        Parameters
        ----------
        extents : list[float]
            World-coordinate grid bounds `[min_0.., max_0..]`, with two bounds per axis.
            The bounds must be finite and ordered, and the dimensionality must match
            the interpolator.
        spacing : list[float]
            Positive, finite sample spacing on each axis. Samples begin at the lower
            bounds; the final sample may fall short of the upper bound.

        Returns
        -------
        values : npt.NDArray[np.float64]
            Array of interpolated values with shape `grid_shape` for scalar values or
            `grid_shape + (M,)` for multiple value columns, where M is the number of
            columns of values interpolated. Each grid axis has
            `floor((max_i - min_i) / spacing_i) + 1` samples, subject to floating-point
            rounding at the upper bound. Spatial axes follow the order of `extents`
            and `spacing`, with the last spatial axis varying fastest (C order).

        Raises
        ------
        ValueError
            If the bounds or spacing are invalid, the grid dimensionality differs from
            the interpolator, or the sample count exceeds the supported index range.
            Also raised if no evaluator has been built, or, with FMM, if grid targets
            cannot be assigned to the stored tree boxes.

        Notes
        -----
        Target coordinates are generated as needed, without storing the complete
        coordinate matrix. The returned value array is fully allocated.
        """
        ...

    def evaluate_grid_targets_with_gradients(self, extents: list[float], spacing: list[float]) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Evaluate the interpolant and its gradient on a regular grid using the **stored** evaluator.

        Build the evaluator first with
        [`build_grid_evaluator`][ferreus_rbf.RBFInterpolator.build_grid_evaluator] or
        [`build_evaluator`][ferreus_rbf.RBFInterpolator.build_evaluator].
        This is the fast path for repeated calls. If a `global_trend` is present,
        grid targets are transformed consistently with the stored evaluator.

        Parameters
        ----------
        extents : list[float]
            World-coordinate grid bounds `[min_0.., max_0..]`, with two bounds per axis.
            The bounds must be finite and ordered, and the dimensionality must match
            the interpolator.
        spacing : list[float]
            Positive, finite sample spacing on each axis. Samples begin at the lower
            bounds; the final sample may fall short of the upper bound.

        Returns
        -------
        values : npt.NDArray[np.float64]
            Array of interpolated values with shape `grid_shape` for scalar values or
            `grid_shape + (M,)` for multiple value columns, where M is the number of
            columns of values interpolated. Each grid axis has
            `floor((max_i - min_i) / spacing_i) + 1` samples, subject to floating-point
            rounding at the upper bound. Spatial axes follow the order of `extents`
            and `spacing`, with the last spatial axis varying fastest (C order).
        gradients : npt.NDArray[np.float64]
            Array of interpolated gradients with shape `grid_shape + (D,)` for scalar
            values or `grid_shape + (M, D)` for multiple value columns, where D is the
            dimensionality and M is the number of columns of values interpolated.
            The final axis contains the gradient components in coordinate-axis order.

        Raises
        ------
        ValueError
            If the bounds or spacing are invalid, the grid dimensionality differs from
            the interpolator, or the sample count exceeds the supported index range.
            Also raised if no evaluator has been built, or, with FMM, if grid targets
            cannot be assigned to the stored tree boxes.
            Also raised if the kernel does not support gradient evaluation.

        Notes
        -----
        Target coordinates are generated as needed, without storing the complete
        coordinate matrix. The returned value and gradient arrays are fully allocated.
        """
        ...

    def evaluate_targets(
        self,
        targets: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """Evaluate using the **stored** evaluator built by [`build_evaluator`][ferreus_rbf.RBFInterpolator.build_evaluator].

        This is the fast path for repeated calls. If a `global_trend` is present,
        target points are transformed consistently with the stored evaluator.

        Panics
        ------

        - If called before [`build_evaluator`][ferreus_rbf.RBFInterpolator.build_evaluator].
        - With FMM, if any `target_points` lie **outside** the extents used to build the evaluator.

        Parameters
        ----------
        targets : npt.NDArray[np.float64]
            Coordinates of the target data points with shape (N, D), where N is the number of points
            and D is the dimensionality.

        Returns
        -------
        values : npt.NDArray[np.float64]
            Array of interpolated values with shape (N,) for scalar values or (N, M) for
            multiple value columns.
        """
        ...

    def evaluate_targets_with_gradients(
        self,
        targets: npt.NDArray[np.float64]
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Evaluate the interpolant and gradient using the **stored** evaluator built by [`build_evaluator`][ferreus_rbf.RBFInterpolator.build_evaluator].

        This is the fast path for repeated calls. If a `global_trend` is present,
        target points are transformed consistently with the stored evaluator.

        Panics
        ------

        - If called before [`build_evaluator`][ferreus_rbf.RBFInterpolator.build_evaluator].
        - With FMM, if any `target_points` lie **outside** the extents used to build the evaluator.

        Parameters
        ----------
        targets : npt.NDArray[np.float64]
            Coordinates of the target data points with shape (N, D), where N is the number of points
            and D is the dimensionality.

        Returns
        -------
        values : npt.NDArray[np.float64]
            Array of interpolated values with shape (N,) for scalar values or (N, M) for
            multiple value columns.
        gradients : npt.NDArray[np.float64]
            Array of interpolated gradients with shape (N, D x M), where N is the number of target points,
            D is the dimensionality and M is the number of columns of values interpolated.    
            The gradient values are stored in batches of D columns, so the first D columns are for each dimension
            of the first column of values evaluated, the second D columns are for each dimension of the second column
            of values evaluated etc.          
        """
        ...

    def build_isosurface(
        self,
        extents: npt.NDArray[np.float64],
        resolution: float,
        isovalue: float,
        boundary_closure: Optional[BoundaryClosure] = None,
        refinement_passes: Optional[int] = None,
    ) -> Mesh:
        """Extract an isosurface using regularised marching tetrahedra.

        Parameters
        ----------
        extents : npt.NDArray[np.float64]
            Evaluation domain `[minx, miny, minz, maxx, maxy, maxz]`.
        resolution : float
            Sampling lattice step in world units.
        isovalue : float
            Scalar level to extract.
        boundary_closure : BoundaryClosure | None, optional
            Boundary closure method to use. If None, leaves clipped boundaries open.
        refinement_passes : int | None, optional
            Number of passes that move the mesh vertices onto the isosurface after meshing.
            Each pass evaluates the function and its gradient once at every vertex. If None,
            a single pass is performed. Use 0 to disable refinement.

        Returns
        -------
        Mesh
            Extracted triangle mesh.
        """
        ...

    def build_isosurfaces(
        self,
        extents: npt.NDArray[np.float64],
        resolution: float,
        isovalues: list[float],
        boundary_closure: Optional[BoundaryClosure] = None,
        refinement_passes: Optional[int] = None,
    ) -> list[Mesh]:
        """Convenience wrapper for [`build_isosurface`][ferreus_rbf.RBFInterpolator.build_isosurface] that
        can extract multiple meshes from a list of isovalues at once.

        Parameters
        ----------
        extents : npt.NDArray[np.float64]
            evaluation domain `[minx, miny, minz, maxx, maxy, maxz]`
        resolution : float
            grid step in world units.
        isovalues : list[float]
            list of scalar levels to extract.
        boundary_closure : BoundaryClosure | None, optional
            Boundary closure method to use. If None, leaves clipped boundaries open.
        refinement_passes : int | None, optional
            Number of passes that move the mesh vertices onto the isosurface after meshing.
            Each pass evaluates the function and its gradient once at every vertex. If None,
            a single pass is performed. Use 0 to disable refinement.

        Returns
        -------
        list[Mesh]
            One mesh per requested isovalue.
        """
        ...

    def save_model(
        self,
        path: str,
    ) -> None:
        """Save this interpolator to a **JSON envelope** `{ format, version, model }`.

        The on-disk format is versioned via `JSON_FORMAT_NAME` and `JSON_VERSION`.
        Files produced here are intended to be read back with [`load_model`][ferreus_rbf.RBFInterpolator.load_model].

        Parameters
        ----------
        path : str
            file path to save the model to.

        """
        ...

    @staticmethod
    def load_model(
        path: str,
        progress_callback: Optional[Progress] = None
    ) -> RBFInterpolator: 
        """Load an interpolator from a versioned **JSON envelope**, validating format & version,
        saved using [save_model][ferreus_rbf.RBFInterpolator.save_model].

        If `progress_callback` is given, the returned model reports the progress of subsequent
        isosurface extractions to it.

        Spheroidal models with a nugget that were saved by version 0.3 raise an `OSError`, and
        must be fitted again. Version 0.3 fitted them with the total sill instead of the
        partial sill.

        Version 0.3 did not save the interpolation order of the FMM. For a large model without
        one, it is measured when loading, which is slower. Saving the loaded model keeps it.

        Parameters
        ----------
        path : str
            file path to load the model from.
        progress_callback : Optional[Progress], optional
            Progress callback operator, by default None

        Returns
        -------
        RBFInterpolator
            A solved RBFInterpolator that can be used for evaluations and surfacing.
        """
        ...

