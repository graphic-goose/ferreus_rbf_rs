'''
/////////////////////////////////////////////////////////////////////////////////////////////
//
// Stubs file for Python bindings of the config module that enables typehints in IDE's.
//
// Created on: 15 Nov 2025     Author: Daniel Owen 
//
// Copyright (c) 2025, Maptek Pty Ltd. All rights reserved. Licensed under the MIT License. 
//
/////////////////////////////////////////////////////////////////////////////////////////////
'''

from enum import Enum
from typing import ClassVar, Optional
from ferreus_rbf.interpolant_config import RBFKernelType

class SizePolicy:
    """
    Controls whether a size is calculated automatically or provided by the user.
    Auto calculates the size when the tree is built.
    Fixed(n) uses the provided positive value without adjusting it.
    """
    Auto: ClassVar["SizePolicy"]
    @staticmethod
    def Fixed(value: int) -> "SizePolicy": ...
    def __repr__(self) -> str: ...

class Solvers(Enum):
    """
    Enum for the available iterative solvers.
    """
    DDM = 0
    """Domain Decomposition solver."""
    
    FGMRES = 1
    """Flexible generalised minimal residual method (FGMRES) solver."""

class FmmCompressionType(Enum):
    """
    Enum for the available compression methods for the M2L operators in the
    FMM evaluator.

    """
    None_ = 0
    """No compression applied to M2L operators"""

    SVD = 1
    """A truncated Singular Value Decompositio (SVD) is performed on the M2L operators."""

    ACA = 2
    """Adaptive cross approximation (ACA) is performed on the M2L operators, followed by SVD recompression."""

class DDMParams:
    """
    Parameters controlling construction of the **domain decomposition hierarchy**.
    
    `ferreus_rbf` employs a *domain decomposition preconditioner* to accelerate
    convergence of the iterative RBF solver. The algorithm recursively partitions
    the input point cloud into a hierarchy of overlapping subdomains, within which
    local RBF systems are solved directly and combined to form a global preconditioner.
    
    This class defines the key thresholds and ratios governing how that
    hierarchy is generated - for example, the number of points permitted per
    leaf domain, how much overlap occurs between neighboring subdomains, and
    the scale at which coarse levels are formed.
    
    ### Intended Usage
    This configuration is part of the public API mainly for **developers and
    advanced users** who wish to experiment with or tune the decomposition
    process. For example, increasing subdomain overlap and coarse ratio can
    improve convergence, but at the cost of higher memory usage.
    In general, the default values have been selected to provide
    a robust trade-off between memory usage and solver performance across
    a wide range of problem sizes.
    
    Default values when [`DDMParams`][ferreus_rbf.config.DDMParams] isn't provided to [`RBFInterpolator`][ferreus_rbf.RBFInterpolator]: 

    - `leaf_threshold`: `256`  
    - `overlap_knn`: `32`  
    - `coarse_reduction_factor`: `10`  
    - `coarse_threshold`: `2048`     

    Parameters
    ----------
    leaf_threshold : int
        Target maximum number of internal points within a leaf domain.
    overlap_knn : int
        Number of nearest neighbours of each internal point to query to find overlapping points.
    coarse_reduction_factor : int
        Maximum reduction factor between consecutive levels of the domain decomposition hierarchy.
    coarse_threshold : int
        Maximum number of points in the coarsest level. Must be positive.
    """
    def __init__(
        self,
        leaf_threshold: int,
        overlap_knn: int,
        coarse_reduction_factor: int,
        coarse_threshold: int,
    ) -> None: ...

class FmmParams:
    """
    Parameters controlling the **Fast Multipole Method (FMM)** evaluator.
    
    These settings configure the ``ferreus_bbfmm`` backend, which performs
    fast evaluation of RBF interpolants by hierarchically partitioning space
    and approximating long-range interactions through low-rank interpolation
    and optional M2L operator compression.
    
    ### Intended Usage
    This configuration is primarily exposed for **developers and advanced users**
    who wish to experiment with or tune FMM performance. In general, the
    default values have been selected to provide a rubust balance between accuracy,
    memory usage, and computation time across a broad range of problems.
    
    The interpolation order is chosen to meet the requested accuracy, so a smaller
    accuracy improves the approximation but also increases computational cost.
    By default (`accuracy` is `None`) the order used for fitting is measured, not predicted:
    the solver's first matrix-vector product is compared with direct sums at 300 sampled
    points, and the order is the lowest expected to keep that error within the fitting
    tolerance / 10. The order is then checked at that value and raised one step at a time
    while each step at least halves the error. Evaluators use the higher of the fitted
    order and the order for an accuracy of the fitting tolerance / 100. For a loaded model
    that was saved without an order, the order is measured in the same way if the FMM will
    be used for evaluation. A model that was just solved directly evaluates with that
    accuracy alone.
    Both are in the units of the data values (a relative tolerance is
    scaled by the root mean square of the data values). Setting `accuracy` chooses the
    order from the kernel's interpolation error alone, for fitting and evaluation; an
    accuracy that is too loose may stall solver convergence.  
    
    Default values when [`FmmParams`][ferreus_rbf.config.FmmParams] isn't provided to [`RBFInterpolator`][ferreus_rbf.RBFInterpolator]: 
    
    - `accuracy`: `None` (fitting order measured; evaluation uses at least that order)  
    - `max_points_per_cell`: `SizePolicy.Auto`  
    - `compression_type`: [`FmmCompressionType.ACA`][ferreus_rbf.config.FmmCompressionType.ACA]  
    - `eval_chunk_size`: `1024`  

    Parameters
    ----------
    accuracy : Optional[float]
        Accuracy of the far-field approximation, from which the interpolation order is chosen.
        `None` measures the order used for fitting (its sampled matvec error must be within
        the fitting tolerance / 10) and evaluates with the higher of that order and the order
        for an accuracy of the fitting tolerance / 100 (that accuracy alone when no order was
        measured), both in the units of the data values.
    max_points_per_cell : SizePolicy
        Maximum number of points per cell before it is subdivided.
        For fitting, Auto uses max(256, the largest power of two <= interpolation_order^dimensions).
        For evaluation, Auto uses 256. Fixed(n) uses the provided positive limit for both.
    compression_type : FmmCompressionType
        What type of compression to apply to the M2L operators.
    eval_chunk_size : int
        Number of target points to evaluate in each FMM chunk.
    """
    def __init__(
        self,
        accuracy: Optional[float],
        max_points_per_cell: SizePolicy,
        compression_type: FmmCompressionType,
        eval_chunk_size: int,
    ) -> None: ...

class Params:
    """
    Configuration parameters controlling how an RBF system is solved.

    A ``Params`` instance specifies solver options, accuracy targets,
    domain decomposition behaviour, fast multipole settings, and other
    controls for model fitting and evaluation.

    Default values when [`Params`][ferreus_rbf.config.Params] isn't provided to [`RBFInterpolator`][ferreus_rbf.RBFInterpolator]: 

    - `solver_type`: [`Solvers.FGMRES`][ferreus_rbf.config.Solvers.FGMRES]   
    - `ddm_params`: Default DDMParams  
    - `fmm_params`: Default FmmParams  
    - `direct_eval_threshold`: `4096`
    - `direct_eval_batch_size`: `128`
    - `naive_solve_threshold`: `1500`  
    - `test_unique`: `true`  
    """
    def __init__(
        self,
        kernel_type: RBFKernelType,
        *,
        solver_type: Optional[Solvers] = None,
        ddm_params: Optional[DDMParams] = None,
        fmm_params: Optional[FmmParams] = None,
        naive_solve_threshold: Optional[int] = None,
        test_unique: Optional[bool] = None,
        direct_eval_threshold: Optional[int] = None,
        direct_eval_batch_size: Optional[int] = None,
    ) -> None: 
        """
        Parameters
        ----------
        kernel_type : RBFKernel
            The [`RBFKernel`][ferreus_rbf.interpolant_config.RBFKernelType] variant being used.
        solver_type : Optional[Solvers]
            Iterative solver to use when fitting the RBF system.
        ddm_params : Optional[DDMParams]
            Parameters controlling domain decomposition preconditioning.
        fmm_params : Optional[FmmParams]
            Parameters controlling the fast multipole method (FMM).
        naive_solve_threshold : Optional[int]
            Threshold below which the system is solved directly rather than using iterative methods.
        direct_eval_threshold : Optional[int]
            Use direct evaluation below this source count; zero forces FMM.
            Independent of naive_solve_threshold. Direct evaluation supports targets outside source extents.
        direct_eval_batch_size : Optional[int]
            Positive target batch size for direct evaluation, independent of FMM settings.
        test_unique : Optional[bool]
            Whether to test for and remove duplicate source points. This is highly recommended, as in order to ensure a unique solution to the RBF, the source points must be unique.
        """
        ...
