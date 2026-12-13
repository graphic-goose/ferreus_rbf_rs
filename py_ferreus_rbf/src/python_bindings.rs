/////////////////////////////////////////////////////////////////////////////////////////////
//
// Implements PyO3 bindings, configuration wrappers, and NumPy conversion utilities for ferreus_rbf.
//
// Created on: 15 Nov 2025     Author: Daniel Owen
//
// Copyright (c) 2025, Maptek Pty Ltd. All rights reserved. Licensed under the MIT License.
//
/////////////////////////////////////////////////////////////////////////////////////////////

use faer::{Mat, MatRef};
use faer_ext::IntoFaer;
use ferreus_rbf::{self, config, interpolant_config};
use ferreus_rbf::{
    isosurfacing::{BoundaryClosure as RbfBoundaryClosure, ClusterMethod as RbfClusterMethod},
    progress::ProgressSinkExt,
};
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyType};
use std::sync::Arc;

/// Convert a NumPy array into a 'faer::MatRef<T>'.
fn numpy_to_matref<'py, T>(
    py: Python<'py>,
    obj: &'py Py<PyAny>,
) -> Result<MatRef<'py, T>, &'static str>
where
    T: numpy::Element + Copy,
{
    if let Ok(array2) = obj.extract::<PyReadonlyArray2<T>>(py) {
        return Ok(array2.into_faer());
    }

    if let Ok(array1) = obj.extract::<PyReadonlyArray1<T>>(py) {
        return Ok(array1.into_faer().as_mat());
    }

    Err("Expected a 1D or 2D NumPy array of the requested dtype")
}

/// Convert a `faer::MatRef<T>` to a NumPy array.
pub fn matref_to_numpy<'py, T>(mat: MatRef<'_, T>, py: Python<'py>) -> Bound<'py, PyArray2<T>>
where
    T: numpy::Element + Copy,
{
    let (nrows, ncols) = mat.shape();

    let array = PyArray2::<T>::zeros(py, [nrows, ncols], false);
    let mut slice_mut = unsafe { array.as_array_mut() };

    for i in 0..nrows {
        for j in 0..ncols {
            slice_mut[[i, j]] = mat[(i, j)];
        }
    }

    array
}

/// Convert a `faer::Mat<T>` to a NumPy array.
pub fn mat_to_numpy<'py, T>(mat: &Mat<T>, py: Python<'py>) -> Bound<'py, PyArray2<T>>
where
    T: numpy::Element + Copy,
{
    let (nrows, ncols) = mat.shape();

    let array = PyArray2::<T>::zeros(py, [nrows, ncols], false);
    let mut slice_mut = unsafe { array.as_array_mut() };

    for i in 0..nrows {
        for j in 0..ncols {
            slice_mut[[i, j]] = *mat.get(i, j);
        }
    }

    array
}

pub fn mat_to_numpy_scalar_or_matrix<'py, T>(mat: &Mat<T>, py: Python<'py>) -> Py<PyAny>
where
    T: numpy::Element + Copy,
{
    let (nrows, ncols) = mat.shape();

    if ncols == 1 {
        let array = PyArray1::<T>::zeros(py, nrows, false);
        let mut slice_mut = unsafe { array.as_array_mut() };

        for i in 0..nrows {
            slice_mut[i] = *mat.get(i, 0);
        }

        return array.into_any().into();
    }

    mat_to_numpy(mat, py).into_any().into()
}

fn numpy_to_scalar_column<'py>(py: Python<'py>, obj: &'py Py<PyAny>, name: &str) -> Mat<f64> {
    let result = numpy_to_matref::<f64>(py, obj)
        .unwrap_or_else(|_| panic!("{name} must return a 1D or 2D float64 numpy array"))
        .to_owned();

    if result.ncols() != 1 {
        panic!(
            "{name} must return shape (N,) or (N, 1); got ({}, {})",
            result.nrows(),
            result.ncols()
        );
    }

    result
}

fn numpy_to_value_matrix<'py>(
    py: Python<'py>,
    obj: &'py Py<PyAny>,
    name: &str,
) -> PyResult<Mat<f64>> {
    numpy_to_matref::<f64>(py, obj)
        .map(|mat| mat.to_owned())
        .map_err(|_| PyValueError::new_err(format!("{name} must be a 1D or 2D float64 array")))
}

#[pyclass]
pub struct Mesh {
    inner: ferreus_rbf::isosurfacing::Mesh,
}

impl From<ferreus_rbf::isosurfacing::Mesh> for Mesh {
    fn from(inner: ferreus_rbf::isosurfacing::Mesh) -> Self {
        Self { inner }
    }
}

#[pymethods]
impl Mesh {
    #[getter]
    fn vertices<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        mat_to_numpy(&self.inner.vertices, py)
    }

    #[getter]
    fn facets<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<usize>> {
        mat_to_numpy(&self.inner.facets, py)
    }

    fn save_obj(&self, path: &str, name: &str) -> PyResult<()> {
        self.inner.save_obj(path, name).map_err(PyOSError::new_err)
    }
}

#[pyclass(eq, eq_int)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ClusterMethod {
    #[pyo3(name = "None_")]
    None,
    Average,
    CurvatureWeighted,
}

impl From<ClusterMethod> for RbfClusterMethod {
    fn from(cluster: ClusterMethod) -> RbfClusterMethod {
        match cluster {
            ClusterMethod::None => RbfClusterMethod::None,
            ClusterMethod::Average => RbfClusterMethod::Average,
            ClusterMethod::CurvatureWeighted => RbfClusterMethod::CurvatureWeighted,
        }
    }
}

#[pyclass(eq, eq_int)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BoundaryClosure {
    #[pyo3(name = "None_")]
    None,
    ClosePositive,
    CloseNegative,
}

impl From<BoundaryClosure> for RbfBoundaryClosure {
    fn from(closure: BoundaryClosure) -> RbfBoundaryClosure {
        match closure {
            BoundaryClosure::None => RbfBoundaryClosure::None,
            BoundaryClosure::ClosePositive => RbfBoundaryClosure::ClosePositive,
            BoundaryClosure::CloseNegative => RbfBoundaryClosure::CloseNegative,
        }
    }
}

#[pyclass(eq, eq_int)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Solvers {
    DDM,
    FGMRES,
}

impl From<Solvers> for config::Solvers {
    fn from(s: Solvers) -> config::Solvers {
        match s {
            Solvers::DDM => config::Solvers::DDM,
            Solvers::FGMRES => config::Solvers::FGMRES,
        }
    }
}

/// Controls whether a size is calculated automatically or provided by the user.
/// Auto calculates the size when the tree is built.
/// Fixed(n) uses the provided positive value without adjusting it.
#[pyclass(frozen, eq)]
#[derive(Clone, Copy, PartialEq)]
pub struct SizePolicy {
    inner: config::SizePolicy,
}

#[pymethods]
impl SizePolicy {
    #[classattr]
    #[allow(non_snake_case)]
    fn Auto() -> Self {
        Self {
            inner: config::SizePolicy::Auto,
        }
    }

    #[staticmethod]
    #[allow(non_snake_case)]
    fn Fixed(value: usize) -> PyResult<Self> {
        if value == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "fixed size must be positive",
            ));
        }
        Ok(Self {
            inner: config::SizePolicy::Fixed(value),
        })
    }

    fn __repr__(&self) -> String {
        match self.inner {
            config::SizePolicy::Auto => "SizePolicy.Auto".into(),
            config::SizePolicy::Fixed(n) => format!("SizePolicy.Fixed({n})"),
        }
    }
}

/// Parameters controlling the domain decomposition preconditioner.
#[pyclass]
#[derive(Clone)]
pub struct DDMParams {
    inner: config::DDMParams,
}
#[pymethods]
impl DDMParams {
    #[new]
    #[pyo3(signature=(leaf_threshold, overlap_knn, coarse_reduction_factor, coarse_threshold))]
    fn new(
        leaf_threshold: usize,
        overlap_knn: usize,
        coarse_reduction_factor: usize,
        coarse_threshold: usize,
    ) -> PyResult<Self> {
        if coarse_threshold == 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "coarse_threshold must be positive",
            ));
        }
        Ok(Self {
            inner: config::DDMParams {
                leaf_threshold,
                overlap_knn,
                coarse_reduction_factor,
                coarse_threshold,
            },
        })
    }
}

#[pyclass(eq, eq_int)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FmmCompressionType {
    #[pyo3(name = "None_")]
    None,
    SVD,
    ACA,
}

impl From<FmmCompressionType> for config::FmmCompressionType {
    fn from(s: FmmCompressionType) -> config::FmmCompressionType {
        match s {
            FmmCompressionType::None => config::FmmCompressionType::None,
            FmmCompressionType::SVD => config::FmmCompressionType::SVD,
            FmmCompressionType::ACA => config::FmmCompressionType::ACA,
        }
    }
}

/// Maximum number of points per cell before it is subdivided.
/// For fitting, Auto uses max(256, the largest power of two <= interpolation_order^dimensions).
/// For evaluation, Auto uses 256. Fixed(n) uses the provided positive limit for both.
#[pyclass]
#[derive(Clone)]
pub struct FmmParams {
    inner: config::FmmParams,
}
#[pymethods]
impl FmmParams {
    #[new]
    #[pyo3(signature=(accuracy, max_points_per_cell, compression_type, eval_chunk_size))]
    fn new(
        accuracy: Option<f64>,
        max_points_per_cell: SizePolicy,
        compression_type: FmmCompressionType,
        eval_chunk_size: usize,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: config::FmmParams {
                accuracy,
                max_points_per_cell: max_points_per_cell.inner,
                compression_type: compression_type.into(),
                eval_chunk_size,
            },
        })
    }
}

#[pyclass]
pub struct ProgressEvent;

#[pyclass]
pub struct SolverIteration {
    #[pyo3(get)]
    pub iter: usize,
    #[pyo3(get)]
    pub residual: f64,
    #[pyo3(get)]
    pub progress: f64,
}

#[pyclass]
pub struct SurfacingProgress {
    #[pyo3(get)]
    pub isovalue: f64,
    #[pyo3(get)]
    pub stage: String,
    #[pyo3(get)]
    pub progress: f64,
}

#[pyclass]
pub struct DuplicatesRemoved {
    #[pyo3(get)]
    pub num_duplicates: usize,
}

#[pyclass]
pub struct Message {
    #[pyo3(get)]
    pub message: String,
}

fn map_msg_to_py(py: Python<'_>, msg: ferreus_rbf::progress::ProgressMsg) -> Py<PyAny> {
    match msg {
        ferreus_rbf::progress::ProgressMsg::SolverIteration {
            iter,
            residual,
            progress,
        } => Py::new(
            py,
            SolverIteration {
                iter,
                residual,
                progress,
            },
        )
        .expect("alloc SolverIteration")
        .into(),
        ferreus_rbf::progress::ProgressMsg::SurfacingProgress {
            isovalue,
            stage,
            progress,
        } => Py::new(
            py,
            SurfacingProgress {
                isovalue,
                stage,
                progress,
            },
        )
        .expect("alloc SurfacingProgress")
        .into(),
        ferreus_rbf::progress::ProgressMsg::DuplicatesRemoved { num_duplicates } => {
            Py::new(py, DuplicatesRemoved { num_duplicates })
                .expect("alloc DuplicatesRemoved")
                .into()
        }
        ferreus_rbf::progress::ProgressMsg::Message { message } => Py::new(py, Message { message })
            .expect("alloc Message")
            .into(),
    }
}

#[derive(Debug)]
struct PyProgressSink {
    callback: Option<Py<PyAny>>,
}

impl ferreus_rbf::progress::ProgressSink for PyProgressSink {
    fn emit(&self, msg: ferreus_rbf::progress::ProgressMsg) {
        if let Some(cb) = self.callback.as_ref() {
            Python::attach(|py| {
                let obj = map_msg_to_py(py, msg);
                if let Err(e) = cb.call1(py, (obj,)) {
                    e.print(py); // don’t crash on callback exceptions
                }
            });
        }
    }
}

#[pyclass]
pub struct Progress {
    sink: Arc<dyn ferreus_rbf::progress::ProgressSink>,
}

#[pymethods]
impl Progress {
    /// Create a synchronous progress sink.
    #[new]
    #[pyo3(signature=(callback=None))]
    fn new(callback: Option<Py<PyAny>>) -> PyResult<Self> {
        let sink: Arc<dyn ferreus_rbf::progress::ProgressSink> =
            Arc::new(PyProgressSink { callback });
        Ok(Self { sink })
    }
}

impl Progress {
    pub fn __clone_sink__(&self) -> Arc<dyn ferreus_rbf::progress::ProgressSink> {
        self.sink.clone()
    }
}

#[pyclass(eq, eq_int)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RBFKernelType {
    Linear,
    ThinPlateSpline,
    Cubic,
    Spheroidal,
    WendlandsC2,
    Spherical,
    Exponential,
    Gaussian,
    Cubic2,
    InverseMultiquadratic,
}

impl From<RBFKernelType> for interpolant_config::RBFKernelType {
    fn from(v: RBFKernelType) -> Self {
        match v {
            RBFKernelType::Linear => interpolant_config::RBFKernelType::Linear,
            RBFKernelType::ThinPlateSpline => interpolant_config::RBFKernelType::ThinPlateSpline,
            RBFKernelType::Cubic => interpolant_config::RBFKernelType::Cubic,
            RBFKernelType::Spheroidal => interpolant_config::RBFKernelType::Spheroidal,
            RBFKernelType::WendlandsC2 => interpolant_config::RBFKernelType::WendlandsC2,
            RBFKernelType::Spherical => interpolant_config::RBFKernelType::Spherical,
            RBFKernelType::Exponential => interpolant_config::RBFKernelType::Exponential,
            RBFKernelType::Gaussian => interpolant_config::RBFKernelType::Gaussian,
            RBFKernelType::Cubic2 => interpolant_config::RBFKernelType::Cubic2,
            RBFKernelType::InverseMultiquadratic => {
                interpolant_config::RBFKernelType::InverseMultiquadratic
            }
        }
    }
}

#[pyclass(eq, eq_int)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Drift {
    #[pyo3(name = "None_")]
    None = 0,
    Constant = 1,
    Linear = 2,
    Quadratic = 3,
}

impl From<Drift> for ferreus_rbf::interpolant_config::Drift {
    fn from(d: Drift) -> Self {
        match d {
            Drift::None => ferreus_rbf::interpolant_config::Drift::None,
            Drift::Constant => ferreus_rbf::interpolant_config::Drift::Constant,
            Drift::Linear => ferreus_rbf::interpolant_config::Drift::Linear,
            Drift::Quadratic => ferreus_rbf::interpolant_config::Drift::Quadratic,
        }
    }
}

#[pyclass(eq, eq_int)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpheroidalOrder {
    Three = 3,
    Five = 5,
    Seven = 7,
    Nine = 9,
}

#[pyclass]
#[derive(Debug, Clone, Copy)]
pub struct InterpolantSettings {
    inner: ferreus_rbf::interpolant_config::InterpolantSettings,
}

#[pymethods]
impl InterpolantSettings {
    #[new]
    #[pyo3(signature=(
        kernel_type,
        *,
        drift = None,
        nugget = None,
        spheroidal_order = None,
        base_range = None,
        total_sill = None,
        fitting_accuracy = None,
    ))]
    fn new(
        kernel_type: RBFKernelType,
        drift: Option<Drift>,
        nugget: Option<f64>,
        spheroidal_order: Option<SpheroidalOrder>,
        base_range: Option<f64>,
        total_sill: Option<f64>,
        fitting_accuracy: Option<FittingAccuracy>,
    ) -> PyResult<Self> {
        let inner = ferreus_rbf::interpolant_config::InterpolantSettings {
            kernel_type: kernel_type.into(),
            spheroidal_order: match spheroidal_order.is_some() {
                true => match spheroidal_order.unwrap() {
                    SpheroidalOrder::Three => {
                        ferreus_rbf::interpolant_config::SpheroidalOrder::Three
                    }
                    SpheroidalOrder::Five => ferreus_rbf::interpolant_config::SpheroidalOrder::Five,
                    SpheroidalOrder::Seven => {
                        ferreus_rbf::interpolant_config::SpheroidalOrder::Seven
                    }
                    SpheroidalOrder::Nine => ferreus_rbf::interpolant_config::SpheroidalOrder::Nine,
                },
                false => ferreus_rbf::interpolant_config::SpheroidalOrder::Three,
            },
            drift: {
                match drift.is_some() {
                    true => drift.unwrap().into(),
                    false => ferreus_rbf::interpolant_config::get_min_drift(kernel_type.into()),
                }
            },
            nugget: nugget.unwrap_or(0.0),
            base_range: base_range.unwrap_or(1.0),
            total_sill: total_sill.unwrap_or(1.0),
            basis_size: 0,
            polynomial_degree: -1,
            fitting_accuracy: {
                match fitting_accuracy.is_some() {
                    true => fitting_accuracy.unwrap().inner,
                    false => FittingAccuracy::default().inner,
                }
            },
        };
        inner.validate().map_err(PyValueError::new_err)?;

        Ok(Self { inner })
    }
}

#[pyclass(eq, eq_int)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FittingAccuracyType {
    Relative,
    Absolute,
}

impl From<FittingAccuracyType> for interpolant_config::FittingAccuracyType {
    fn from(f: FittingAccuracyType) -> Self {
        match f {
            FittingAccuracyType::Relative => interpolant_config::FittingAccuracyType::Relative,
            FittingAccuracyType::Absolute => interpolant_config::FittingAccuracyType::Absolute,
        }
    }
}

#[pyclass]
#[derive(Debug, Clone, Copy)]
pub struct FittingAccuracy {
    inner: interpolant_config::FittingAccuracy,
}

impl Default for FittingAccuracy {
    fn default() -> Self {
        Self {
            inner: interpolant_config::FittingAccuracy::default(),
        }
    }
}

#[pymethods]
impl FittingAccuracy {
    #[new]
    #[pyo3(signature=(tolerance, tolerance_type))]
    fn new(tolerance: f64, tolerance_type: FittingAccuracyType) -> PyResult<Self> {
        Ok(Self {
            inner: interpolant_config::FittingAccuracy {
                tolerance,
                tolerance_type: tolerance_type.into(),
            },
        })
    }
}

#[pyclass]
#[derive(Debug, Clone)]
pub struct Params {
    inner: config::Params,
}

#[pymethods]
impl Params {
    #[new]
    #[pyo3(signature=(
        kernel_type,
        *,
        solver_type = None,
        ddm_params = None,
        fmm_params = None,
        naive_solve_threshold = None,
        direct_eval_threshold = None,
        direct_eval_batch_size = None,
        test_unique = None,
    ))]
    fn new(
        kernel_type: RBFKernelType,
        solver_type: Option<Solvers>,
        ddm_params: Option<DDMParams>,
        fmm_params: Option<FmmParams>,
        naive_solve_threshold: Option<usize>,
        direct_eval_threshold: Option<usize>,
        direct_eval_batch_size: Option<usize>,
        test_unique: Option<bool>,
    ) -> Self {
        let defaults = config::Params::builder(kernel_type.into()).build();
        Self {
            inner: config::Params {
                solver_type: solver_type.unwrap_or(Solvers::FGMRES).into(),
                ddm_params: {
                    match ddm_params.is_some() {
                        true => ddm_params.unwrap().inner,
                        false => config::DDMParams::default(),
                    }
                },
                fmm_params: {
                    match fmm_params.is_some() {
                        true => fmm_params.unwrap().inner,
                        false => config::FmmParams::new_defaults(kernel_type.into()),
                    }
                },
                naive_solve_threshold: naive_solve_threshold.unwrap_or(1500),
                direct_eval_threshold: direct_eval_threshold
                    .unwrap_or(defaults.direct_eval_threshold),
                direct_eval_batch_size: direct_eval_batch_size
                    .unwrap_or(defaults.direct_eval_batch_size),
                test_unique: test_unique.unwrap_or(true),
            },
        }
    }
}

#[pyclass]
#[derive(Clone, Copy)]
pub struct GlobalTrend {
    inner: ferreus_rbf::GlobalTrend,
}
#[pymethods]
impl GlobalTrend {
    #[classmethod]
    pub fn one(_cls: &Bound<PyType>, major_ratio: f64) -> PyResult<Self> {
        Ok(Self {
            inner: ferreus_rbf::GlobalTrend::One { major_ratio },
        })
    }
    #[classmethod]
    pub fn two(
        _cls: &Bound<PyType>,
        rotation_angle: f64,
        major_ratio: f64,
        minor_ratio: f64,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: ferreus_rbf::GlobalTrend::Two {
                rotation_angle,
                major_ratio,
                minor_ratio,
            },
        })
    }
    #[classmethod]
    #[allow(clippy::too_many_arguments)]
    pub fn three(
        _cls: &Bound<PyType>,
        dip: f64,
        dip_direction: f64,
        pitch: f64,
        major_ratio: f64,
        semi_major_ratio: f64,
        minor_ratio: f64,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: ferreus_rbf::GlobalTrend::Three {
                dip,
                dip_direction,
                pitch,
                major_ratio,
                semi_major_ratio,
                minor_ratio,
            },
        })
    }
}
impl From<GlobalTrend> for ferreus_rbf::GlobalTrend {
    fn from(pygt: GlobalTrend) -> Self {
        pygt.inner
    }
}
impl From<&GlobalTrend> for ferreus_rbf::GlobalTrend {
    fn from(pygt: &GlobalTrend) -> Self {
        pygt.inner.clone()
    }
}

#[pyclass]
#[derive(Clone)]
pub struct Coefficients {
    point_coefficients: Mat<f64>,
    poly_coefficients: Option<Mat<f64>>,
    gradient_coefficients: Option<Mat<f64>>,
}

#[pymethods]
impl Coefficients {
    #[getter]
    fn point_coefficients<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        mat_to_numpy(&self.point_coefficients, py)
    }

    #[getter]
    fn poly_coefficients<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        self.poly_coefficients
            .as_ref()
            .map(|poly| mat_to_numpy(poly, py))
    }

    #[getter]
    fn gradient_coefficients<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f64>>> {
        self.gradient_coefficients
            .as_ref()
            .map(|gradient| mat_to_numpy(gradient, py))
    }
}

#[pyclass]
pub struct RBFInterpolator {
    inner: ferreus_rbf::RBFInterpolator,
}

#[pymethods]
impl RBFInterpolator {
    #[new]
    #[pyo3(signature = (
        points,
        values,
        interpolant_settings,
        *,
        params = None,
        global_trend = None,
        gradient_points = None,
        gradients = None,
        progress_callback = None,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        points: PyReadonlyArray2<'_, f64>,
        values: Py<PyAny>,
        interpolant_settings: InterpolantSettings,
        params: Option<Params>,
        global_trend: Option<PyRef<GlobalTrend>>,
        gradient_points: Option<PyReadonlyArray2<'_, f64>>,
        gradients: Option<PyReadonlyArray2<'_, f64>>,
        progress_callback: Option<Py<Progress>>,
    ) -> PyResult<Self> {
        let points: Mat<f64> = points.into_faer().to_owned();
        let points_shape = points.shape();
        let values = numpy_to_value_matrix(py, &values, "values")?;

        if gradient_points.is_some() || gradients.is_some() {
            if !matches!(
                interpolant_settings.inner.kernel_type,
                interpolant_config::RBFKernelType::Cubic
            ) {
                return Err(PyValueError::new_err(
                    "gradient_points are only supported with the cubic kernel",
                ));
            }
            if values.ncols() != 1 {
                return Err(PyValueError::new_err(
                    "gradient_points are only supported with a single value column",
                ));
            }
        }

        let rbfib =
            ferreus_rbf::RBFInterpolator::builder(points, values, interpolant_settings.inner);

        let rbfib = match params.is_some() {
            true => rbfib.params(params.unwrap().inner),
            false => rbfib,
        };

        let rbfib = match global_trend.is_some() {
            true => rbfib.global_trend(global_trend.unwrap().inner),
            false => rbfib,
        };

        let rbfib = match (gradient_points, gradients) {
            (Some(gradient_points), Some(gradients)) => {
                let gradient_points: Mat<f64> = gradient_points.into_faer().to_owned();
                let gradients: Mat<f64> = gradients.into_faer().to_owned();
                if gradient_points.ncols() != points_shape.1
                    || gradient_points.shape() != gradients.shape()
                {
                    return Err(PyValueError::new_err(
                        "gradient_points and gradients must both have shape (M, D)",
                    ));
                }
                rbfib.gradient_points(gradient_points, gradients)
            }
            (None, None) => rbfib,
            _ => {
                return Err(PyValueError::new_err(
                    "gradient_points and gradients must be given together",
                ));
            }
        };

        let rbfib = match progress_callback.is_some() {
            true => {
                let sink_arc =
                    Python::attach(|py| progress_callback.unwrap().borrow(py).__clone_sink__());
                rbfib.progress_callback(sink_arc)
            }
            false => rbfib,
        };

        let inner = py.detach(|| rbfib.build());

        Ok(Self { inner })
    }

    /// Evaluates the interpolator at the given target points.
    #[pyo3(signature = (targets))]
    fn evaluate<'py>(&self, py: Python<'py>, targets: PyReadonlyArray2<'_, f64>) -> Py<PyAny> {
        let target_mat = targets.into_faer();

        // Run the heavy work without the GIL
        let result: Mat<f64> = py.detach(|| self.inner.evaluate(target_mat));

        // Convert after we’ve got the GIL again
        mat_to_numpy_scalar_or_matrix(&result, py)
    }

    /// Evaluates the interpolator and gradients at the given target points.
    #[pyo3(signature = (targets))]
    fn evaluate_with_gradients<'py>(
        &self,
        py: Python<'py>,
        targets: PyReadonlyArray2<'_, f64>,
    ) -> (Py<PyAny>, Bound<'py, PyArray2<f64>>) {
        let target_mat = targets.into_faer();

        // Run the heavy work without the GIL
        let (vals, grads) = py.detach(|| self.inner.evaluate_with_gradients(target_mat));

        // Convert after we’ve got the GIL again
        (
            mat_to_numpy_scalar_or_matrix(&vals, py),
            mat_to_numpy(&grads, py),
        )
    }

    /// Evaluates the interpolator at the source points.
    #[pyo3(signature = (*, add_nugget=false))]
    fn evaluate_at_source<'py>(&self, py: Python<'py>, add_nugget: bool) -> Py<PyAny> {
        // Run the heavy work without the GIL
        let result: Mat<f64> = py.detach(|| self.inner.evaluate_at_source(add_nugget));

        // Convert after we’ve got the GIL again
        mat_to_numpy_scalar_or_matrix(&result, py)
    }

    /// Builds the internal evaluator using an optional list of extents.
    #[pyo3(signature = (extents=None))]
    fn build_evaluator<'py>(
        &mut self,
        py: Python<'py>,
        extents: Option<PyReadonlyArray1<'py, f64>>,
    ) {
        let extents_vec = extents.map(|e| e.to_vec().unwrap());
        py.detach(|| {
            self.inner.build_evaluator(extents_vec);
        });
    }

    /// Evaluates the interpolator at the given target points using the pre-built evaluator.
    fn evaluate_targets<'py>(
        &mut self,
        py: Python<'py>,
        targets: PyReadonlyArray2<'_, f64>,
    ) -> Py<PyAny> {
        let target_mat = targets.into_faer();
        let result: Mat<f64> = py.detach(|| self.inner.evaluate_targets(target_mat));
        mat_to_numpy_scalar_or_matrix(&result, py)
    }

    /// Evaluates the interpolator at the given target points using the pre-built evaluator.
    fn evaluate_targets_with_gradients<'py>(
        &mut self,
        py: Python<'py>,
        targets: PyReadonlyArray2<'_, f64>,
    ) -> (Py<PyAny>, Bound<'py, PyArray2<f64>>) {
        let target_mat = targets.into_faer();
        let (vals, grads) = py.detach(|| self.inner.evaluate_targets_with_gradients(target_mat));

        // Convert after we’ve got the GIL again
        (
            mat_to_numpy_scalar_or_matrix(&vals, py),
            mat_to_numpy(&grads, py),
        )
    }

    /// Build reusable coefficients with target-aware refinement for a grid.
    fn build_grid_evaluator(
        &mut self,
        py: Python<'_>,
        extents: Vec<f64>,
        spacing: Vec<f64>,
    ) -> PyResult<()> {
        py.detach(|| self.inner.build_grid_evaluator(&extents, &spacing))
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))
    }

    /// Evaluate a dense world grid; outputs have spatial shape and optional RHS axis.
    fn evaluate_grid(
        &self,
        py: Python<'_>,
        extents: Vec<f64>,
        spacing: Vec<f64>,
    ) -> PyResult<Py<PyAny>> {
        let definition = ferreus_rbf::TargetGrid::from_spacing(&extents, &spacing)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        let values = py
            .detach(|| self.inner.evaluate_grid(&extents, &spacing))
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        grid_values_to_numpy(py, &values, definition.shape())
    }

    /// Evaluate a dense world grid; outputs have spatial shape and optional RHS axis.
    fn evaluate_grid_with_gradients(
        &self,
        py: Python<'_>,
        extents: Vec<f64>,
        spacing: Vec<f64>,
    ) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let definition = ferreus_rbf::TargetGrid::from_spacing(&extents, &spacing)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        let (values, gradients) = py
            .detach(|| self.inner.evaluate_grid_with_gradients(&extents, &spacing))
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        Ok((
            grid_values_to_numpy(py, &values, definition.shape())?,
            grid_gradients_to_numpy(py, &gradients, definition.shape(), values.ncols())?,
        ))
    }

    /// Evaluate a dense world grid; outputs have spatial shape and optional RHS axis.
    fn evaluate_grid_targets(
        &mut self,
        py: Python<'_>,
        extents: Vec<f64>,
        spacing: Vec<f64>,
    ) -> PyResult<Py<PyAny>> {
        let definition = ferreus_rbf::TargetGrid::from_spacing(&extents, &spacing)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        let values = py
            .detach(|| self.inner.evaluate_grid_targets(&extents, &spacing))
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        grid_values_to_numpy(py, &values, definition.shape())
    }

    /// Evaluate a dense world grid; outputs have spatial shape and optional RHS axis.
    fn evaluate_grid_targets_with_gradients(
        &mut self,
        py: Python<'_>,
        extents: Vec<f64>,
        spacing: Vec<f64>,
    ) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let definition = ferreus_rbf::TargetGrid::from_spacing(&extents, &spacing)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        let (values, gradients) = py
            .detach(|| {
                self.inner
                    .evaluate_grid_targets_with_gradients(&extents, &spacing)
            })
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        Ok((
            grid_values_to_numpy(py, &values, definition.shape())?,
            grid_gradients_to_numpy(py, &gradients, definition.shape(), values.ncols())?,
        ))
    }

    #[pyo3(signature = (extents, resolution, isovalue, boundary_closure=None, refinement_passes=None))]
    fn build_isosurface<'py>(
        &mut self,
        py: Python<'py>,
        extents: PyReadonlyArray1<'py, f64>,
        resolution: f64,
        isovalue: f64,
        boundary_closure: Option<BoundaryClosure>,
        refinement_passes: Option<usize>,
    ) -> PyResult<Py<Mesh>> {
        let extents_vec = extents.as_slice()?.to_vec();
        let boundary_closure = boundary_closure
            .map(RbfBoundaryClosure::from)
            .unwrap_or(RbfBoundaryClosure::None);

        let mesh = py.detach(|| {
            let mut builder = self
                .inner
                .isosurface_builder(&extents_vec, resolution)
                .boundary_closure(boundary_closure);
            if let Some(refinement_passes) = refinement_passes {
                builder = builder.refinement_passes(refinement_passes);
            }
            builder.build(isovalue)
        });

        Py::new(py, Mesh::from(mesh))
    }

    #[pyo3(signature = (extents, resolution, isovalues, boundary_closure=None, refinement_passes=None))]
    fn build_isosurfaces<'py>(
        &mut self,
        py: Python<'py>,
        extents: PyReadonlyArray1<'py, f64>,
        resolution: f64,
        isovalues: Vec<f64>,
        boundary_closure: Option<BoundaryClosure>,
        refinement_passes: Option<usize>,
    ) -> PyResult<Bound<'py, PyList>> {
        let extents_vec = extents.as_slice()?.to_vec();
        let boundary_closure = boundary_closure
            .map(RbfBoundaryClosure::from)
            .unwrap_or(RbfBoundaryClosure::None);

        // Heavy compute without GIL
        let meshes = py.detach(|| {
            let mut builder = self
                .inner
                .isosurface_builder(&extents_vec, resolution)
                .boundary_closure(boundary_closure);
            if let Some(refinement_passes) = refinement_passes {
                builder = builder.refinement_passes(refinement_passes);
            }
            builder.build_many(&isovalues)
        });

        // Convert once we’re back with the GIL
        let meshes: Vec<_> = meshes
            .into_iter()
            .map(|mesh| Py::new(py, Mesh::from(mesh)))
            .collect::<PyResult<_>>()?;
        PyList::new(py, meshes)
    }

    /// Save this interpolator to a JSON file.
    #[pyo3(signature = (path))]
    fn save_model(&self, path: &str) -> PyResult<()> {
        self.inner.save_model(path).map_err(model_error_to_py)?;
        Ok(())
    }

    /// Load a model saved by `save_model`, validating format & version.
    #[staticmethod]
    #[pyo3(signature = (path, progress_callback=None))]
    fn load_model(
        py: Python<'_>,
        path: &str,
        progress_callback: Option<Py<Progress>>,
    ) -> PyResult<Self> {
        let sink_arc = match progress_callback.is_some() {
            true => Some(progress_callback.unwrap().borrow(py).__clone_sink__()),
            false => None,
        };
        let inner =
            ferreus_rbf::RBFInterpolator::load_model(path, sink_arc).map_err(model_error_to_py)?;

        Ok(Self { inner })
    }

    /// Access solved RBF coefficients.
    #[getter]
    fn coefficients(&self) -> Coefficients {
        Coefficients {
            point_coefficients: self.inner.coefficients.point_coefficients.clone(),
            poly_coefficients: self.inner.coefficients.poly_coefficients.clone(),
            gradient_coefficients: self.inner.coefficients.gradient_coefficients.clone(),
        }
    }

    /// Access the stored source points from the interpolator
    #[getter]
    fn source_points<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f64>> {
        let points = &self.inner.points;
        mat_to_numpy(&points, py)
    }

    /// Access the stored source values from the interpolator
    #[getter]
    fn source_values<'py>(&self, py: Python<'py>) -> Py<PyAny> {
        let values = &self.inner.point_values;
        mat_to_numpy_scalar_or_matrix(&values, py)
    }
}

fn model_error_to_py(err: ferreus_rbf::ModelIOError) -> PyErr {
    use ferreus_rbf::ModelIOError::*;
    let io_to_py = |path: &std::path::PathBuf, e: &std::io::Error, action: &str| {
        let msg = format!("{} {}: {}", action, path.display(), e);
        if let Some(code) = e.raw_os_error() {
            PyOSError::new_err((code, msg))
        } else {
            PyOSError::new_err(msg)
        }
    };

    match err {
        Create { path, source } => io_to_py(&path, &source, "creating"),
        Open { path, source } => io_to_py(&path, &source, "opening"),
        Write { path, source } => io_to_py(&path, &source, "writing"),
        Flush { path, source } => io_to_py(&path, &source, "flushing"),

        Serialize { path, source } => PyOSError::new_err(format!(
            "serializing JSON to {}: {}",
            path.display(),
            source
        )),
        Parse { path, source } => {
            PyOSError::new_err(format!("parsing JSON in {}: {}", path.display(), source))
        }

        FormatMismatch {
            path,
            found,
            expected,
        } => PyOSError::new_err(format!(
            "unsupported format {:?} (expected {:?}) in {}",
            found,
            expected,
            path.display()
        )),
        VersionMismatch {
            path,
            found,
            expected,
        } => PyOSError::new_err(format!(
            "unsupported version {} (expected {}) in {}",
            found,
            expected,
            path.display()
        )),
    }
}

#[pyfunction]
#[pyo3(signature = (
    seed_points,
    extents,
    resolution,
    isovalue,
    isosurface_fn,
    *,
    sampling_transform=None,
    gradient_fn=None,
    cluster_method=ClusterMethod::CurvatureWeighted,
    refinement_passes=None,
    boundary_closure=BoundaryClosure::None,
    progress_callback=None,
))]
pub fn build_isosurface<'py>(
    py: Python<'py>,
    seed_points: PyReadonlyArray2<'_, f64>,
    extents: PyReadonlyArray1<'py, f64>,
    resolution: f64,
    isovalue: f64,
    isosurface_fn: Py<PyAny>,
    sampling_transform: Option<PyReadonlyArray2<'_, f64>>,
    gradient_fn: Option<Py<PyAny>>,
    cluster_method: Option<ClusterMethod>,
    refinement_passes: Option<usize>,
    boundary_closure: Option<BoundaryClosure>,
    progress_callback: Option<Py<Progress>>,
) -> PyResult<Py<Mesh>> {
    let sampling_transform = read_sampling_transform(sampling_transform)?;

    let extents_slice = extents.as_slice()?;
    if extents_slice.len() != 6 {
        return Err(PyValueError::new_err(
            "extents must be length 6: [minx, miny, minz, maxx, maxy, maxz]",
        ));
    }

    let seed_points_mat = seed_points.into_faer();

    if seed_points_mat.ncols() != 3 {
        return Err(PyValueError::new_err("seed_points must have shape (N, 3)"));
    }

    let progress_sink =
        progress_callback.map(|p| p.borrow(py).__clone_sink__().into_rmt_progress());

    let mut py_surface_fn = move |targets: MatRef<f64>| -> Mat<f64> {
        Python::attach(|py| {
            let targets_owned = targets.to_owned();
            let targets_np = mat_to_numpy(&targets_owned, py);

            let result_obj: Py<PyAny> = match isosurface_fn.call1(py, (targets_np,)) {
                Ok(obj) => obj.into(),
                Err(err) => {
                    err.print(py);
                    panic!("surface_fn callback raised an exception")
                }
            };

            let result = numpy_to_matref::<f64>(py, &result_obj)
                .expect("surface_fn must return a 1D or 2D float64 numpy array")
                .to_owned();

            if result.nrows() != targets.nrows() || result.ncols() != 1 {
                panic!(
                    "surface_fn must return shape (N,) or (N, 1); got ({}, {})",
                    result.nrows(),
                    result.ncols()
                );
            }

            result
        })
    };

    let mut py_gradient_fn = gradient_fn.map(|gradient_fn| {
        move |targets: MatRef<f64>| -> (Mat<f64>, Mat<f64>) {
            Python::attach(|py| {
                let targets_np = matref_to_numpy(targets, py);

                let result_obj: Py<PyAny> = match gradient_fn.call1(py, (targets_np,)) {
                    Ok(obj) => obj.into(),
                    Err(err) => {
                        err.print(py);
                        panic!("gradient_fn callback raised an exception")
                    }
                };

                let (values_obj, gradients_obj): (Py<PyAny>, Py<PyAny>) = result_obj
                    .extract(py)
                    .expect("gradient_fn must return a tuple of (values, gradients)");

                let values = numpy_to_scalar_column(py, &values_obj, "gradient_fn values");
                let gradients = numpy_to_matref::<f64>(py, &gradients_obj)
                    .expect("gradient_fn gradients must be a 2D float64 numpy array")
                    .to_owned();

                if values.nrows() != targets.nrows() {
                    panic!(
                        "gradient_fn values must return shape (N,) or (N, 1); got {} rows for {} targets",
                        values.nrows(),
                        targets.nrows()
                    );
                }
                if gradients.nrows() != targets.nrows() || gradients.ncols() != 3 {
                    panic!(
                        "gradient_fn gradients must return shape (N, 3); got ({}, {})",
                        gradients.nrows(),
                        gradients.ncols()
                    );
                }

                (values, gradients)
            })
        }
    });

    let gradient_fn_ref = py_gradient_fn
        .as_mut()
        .map(|f| f as &mut dyn FnMut(MatRef<f64>) -> (Mat<f64>, Mat<f64>));

    let mut builder = ferreus_rbf::isosurfacing::IsosurfaceBuilder::new(
        seed_points_mat,
        extents_slice,
        resolution,
        &mut py_surface_fn,
    )
    .cluster_method(cluster_method.unwrap().into())
    .boundary_closure(boundary_closure.unwrap().into());

    if let Some(refinement_passes) = refinement_passes {
        builder = builder.refinement_passes(refinement_passes);
    }
    if let Some(transform) = sampling_transform.as_ref() {
        builder = builder.sampling_transform(transform.as_ref());
    }
    if let Some(gradient_fn) = gradient_fn_ref {
        builder = builder.gradient_fn(gradient_fn);
    }
    if let Some(sink) = progress_sink.as_deref() {
        builder = builder.progress_callback(sink);
    }

    let mesh = builder.build(isovalue);

    Py::new(py, Mesh::from(mesh))
}

#[pyfunction]
#[pyo3(signature = (
    seed_points,
    extents,
    resolution,
    isovalues,
    isosurface_fn,
    *,
    sampling_transform=None,
    gradient_fn=None,
    cluster_method=ClusterMethod::CurvatureWeighted,
    refinement_passes=None,
    boundary_closure=BoundaryClosure::None,
    progress_callback=None
))]
pub fn build_isosurfaces<'py>(
    py: Python<'py>,
    seed_points: PyReadonlyArray2<'_, f64>,
    extents: PyReadonlyArray1<'py, f64>,
    resolution: f64,
    isovalues: Vec<f64>,
    isosurface_fn: Py<PyAny>,
    sampling_transform: Option<PyReadonlyArray2<'_, f64>>,
    gradient_fn: Option<Py<PyAny>>,
    cluster_method: Option<ClusterMethod>,
    refinement_passes: Option<usize>,
    boundary_closure: Option<BoundaryClosure>,
    progress_callback: Option<Py<Progress>>,
) -> PyResult<Bound<'py, PyList>> {
    let sampling_transform = read_sampling_transform(sampling_transform)?;

    let extents_slice = extents.as_slice()?;
    if extents_slice.len() != 6 {
        return Err(PyValueError::new_err(
            "extents must be length 6: [minx, miny, minz, maxx, maxy, maxz]",
        ));
    }

    let seed_points_mat = seed_points.into_faer();

    if seed_points_mat.ncols() != 3 {
        return Err(PyValueError::new_err("seed_points must have shape (N, 3)"));
    }

    let progress_sink =
        progress_callback.map(|p| p.borrow(py).__clone_sink__().into_rmt_progress());

    let mut py_surface_fn = move |targets: MatRef<f64>| -> Mat<f64> {
        Python::attach(|py| {
            let targets_owned = targets.to_owned();
            let targets_np = mat_to_numpy(&targets_owned, py);

            let result_obj: Py<PyAny> = match isosurface_fn.call1(py, (targets_np,)) {
                Ok(obj) => obj.into(),
                Err(err) => {
                    err.print(py);
                    panic!("surface_fn callback raised an exception")
                }
            };

            let result = numpy_to_matref::<f64>(py, &result_obj)
                .expect("surface_fn must return a 1D or 2D float64 numpy array")
                .to_owned();

            if result.nrows() != targets.nrows() || result.ncols() != 1 {
                panic!(
                    "surface_fn must return shape (N,) or (N, 1); got ({}, {})",
                    result.nrows(),
                    result.ncols()
                );
            }

            result
        })
    };

    let mut py_gradient_fn = gradient_fn.map(|gradient_fn| {
        move |targets: MatRef<f64>| -> (Mat<f64>, Mat<f64>) {
            Python::attach(|py| {
                let targets_np = matref_to_numpy(targets, py);

                let result_obj: Py<PyAny> = match gradient_fn.call1(py, (targets_np,)) {
                    Ok(obj) => obj.into(),
                    Err(err) => {
                        err.print(py);
                        panic!("gradient_fn callback raised an exception")
                    }
                };

                let (values_obj, gradients_obj): (Py<PyAny>, Py<PyAny>) = result_obj
                    .extract(py)
                    .expect("gradient_fn must return a tuple of (values, gradients)");

                let values = numpy_to_scalar_column(py, &values_obj, "gradient_fn values");
                let gradients = numpy_to_matref::<f64>(py, &gradients_obj)
                    .expect("gradient_fn gradients must be a 2D float64 numpy array")
                    .to_owned();

                if values.nrows() != targets.nrows() {
                    panic!(
                        "gradient_fn values must return shape (N,) or (N, 1); got {} rows for {} targets",
                        values.nrows(),
                        targets.nrows()
                    );
                }
                if gradients.nrows() != targets.nrows() || gradients.ncols() != 3 {
                    panic!(
                        "gradient_fn gradients must return shape (N, 3); got ({}, {})",
                        gradients.nrows(),
                        gradients.ncols()
                    );
                }

                (values, gradients)
            })
        }
    });

    let gradient_fn_ref = py_gradient_fn
        .as_mut()
        .map(|f| f as &mut dyn FnMut(MatRef<f64>) -> (Mat<f64>, Mat<f64>));

    let mut builder = ferreus_rbf::isosurfacing::IsosurfaceBuilder::new(
        seed_points_mat,
        extents_slice,
        resolution,
        &mut py_surface_fn,
    )
    .cluster_method(cluster_method.unwrap().into())
    .boundary_closure(boundary_closure.unwrap().into());

    if let Some(refinement_passes) = refinement_passes {
        builder = builder.refinement_passes(refinement_passes);
    }
    if let Some(transform) = sampling_transform.as_ref() {
        builder = builder.sampling_transform(transform.as_ref());
    }
    if let Some(gradient_fn) = gradient_fn_ref {
        builder = builder.gradient_fn(gradient_fn);
    }
    if let Some(sink) = progress_sink.as_deref() {
        builder = builder.progress_callback(sink);
    }

    let meshes = builder.build_many(&isovalues);

    let meshes: Vec<_> = meshes
        .into_iter()
        .map(|mesh| Py::new(py, Mesh::from(mesh)))
        .collect::<PyResult<_>>()?;

    PyList::new(py, meshes)
}

#[pyclass]
pub struct RBFTestFunctions;

#[pymethods]
impl RBFTestFunctions {
    /// Franke's function on R^2.
    #[staticmethod]
    pub fn franke_2d<'py>(py: Python<'py>, points: PyReadonlyArray2<'_, f64>) -> Py<PyAny> {
        let mat_points = points.into_faer().to_owned();
        let values = ferreus_rbf::RBFTestFunctions::franke_2d(&mat_points);

        mat_to_numpy_scalar_or_matrix(&values, py)
    }

    #[staticmethod]
    pub fn f1_3d<'py>(py: Python<'py>, points: PyReadonlyArray2<'_, f64>) -> Py<PyAny> {
        let mat_points = points.into_faer().to_owned();
        let values = ferreus_rbf::RBFTestFunctions::f1_3d(&mat_points);

        mat_to_numpy_scalar_or_matrix(&values, py)
    }

    #[staticmethod]
    fn f2_3d<'py>(py: Python<'py>, points: PyReadonlyArray2<'_, f64>) -> Py<PyAny> {
        let mat_points = points.into_faer().to_owned();
        let values = ferreus_rbf::RBFTestFunctions::f2_3d(&mat_points);

        mat_to_numpy_scalar_or_matrix(&values, py)
    }

    #[staticmethod]
    fn f3_3d<'py>(py: Python<'py>, points: PyReadonlyArray2<'_, f64>) -> Py<PyAny> {
        let mat_points = points.into_faer().to_owned();
        let values = ferreus_rbf::RBFTestFunctions::f3_3d(&mat_points);

        mat_to_numpy_scalar_or_matrix(&values, py)
    }

    #[staticmethod]
    fn f4_3d<'py>(py: Python<'py>, points: PyReadonlyArray2<'_, f64>) -> Py<PyAny> {
        let mat_points = points.into_faer().to_owned();
        let values = ferreus_rbf::RBFTestFunctions::f4_3d(&mat_points);

        mat_to_numpy_scalar_or_matrix(&values, py)
    }

    #[staticmethod]
    fn f5_3d<'py>(py: Python<'py>, points: PyReadonlyArray2<'_, f64>) -> Py<PyAny> {
        let mat_points = points.into_faer().to_owned();
        let values = ferreus_rbf::RBFTestFunctions::f5_3d(&mat_points);

        mat_to_numpy_scalar_or_matrix(&values, py)
    }

    #[staticmethod]
    fn f6_3d<'py>(py: Python<'py>, points: PyReadonlyArray2<'_, f64>) -> Py<PyAny> {
        let mat_points = points.into_faer().to_owned();
        let values = ferreus_rbf::RBFTestFunctions::f6_3d(&mat_points);

        mat_to_numpy_scalar_or_matrix(&values, py)
    }

    #[staticmethod]
    fn f7_3d<'py>(py: Python<'py>, points: PyReadonlyArray2<'_, f64>) -> Py<PyAny> {
        let mat_points = points.into_faer().to_owned();
        let values = ferreus_rbf::RBFTestFunctions::f7_3d(&mat_points);

        mat_to_numpy_scalar_or_matrix(&values, py)
    }

    #[staticmethod]
    fn f8_3d<'py>(py: Python<'py>, points: PyReadonlyArray2<'_, f64>) -> Py<PyAny> {
        let mat_points = points.into_faer().to_owned();
        let values = ferreus_rbf::RBFTestFunctions::f8_3d(&mat_points);

        mat_to_numpy_scalar_or_matrix(&values, py)
    }
}

fn read_sampling_transform(
    sampling_transform: Option<PyReadonlyArray2<'_, f64>>,
) -> PyResult<Option<Mat<f64>>> {
    sampling_transform
        .map(|array| {
            let transform = array.into_faer();

            if transform.shape() != (3, 3) {
                return Err(PyValueError::new_err(
                    "sampling_transform must have shape (3, 3)",
                ));
            }

            if !(0..3).all(|row| (0..3).all(|col| transform[(row, col)].is_finite())) {
                return Err(PyValueError::new_err(
                    "sampling_transform must contain finite values",
                ));
            }

            let singular_values = transform
                .singular_values()
                .map_err(|_| PyValueError::new_err("sampling_transform SVD failed"))?;

            let minimum_scale = singular_values
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);

            let maximum_scale = singular_values.iter().copied().fold(0.0, f64::max);

            if !minimum_scale.is_finite()
                || !maximum_scale.is_finite()
                || minimum_scale <= maximum_scale * 1.0e-12
                || !(transform.determinant() > 0.0)
            {
                return Err(PyValueError::new_err(
                    "sampling_transform must be well conditioned \
                     and preserve orientation",
                ));
            }

            Ok(transform.to_owned())
        })
        .transpose()
}

#[pyfunction]
#[pyo3(signature = (extents, resolution, *, sampling_transform=None))]
pub fn get_evaluation_extents(
    extents: PyReadonlyArray1<'_, f64>,
    resolution: f64,
    sampling_transform: Option<PyReadonlyArray2<'_, f64>>,
) -> PyResult<Vec<f64>> {
    let extents = extents.as_slice()?;

    if extents.len() != 6 {
        return Err(PyValueError::new_err("extents must have shape (6,)"));
    }

    if !resolution.is_finite() || resolution <= 0.0 {
        return Err(PyValueError::new_err(
            "resolution must be finite and positive",
        ));
    }

    for axis in 0..3 {
        if !extents[axis].is_finite()
            || !extents[axis + 3].is_finite()
            || extents[axis] >= extents[axis + 3]
        {
            return Err(PyValueError::new_err(
                "extents must be finite and have positive lengths",
            ));
        }
    }

    let sampling_transform = read_sampling_transform(sampling_transform)?;

    Ok(ferreus_rbf::isosurfacing::get_evaluation_extents(
        extents,
        resolution,
        sampling_transform
            .as_ref()
            .map(|transform| transform.as_ref()),
    ))
}
/// Grid outputs use C order; a RHS axis is appended only for multiple fields.
fn grid_values_to_numpy(py: Python<'_>, values: &Mat<f64>, shape: &[usize]) -> PyResult<Py<PyAny>> {
    let mut output_shape = shape.to_vec();
    if values.ncols() > 1 {
        output_shape.push(values.ncols());
    }
    mat_to_numpy_scalar_or_matrix(values, py).call_method1(py, "reshape", (output_shape,))
}

fn grid_gradients_to_numpy(
    py: Python<'_>,
    gradients: &Mat<f64>,
    shape: &[usize],
    nrhs: usize,
) -> PyResult<Py<PyAny>> {
    let mut output_shape = shape.to_vec();
    if nrhs > 1 {
        output_shape.push(nrhs);
    }
    output_shape.push(shape.len());
    mat_to_numpy(gradients, py)
        .unbind()
        .call_method1(py, "reshape", (output_shape,))
}
