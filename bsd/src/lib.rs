//! Razor-thin Rust + PyO3 core for `bsd`.

pub mod belief_matching;
pub mod cavity_sp;
pub mod erasure;
pub mod reciprocal;
pub(crate) mod simd;

#[cfg(not(test))]
mod py_bindings {
    use numpy::{
        ndarray::Array2, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    };
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;

    use crate::belief_matching::BeliefMatchingEngine as CoreBeliefMatchingEngine;
    use crate::cavity_sp::{recompute_priors_slice, CavityEngine as CoreCavityEngine};
    use crate::erasure::ErasureEngine as CoreErasureEngine;
    use crate::reciprocal::{BetheJointScorer, Bridge, ReciprocalEngine};

    type Array<'py, T> = Bound<'py, PyArray1<T>>;
    type Pair<'py, T, U> = (Array<'py, T>, Array<'py, U>);
    type Triple<'py, T, U, V> = (Array<'py, T>, Array<'py, U>, Array<'py, V>);

    #[inline]
    fn u32_slice_to_py_i32<'py>(py: Python<'py>, data: &[u32]) -> Array<'py, i32> {
        // SAFETY: `u32` and `i32` have identical size and alignment, and all column indices
        // fit in non-negative `i32`. `from_slice` copies with a single memcpy.
        let as_i32 = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<i32>(), data.len()) };
        PyArray1::from_slice(py, as_i32)
    }

    #[pyclass(name = "CavityEngine")]
    pub struct PyCavityEngine {
        inner: CoreCavityEngine,
    }

    impl PyCavityEngine {
        #[inline(always)]
        fn condition_shot_slice<'py>(
            &mut self,
            py: Python<'py>,
            s: &[u8],
        ) -> PyResult<Pair<'py, i32, f64>> {
            if s.len() != self.inner.n_x() {
                return Err(PyValueError::new_err(format!(
                    "s_x length {} != n_x ({})",
                    s.len(),
                    self.inner.n_x()
                )));
            }
            let (dirty, probs) = self.inner.condition_shot(s);
            Ok((
                u32_slice_to_py_i32(py, dirty),
                PyArray1::from_slice(py, probs),
            ))
        }
    }

    #[pymethods]
    impl PyCavityEngine {
        #[new]
        #[pyo3(signature = (
            n_x,
            n_fp,
            n_z_cols,
            check_ptr,
            edge_var,
            x_weights,
            p_pure,
            p_base_z,
            bridge_fp,
            bridge_z,
            bridge_p,
            bridge_ptr,
            bridge_by_z,
            beta_cal = 1.0,
            damping = 0.5,
            iterations = 10,
            zero_iterations = 10,
            dirty_tol = 0.05
        ))]
        #[allow(clippy::too_many_arguments)]
        fn new(
            n_x: usize,
            n_fp: usize,
            n_z_cols: usize,
            check_ptr: PyReadonlyArray1<'_, i32>,
            edge_var: PyReadonlyArray1<'_, i32>,
            x_weights: PyReadonlyArray1<'_, f64>,
            p_pure: PyReadonlyArray1<'_, f64>,
            p_base_z: PyReadonlyArray1<'_, f64>,
            bridge_fp: PyReadonlyArray1<'_, i32>,
            bridge_z: PyReadonlyArray1<'_, i32>,
            bridge_p: PyReadonlyArray1<'_, f64>,
            bridge_ptr: PyReadonlyArray1<'_, i32>,
            bridge_by_z: PyReadonlyArray1<'_, i32>,
            beta_cal: f64,
            damping: f64,
            iterations: usize,
            zero_iterations: usize,
            dirty_tol: f64,
        ) -> PyResult<Self> {
            let check_ptr_v: Vec<usize> =
                check_ptr.as_slice()?.iter().map(|&v| v as usize).collect();
            let edge_var_v: Vec<u32> = edge_var.as_slice()?.iter().map(|&v| v as u32).collect();
            let bridge_fp_v: Vec<u32> = bridge_fp.as_slice()?.iter().map(|&v| v as u32).collect();
            let bridge_z_v: Vec<u32> = bridge_z.as_slice()?.iter().map(|&v| v as u32).collect();
            let bridge_ptr_v: Vec<usize> =
                bridge_ptr.as_slice()?.iter().map(|&v| v as usize).collect();
            let bridge_by_z_v: Vec<u32> =
                bridge_by_z.as_slice()?.iter().map(|&v| v as u32).collect();

            let inner = CoreCavityEngine::new(
                n_x,
                n_fp,
                n_z_cols,
                check_ptr_v,
                edge_var_v,
                x_weights.as_slice()?.to_vec(),
                p_pure.as_slice()?.to_vec(),
                p_base_z.as_slice()?.to_vec(),
                bridge_fp_v,
                bridge_z_v,
                bridge_p.as_slice()?.to_vec(),
                bridge_ptr_v,
                bridge_by_z_v,
                beta_cal,
                damping,
                iterations,
                zero_iterations,
                dirty_tol,
            )
            .map_err(PyValueError::new_err)?;
            Ok(Self { inner })
        }

        #[getter]
        fn quiet<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
            PyArray1::from_slice(py, self.inner.quiet())
        }

        #[getter]
        fn quiet_weights<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
            PyArray1::from_slice(py, self.inner.quiet_weights())
        }

        #[getter]
        fn log_c_zero<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
            PyArray1::from_slice(py, self.inner.log_c_zero())
        }

        /// Condition primary-sector priors from opposite-sector syndrome `s_x` (uint8[n_x]).
        /// Returns `(dirty_indices: int32[k], p_dyn_dirty: float64[k])`.
        fn condition_shot<'py>(
            &mut self,
            py: Python<'py>,
            s_x: &Bound<'py, PyAny>,
        ) -> PyResult<Pair<'py, i32, f64>> {
            // Fast path: 1D C-contiguous uint8 NumPy array directly under the GIL (zero BorrowMap
            // lock, zero Python wrapper overhead).
            if let Ok(arr) = s_x.cast::<PyArray1<u8>>() {
                // SAFETY: The GIL is held across `condition_shot_slice` with no Python callbacks,
                // and `s` is only read while `arr` stays alive on the caller's stack.
                if let Ok(s) = unsafe { arr.as_slice() } {
                    return self.condition_shot_slice(py, s);
                }
            }
            // Slow path: coerce non-contiguous or non-uint8 array-like via numpy.ascontiguousarray.
            let np = py.import("numpy")?;
            let uint8 = np.getattr("uint8")?;
            let contig = np.call_method1("ascontiguousarray", (s_x, uint8))?;
            let arr = contig.cast::<PyArray1<u8>>()?;
            // SAFETY: `contig` is a freshly created contiguous NumPy array owned by this frame
            // under the GIL and only read by `condition_shot_slice`.
            let s = unsafe { arr.as_slice()? };
            self.condition_shot_slice(py, s)
        }

        /// Condition and return `(p_dyn: float64[n_z_cols], dirty_indices: int32[k])`.
        fn condition_shot_full<'py>(
            &mut self,
            py: Python<'py>,
            s_x: PyReadonlyArray1<'_, u8>,
        ) -> PyResult<Pair<'py, f64, i32>> {
            let s = s_x.as_slice()?;
            if s.len() != self.inner.n_x() {
                return Err(PyValueError::new_err(format!(
                    "s_x length {} != n_x ({})",
                    s.len(),
                    self.inner.n_x()
                )));
            }
            let (p_dyn, _, dirty) = self.inner.condition_full(s, false);
            Ok((
                PyArray1::from_slice(py, p_dyn),
                u32_slice_to_py_i32(py, dirty),
            ))
        }

        /// Condition and return `(p_dyn, log_weights, dirty_indices)` with zero per-shot allocs inside Rust.
        fn condition_shot_weights<'py>(
            &mut self,
            py: Python<'py>,
            s_x: PyReadonlyArray1<'_, u8>,
        ) -> PyResult<Triple<'py, f64, f64, i32>> {
            let s = s_x.as_slice()?;
            if s.len() != self.inner.n_x() {
                return Err(PyValueError::new_err(format!(
                    "s_x length {} != n_x ({})",
                    s.len(),
                    self.inner.n_x()
                )));
            }
            let (p_dyn, log_w, dirty) = self.inner.condition_full(s, true);
            Ok((
                PyArray1::from_slice(py, p_dyn),
                PyArray1::from_slice(py, log_w),
                u32_slice_to_py_i32(py, dirty),
            ))
        }

        /// Zero-copy in-place update of a caller-owned `out_p: float64[n_z_cols]` buffer.
        /// Start with quiet priors and reuse the same output, or pass reset_full=true when switching buffers.
        /// Returns the number of dirty columns updated.
        #[pyo3(signature = (s_x, out_p, reset_full = false))]
        fn condition_into(
            &mut self,
            s_x: PyReadonlyArray1<'_, u8>,
            out_p: &Bound<'_, PyArray1<f64>>,
            reset_full: bool,
        ) -> PyResult<usize> {
            let s = s_x.as_slice()?;
            if s.len() != self.inner.n_x() {
                return Err(PyValueError::new_err("s_x length mismatch"));
            }
            let mut output = out_p
                .try_readwrite()
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            let out_slice = output.as_slice_mut()?;
            if out_slice.len() != self.inner.n_z_cols() {
                return Err(PyValueError::new_err("out_p length mismatch"));
            }
            Ok(self.inner.condition_into(s, out_slice, reset_full))
        }

        /// Dense priors for a batch of opposite-sector syndromes, one shot per row.
        fn condition_batch<'py>(
            &mut self,
            py: Python<'py>,
            shots: PyReadonlyArray2<'_, u8>,
        ) -> PyResult<Bound<'py, PyArray2<f64>>> {
            let view = shots.as_array();
            if view.ncols() != self.inner.n_x() {
                return Err(PyValueError::new_err("opposite syndrome width mismatch"));
            }
            // Snapshot under the GIL. NumPy aliases can be mutated by Python threads.
            let owned = view.as_standard_layout().into_owned();
            drop(shots);
            let output = py.detach(|| {
                let mut output = Array2::zeros((owned.nrows(), self.inner.n_z_cols()));
                for (src, mut dst) in owned.rows().into_iter().zip(output.rows_mut()) {
                    let dst = dst.as_slice_mut().unwrap();
                    dst.copy_from_slice(self.inner.quiet());
                    let (dirty, probs) = self.inner.condition_shot(src.as_slice().unwrap());
                    for (&u, &p) in dirty.iter().zip(probs) {
                        dst[u as usize] = p;
                    }
                }
                output
            });
            Ok(PyArray2::from_owned_array(py, output))
        }

        /// Run damped sum-product for `iterations` steps and return `(llr, raw_cavity)`.
        #[pyo3(signature = (s_x, iterations = None))]
        fn damped_sp<'py>(
            &mut self,
            py: Python<'py>,
            s_x: PyReadonlyArray1<'_, u8>,
            iterations: Option<usize>,
        ) -> PyResult<Pair<'py, f64, f64>> {
            let s = s_x.as_slice()?;
            if s.len() != self.inner.n_x() {
                return Err(PyValueError::new_err("s_x length mismatch"));
            }
            let iters = iterations.unwrap_or(self.inner.iterations);
            let mut llr = vec![0.0_f64; self.inner.n_fp()];
            let mut raw = vec![0.0_f64; self.inner.n_fp()];
            self.inner.damped_sp_into(s, iters, &mut llr, &mut raw);
            Ok((PyArray1::from_vec(py, llr), PyArray1::from_vec(py, raw)))
        }

        /// Export `(dirty_indices, p_dyn_dirty)` from an external opposite-sector posterior LLR vector.
        fn export_from_llr<'py>(
            &mut self,
            py: Python<'py>,
            llr: PyReadonlyArray1<'_, f64>,
        ) -> PyResult<Pair<'py, i32, f64>> {
            let l = llr.as_slice()?;
            if l.len() != self.inner.n_fp() {
                return Err(PyValueError::new_err("llr length mismatch"));
            }
            if l.iter().any(|v| v.is_nan()) {
                return Err(PyValueError::new_err("NaN posterior LLR"));
            }
            let (dirty, probs) = self.inner.export_from_llr(l);
            Ok((
                u32_slice_to_py_i32(py, dirty),
                PyArray1::from_slice(py, probs),
            ))
        }

        /// Condition primary-sector priors from `s_x` (uint8[n_x]) and uniform-erasure
        /// footprints `erased_fps` (int32[m]) in place without rebuilding the factor graph.
        fn condition_shot_erased<'py>(
            &mut self,
            py: Python<'py>,
            s_x: PyReadonlyArray1<'_, u8>,
            erased_fps: PyReadonlyArray1<'_, i32>,
        ) -> PyResult<Pair<'py, i32, f64>> {
            let s = s_x.as_slice()?;
            if s.len() != self.inner.n_x() {
                return Err(PyValueError::new_err(format!(
                    "s_x length {} != n_x ({})",
                    s.len(),
                    self.inner.n_x()
                )));
            }
            let ef_i32 = erased_fps.as_slice()?;
            // SAFETY: non-negative footprint indices fit in i32/u32 with identical layout.
            let ef_u32 = unsafe {
                std::slice::from_raw_parts(ef_i32.as_ptr().cast::<u32>(), ef_i32.len())
            };
            let (dirty, probs) = self.inner.condition_shot_erased(s, ef_u32);
            Ok((
                u32_slice_to_py_i32(py, dirty),
                PyArray1::from_slice(py, probs),
            ))
        }

        /// Condition primary-sector priors from `s_x` and `erased_fps` (marginal X-prob 0.5)
        /// and also return the exact witness cavity odds ratios `C(f)` for each footprint in
        /// `erased_fps` (for Eq. 15 four-outcome erasure marginalization).
        fn condition_shot_erased_with_cav<'py>(
            &mut self,
            py: Python<'py>,
            s_x: PyReadonlyArray1<'_, u8>,
            erased_fps: PyReadonlyArray1<'_, i32>,
        ) -> PyResult<Triple<'py, i32, f64, f64>> {
            let s = s_x.as_slice()?;
            if s.len() != self.inner.n_x() {
                return Err(PyValueError::new_err(format!(
                    "s_x length {} != n_x ({})",
                    s.len(),
                    self.inner.n_x()
                )));
            }
            let ef_i32 = erased_fps.as_slice()?;
            let ef_u32 = unsafe {
                std::slice::from_raw_parts(ef_i32.as_ptr().cast::<u32>(), ef_i32.len())
            };
            let (dirty, probs) = self.inner.condition_shot_erased(s, ef_u32);
            let d_py = u32_slice_to_py_i32(py, dirty);
            let p_py = PyArray1::from_slice(py, probs);
            let cav = self.inner.last_erased_cavity_ratios(ef_u32);
            Ok((d_py, p_py, PyArray1::from_vec(py, cav)))
        }
    }

    #[pyclass(name = "ErasureEngine")]
    pub struct PyErasureEngine {
        inner: CoreErasureEngine,
    }

    #[pymethods]
    impl PyErasureEngine {
        #[new]
        #[allow(clippy::too_many_arguments)]
        fn new(
            n_flags: usize,
            n_cols: usize,
            n_extra_gens: usize,
            x_static_col: PyReadonlyArray1<'_, i32>,
            z_static_col: PyReadonlyArray1<'_, i32>,
            x_extra_gen: PyReadonlyArray1<'_, i32>,
            z_extra_gen: PyReadonlyArray1<'_, i32>,
            base_priors: PyReadonlyArray1<'_, f64>,
        ) -> PyResult<Self> {
            let map_idx = |arr: PyReadonlyArray1<'_, i32>| -> PyResult<Vec<u32>> {
                Ok(arr.as_slice()?.iter().map(|&v| v as u32).collect())
            };
            let inner = CoreErasureEngine::new(
                n_flags,
                n_cols,
                n_extra_gens,
                map_idx(x_static_col)?,
                map_idx(z_static_col)?,
                map_idx(x_extra_gen)?,
                map_idx(z_extra_gen)?,
                base_priors.as_slice()?.to_vec(),
            )
            .map_err(PyValueError::new_err)?;
            Ok(Self { inner })
        }

        fn condition_flags<'py>(
            &mut self,
            py: Python<'py>,
            flags: PyReadonlyArray1<'_, u8>,
        ) -> PyResult<Triple<'py, i32, f64, i32>> {
            let f = flags.as_slice()?;
            if f.len() != self.inner.n_flags() {
                return Err(PyValueError::new_err("flags length mismatch"));
            }
            let (cols, priors, extra) = self.inner.condition_flags(f);
            Ok((
                PyArray1::from_iter(py, cols.iter().map(|&u| u as i32)),
                PyArray1::from_slice(py, priors),
                PyArray1::from_iter(py, extra.iter().map(|&u| u as i32)),
            ))
        }

        /// Reuse an exclusively owned buffer initialized to base priors; reset when switching buffers.
        #[pyo3(signature = (flags, out_p, reset_full = false))]
        fn condition_into<'py>(
            &mut self,
            py: Python<'py>,
            flags: PyReadonlyArray1<'_, u8>,
            out_p: &Bound<'_, PyArray1<f64>>,
            reset_full: bool,
        ) -> PyResult<Bound<'py, PyArray1<i32>>> {
            let f = flags.as_slice()?;
            if f.len() != self.inner.n_flags() {
                return Err(PyValueError::new_err("flags length mismatch"));
            }
            let mut output = out_p
                .try_readwrite()
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            let out_slice = output.as_slice_mut()?;
            if out_slice.len() != self.inner.n_cols() {
                return Err(PyValueError::new_err("out_p length mismatch"));
            }
            let extra = self.inner.condition_into(f, out_slice, reset_full);
            Ok(PyArray1::from_iter(py, extra.iter().map(|&u| u as i32)))
        }
    }

    #[pyclass(name = "ReciprocalEngine")]
    struct PyReciprocalEngine {
        inner: ReciprocalEngine,
    }

    // Backend representatives from flatnonzero are contiguous column indices.
    // The public methods also accept Python sequences and strided NumPy arrays.
    enum Candidate<'py> {
        Array(PyReadonlyArray1<'py, usize>),
        Sequence(Vec<usize>),
    }

    impl<'py> Candidate<'py> {
        fn extract(obj: &Bound<'py, PyAny>) -> PyResult<Self> {
            if let Ok(array) = obj.cast::<PyArray1<usize>>() {
                let array = array.try_readonly()?;
                if array.as_slice().is_ok() {
                    return Ok(Self::Array(array));
                }
                return Ok(Self::Sequence(array.as_array().iter().copied().collect()));
            }
            Ok(Self::Sequence(obj.extract()?))
        }

        fn as_slice(&self) -> PyResult<&[usize]> {
            match self {
                Self::Array(array) => Ok(array.as_slice()?),
                Self::Sequence(indices) => Ok(indices),
            }
        }
    }

    #[pymethods]
    impl PyReciprocalEngine {
        #[new]
        #[pyo3(signature = (x_rows, z_rows, pure_x, pure_z, bridges, beta_cal=1.0, z_iters=3, x_iters=5))]
        #[allow(clippy::too_many_arguments)]
        fn new(
            x_rows: Vec<Vec<usize>>,
            z_rows: Vec<Vec<usize>>,
            pure_x: Vec<f64>,
            pure_z: Vec<f64>,
            bridges: Vec<Bridge>,
            beta_cal: f64,
            z_iters: usize,
            x_iters: usize,
        ) -> PyResult<Self> {
            Ok(Self {
                inner: ReciprocalEngine::new(
                    &x_rows, &z_rows, &pure_x, &pure_z, &bridges, beta_cal, z_iters, x_iters,
                )
                .map_err(PyValueError::new_err)?,
            })
        }

        fn propose<'py>(
            &mut self,
            py: Python<'py>,
            sx: PyReadonlyArray1<'_, u8>,
            sz: PyReadonlyArray1<'_, u8>,
            unary: PyReadonlyArray1<'_, f64>,
        ) -> PyResult<Array<'py, f64>> {
            let out = self
                .inner
                .propose(sx.as_slice()?, sz.as_slice()?, unary.as_slice()?)
                .map_err(PyValueError::new_err)?;
            Ok(PyArray1::from_slice(py, out))
        }

        fn propose_turbo<'py>(
            &mut self,
            py: Python<'py>,
            sx: PyReadonlyArray1<'_, u8>,
            sz: PyReadonlyArray1<'_, u8>,
            unary: PyReadonlyArray1<'_, f64>,
        ) -> PyResult<Array<'py, f64>> {
            let out = self
                .inner
                .propose_turbo(sx.as_slice()?, sz.as_slice()?, unary.as_slice()?)
                .map_err(PyValueError::new_err)?;
            Ok(PyArray1::from_slice(py, out))
        }

        fn eligible(
            &self,
            sz: PyReadonlyArray1<'_, u8>,
            unary: PyReadonlyArray1<'_, f64>,
            candidate: &Bound<'_, PyAny>,
            gate: f64,
        ) -> PyResult<bool> {
            self.inner
                .eligible(
                    sz.as_slice()?,
                    unary.as_slice()?,
                    Candidate::extract(candidate)?.as_slice()?,
                    gate,
                )
                .map_err(PyValueError::new_err)
        }

        fn propose_if_eligible<'py>(
            &mut self,
            py: Python<'py>,
            sx: PyReadonlyArray1<'_, u8>,
            sz: PyReadonlyArray1<'_, u8>,
            unary: PyReadonlyArray1<'_, f64>,
            candidate: &Bound<'_, PyAny>,
            gate: f64,
        ) -> PyResult<Option<Array<'py, f64>>> {
            let out = self
                .inner
                .propose_if_eligible(
                    sx.as_slice()?,
                    sz.as_slice()?,
                    unary.as_slice()?,
                    Candidate::extract(candidate)?.as_slice()?,
                    gate,
                )
                .map_err(PyValueError::new_err)?;
            Ok(out.map(|p| PyArray1::from_slice(py, p)))
        }
    }

    #[pyclass(name = "BetheJointScorer")]
    struct PyBetheJointScorer {
        inner: BetheJointScorer,
    }

    #[pymethods]
    impl PyBetheJointScorer {
        #[new]
        fn new(
            x_rows: Vec<Vec<usize>>,
            pure_x: Vec<f64>,
            pure_z: Vec<f64>,
            bridges: Vec<Bridge>,
        ) -> PyResult<Self> {
            Ok(Self {
                inner: BetheJointScorer::new(&x_rows, &pure_x, &pure_z, &bridges)
                    .map_err(PyValueError::new_err)?,
            })
        }

        fn score_candidates(
            &mut self,
            sx: PyReadonlyArray1<'_, u8>,
            candidate_0: &Bound<'_, PyAny>,
            candidate_1: &Bound<'_, PyAny>,
        ) -> PyResult<(f64, f64)> {
            self.inner
                .score_candidates(
                    sx.as_slice()?,
                    Candidate::extract(candidate_0)?.as_slice()?,
                    Candidate::extract(candidate_1)?.as_slice()?,
                )
                .map_err(PyValueError::new_err)
        }

        #[pyo3(signature = (sx, candidate_0, candidate_1, iters = 15, beta = 1.0))]
        fn score_pair_fast(
            &mut self,
            sx: PyReadonlyArray1<'_, u8>,
            candidate_0: &Bound<'_, PyAny>,
            candidate_1: &Bound<'_, PyAny>,
            iters: usize,
            beta: f64,
        ) -> PyResult<(f64, usize, usize)> {
            self.inner
                .score_pair_fast(
                    sx.as_slice()?,
                    Candidate::extract(candidate_0)?.as_slice()?,
                    Candidate::extract(candidate_1)?.as_slice()?,
                    iters,
                    beta,
                )
                .map_err(PyValueError::new_err)
        }
    }

    #[pyfunction]
    fn recompute_priors<'py>(
        py: Python<'py>,
        dirty: PyReadonlyArray1<'_, i32>,
        p_base_z: PyReadonlyArray1<'_, f64>,
        bridge_ptr: PyReadonlyArray1<'_, i32>,
        bridge_by_z: PyReadonlyArray1<'_, i32>,
        bridge_probs: PyReadonlyArray1<'_, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let d: Vec<u32> = dirty.as_slice()?.iter().map(|&v| v as u32).collect();
        let bp: Vec<usize> = bridge_ptr.as_slice()?.iter().map(|&v| v as usize).collect();
        let bz: Vec<u32> = bridge_by_z.as_slice()?.iter().map(|&v| v as u32).collect();
        let base = p_base_z.as_slice()?;
        let probs = bridge_probs.as_slice()?;
        if bp.len() != base.len() + 1
            || bp[0] != 0
            || !bp.is_sorted()
            || bp[base.len()] != bz.len()
            || bz.iter().any(|&j| j as usize >= probs.len())
            || d.iter().any(|&u| u as usize >= base.len())
            || !base.iter().chain(probs).all(|p| (0.0..=1.0).contains(p))
        {
            return Err(PyValueError::new_err("invalid prior table or column index"));
        }
        let mut out = vec![0.0_f64; d.len()];
        recompute_priors_slice(&d, base, &bp, &bz, probs, &mut out);
        Ok(PyArray1::from_vec(py, out))
    }

    /// Fast ratio-domain parallel product-sum BP engine for in-place BeliefMatching.
    #[pyclass(name = "BeliefMatchingEngine")]
    pub struct PyBeliefMatchingEngine {
        inner: CoreBeliefMatchingEngine,
    }

    #[pymethods]
    impl PyBeliefMatchingEngine {
        #[new]
        #[allow(clippy::too_many_arguments)]
        #[pyo3(signature = (
            n_checks, n_vars, n_edges_pm, n_obs,
            check_ptr, check_var, priors, var_obs_mask,
            h2e_ptr, h2e_var, max_iter=20
        ))]
        fn new(
            n_checks: usize,
            n_vars: usize,
            n_edges_pm: usize,
            n_obs: usize,
            check_ptr: PyReadonlyArray1<'_, i32>,
            check_var: PyReadonlyArray1<'_, i32>,
            priors: PyReadonlyArray1<'_, f64>,
            var_obs_mask: PyReadonlyArray1<'_, u64>,
            h2e_ptr: PyReadonlyArray1<'_, i32>,
            h2e_var: PyReadonlyArray1<'_, i32>,
            max_iter: usize,
        ) -> PyResult<Self> {
            let inner = CoreBeliefMatchingEngine::new(
                n_checks,
                n_vars,
                n_edges_pm,
                n_obs,
                check_ptr.as_slice()?.iter().map(|&v| v as usize).collect(),
                check_var.as_slice()?.iter().map(|&v| v as u32).collect(),
                priors.as_slice()?.to_vec(),
                var_obs_mask.as_slice()?.to_vec(),
                h2e_ptr.as_slice()?.iter().map(|&v| v as usize).collect(),
                h2e_var.as_slice()?.iter().map(|&v| v as u32).collect(),
                max_iter,
            )
            .map_err(PyValueError::new_err)?;
            Ok(Self { inner })
        }

        /// Run parallel product-sum BP on `syndrome`, writing `-ln(p_e)` into `out_weights` if non-converged.
        /// Returns `(converged, obs_mask, iters_used)`.
        fn decode_bp_into(
            &mut self,
            syndrome: PyReadonlyArray1<'_, u8>,
            out_weights: &Bound<'_, PyArray1<f64>>,
        ) -> PyResult<(bool, u64, usize)> {
            let s = syndrome.as_slice()?;
            if s.len() != self.inner.n_checks {
                return Err(PyValueError::new_err("syndrome length mismatch"));
            }
            let mut w_out = out_weights
                .try_readwrite()
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            let w_slice = w_out.as_slice_mut()?;
            if w_slice.len() != self.inner.n_edges_pm {
                return Err(PyValueError::new_err("out_weights length mismatch"));
            }
            Ok(self.inner.decode_bp_into(s, w_slice))
        }
    }

    #[pymodule]
    fn _bsd(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_class::<PyCavityEngine>()?;
        m.add_class::<PyErasureEngine>()?;
        m.add_class::<PyBeliefMatchingEngine>()?;
        m.add_class::<PyReciprocalEngine>()?;
        m.add_class::<PyBetheJointScorer>()?;
        m.add_function(wrap_pyfunction!(recompute_priors, m)?)?;
        Ok(())
    }
}
