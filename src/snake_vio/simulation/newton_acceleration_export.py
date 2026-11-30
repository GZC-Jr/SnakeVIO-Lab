"""Version-bound export of MJWarp implicitfast integration acceleration.

The installed SDK, integration trajectory and native SensorIMU are unchanged.
The shim copies the acceleration actually passed to MJWarp's velocity integrator,
then uses native RNE acceleration kernels to refresh only ``Data.cacc``. It does
not derive acceleration from positions, velocities, timestamps or ground truth.

Install on a single SolverMuJoCo instance before warming up / capturing its CUDA
graph. Keep the returned object alive for the entire lifetime of those graphs.
An already captured graph cannot be patched or unpatched by changing Python
methods; rebuild it after any installation change.

The exported acceleration is the integrator's step acceleration. Native RNE
uses retained pre-integration cdof/cdof_dot, together with post-step qvel;
Newton's conversion also uses retained cvel/xipos. Newton pose and velocity are
post-integration. This mixed kinematic phase is explicit and is validated for
the small fixed-axis motion, not asserted correct for arbitrary fast motion.
"""

from __future__ import annotations

from importlib import metadata as importlib_metadata
from pathlib import Path
import hashlib
import inspect
import threading
import types
from typing import Any

import warp as wp
from mujoco_warp._src import forward, smooth
from mujoco_warp._src.types import EnableBit, IntegratorType


EXPECTED_VERSIONS = {
    'newton': '1.6.1',
    'mujoco': '3.12.0',
    'mujoco-warp': '3.12.0',
    'warp-lang': '1.17.0',
}
_PATCH_LOCK = threading.RLock()
_MISSING = object()
_MARKER = '_snake_vio_integration_acceleration_export'


@wp.kernel(enable_backward=False)
def _mark_execution(counters: wp.array(dtype=wp.int64), column: int):
    # One thread per call; launches are ordered on the solver's current stream.
    wp.atomic_add(counters, column, wp.int64(1))


def _source_sha256(source: Any) -> dict[str, str]:
    path = Path(inspect.getsourcefile(inspect.unwrap(source))).resolve()
    return {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


class IntegrationAccelerationExport:
    """Scoped runtime compatibility layer for one CUDA SolverMuJoCo instance.

    ``execution_counts`` is a persistent device array. Index 0 counts actual
    integrator acceleration copies; index 1 counts actual cacc refreshes. CUDA
    graph capture records these kernels, while each replay executes them. Host
    call counts are separately labelled and are never used as GPU evidence.

    This object neither owns nor modifies graph handles. The caller must install
    it before capture, discard graphs before uninstalling, and retain the object
    while a graph containing its buffers can still execute.
    """

    def __init__(self, solver: Any):
        actual_versions = {name: importlib_metadata.version(name) for name in EXPECTED_VERSIONS}
        if actual_versions != EXPECTED_VERSIONS:
            raise RuntimeError(
                f'Acceleration export is version-bound: expected {EXPECTED_VERSIONS}, '
                f'found {actual_versions}'
            )
        if bool(getattr(solver, 'use_mujoco_cpu', True)):
            raise ValueError('Integration acceleration export requires SolverMuJoCo CUDA / MJWarp.')
        if getattr(solver, _MARKER, None) is not None:
            raise RuntimeError('This SolverMuJoCo already has an integration acceleration exporter.')
        self.solver = solver
        self.model = solver.mjw_model
        self.data = solver.mjw_data
        self.device = wp.get_device(self.data.qacc.device)
        if not self.device.is_cuda:
            raise ValueError('Integration acceleration export supports CUDA MJWarp data only.')
        if self.device.is_capturing:
            raise RuntimeError('Install acceleration export before CUDA graph capture begins.')
        self._assert_supported_mode()
        self.versions = actual_versions
        self._original_step = solver._mujoco_warp_step
        self._original_instance_step = solver.__dict__.get('_mujoco_warp_step', _MISSING)
        self._native_advance = forward._advance
        self._original_qacc = self.data.qacc
        self._original_warmstart = self.data.qacc_warmstart
        self.effective_qacc = wp.zeros_like(self.data.qacc)
        self.execution_counts = wp.zeros(2, dtype=wp.int64, device=self.device)
        self.host_step_calls = 0
        self.host_capture_step_calls = 0
        self.installed = False
        self.sources = {
            'forward': _source_sha256(forward),
            'smooth': _source_sha256(smooth),
            'solver': _source_sha256(type(solver)),
            'compatibility_layer': _source_sha256(IntegrationAccelerationExport),
        }

        def wrapped_step(instance: Any) -> None:
            if instance is not self.solver:
                raise RuntimeError('Acceleration exporter was invoked for the wrong SolverMuJoCo.')
            self._step()

        self._installed_step = types.MethodType(wrapped_step, solver)
        # Compile our added counter kernel outside capture. The native cacc
        # kernels are part of the existing native body_qdd / SensorIMU path.
        wp.load_module(module=__name__, device=self.device)

    def _assert_supported_mode(self) -> None:
        if self.solver.mjw_model is not self.model or self.solver.mjw_data is not self.data:
            raise RuntimeError('Solver model/data was replaced; construct a new acceleration exporter.')
        if self.model.opt.integrator != IntegratorType.IMPLICITFAST:
            raise ValueError('Integration acceleration export currently supports implicitfast only.')
        if self.model.opt.enableflags & EnableBit.SLEEP:
            raise ValueError('Sleeping can overwrite integrated velocity and is not supported by this exporter.')

    def install(self) -> IntegrationAccelerationExport:
        with _PATCH_LOCK:
            if self.installed:
                return self
            if self.device.is_capturing:
                raise RuntimeError('Install acceleration export before CUDA graph capture begins.')
            self._assert_supported_mode()
            if getattr(self.solver, _MARKER, None) is not None:
                raise RuntimeError('This SolverMuJoCo already has an integration acceleration exporter.')
            if self.solver._mujoco_warp_step != self._original_step:
                raise RuntimeError('Solver step changed after exporter construction; refusing to overwrite it.')
            self.solver._mujoco_warp_step = self._installed_step
            setattr(self.solver, _MARKER, self)
            self.installed = True
        return self

    def _step(self) -> None:
        # The global hook exists only while this one solver executes its Python
        # step. Identity checks forward unrelated model/data calls untouched.
        # The lock serializes installations of this layer; normal simulation of
        # the same solver or graph from concurrent threads remains unsupported.
        with _PATCH_LOCK:
            if not self.installed:
                raise RuntimeError('An uninstalled acceleration exporter cannot execute a step.')
            self._assert_supported_mode()
            if self.data.qacc is not self._original_qacc or self.data.qacc_warmstart is not self._original_warmstart:
                raise RuntimeError('Native qacc/warmstart buffers changed; refusing to export inconsistent state.')
            if forward._advance is not self._native_advance:
                raise RuntimeError('MJWarp _advance was independently patched; refusing ambiguous composition.')
            self.host_step_calls += 1
            if self.device.is_capturing:
                self.host_capture_step_calls += 1
            advance_calls = 0

            def capture_advance(model: Any, data: Any, qacc: wp.array, qvel: wp.array | None = None) -> None:
                nonlocal advance_calls
                if model is not self.model or data is not self.data:
                    return self._native_advance(model, data, qacc, qvel)
                if qvel is not None:
                    raise RuntimeError('Unexpected explicit position-integration velocity; mode is unsupported.')
                if advance_calls != 0:
                    raise RuntimeError('Expected exactly one implicitfast integration advance per step.')
                if qacc.shape != self.effective_qacc.shape or qacc.dtype != self.effective_qacc.dtype:
                    raise RuntimeError('Integrator acceleration layout changed; refusing to export it.')
                advance_calls += 1
                self._native_advance(model, data, qacc, qvel)
                # This is the exact array supplied to _next_velocity. Copy after
                # the native advance so d.qacc_warmstart retains native behavior.
                wp.copy(self.effective_qacc, qacc)
                wp.launch(_mark_execution, dim=1, inputs=[self.execution_counts, 0], device=self.device)

            forward._advance = capture_advance
            try:
                self._original_step()
            finally:
                forward._advance = self._native_advance
            if advance_calls != 1:
                raise RuntimeError('Native implicitfast step did not expose exactly one integration acceleration.')

            # Only substitute the Python reference during kernel dispatch. This
            # never writes native qacc or qacc_warmstart. During CUDA capture,
            # kernel arguments bind the persistent effective_qacc buffer and
            # replay remains entirely on the device after references restore.
            native_qacc = self.data.qacc
            self.data.qacc = self.effective_qacc
            try:
                smooth._rne_cacc_world(self.model, self.data)
                smooth._rne_cacc_forward(self.model, self.data, flg_acc=True)
            finally:
                self.data.qacc = native_qacc
            wp.launch(_mark_execution, dim=1, inputs=[self.execution_counts, 1], device=self.device)

    def _require_host_read(self) -> None:
        if self.device.is_capturing:
            raise RuntimeError('Read acceleration export evidence outside CUDA graph capture.')

    def read_evidence(self) -> dict[str, Any]:
        """Synchronize and return detached arrays for an external diagnostic."""
        self._require_host_read()
        counts = self.execution_counts.numpy().copy()
        return {
            'actual_device_advance_copies': int(counts[0]),
            'actual_device_cacc_exports': int(counts[1]),
            'effective_qacc': self.effective_qacc.numpy().copy(),
            'native_continuous_qacc': self.data.qacc.numpy().copy(),
            'native_qacc_warmstart': self.data.qacc_warmstart.numpy().copy(),
        }

    def metadata(self, *, include_device_counts: bool = True) -> dict[str, Any]:
        result = {
            'implementation': 'newton_1_6_1_mjwarp_3_12_0_implicitfast_integration_acceleration_export',
            'installed': self.installed,
            'versions': dict(self.versions),
            'device': str(self.device),
            'effective_qacc_shape': list(self.effective_qacc.shape),
            'source': 'The actual qacc argument of native mujoco_warp._src.forward._advance',
            'kinematic_phase': 'RNE pre-step cdof/cdof_dot with post-step qvel; conversion pre-step cvel/xipos; Newton pose/velocity post-step',
            'generation_uses_position_or_velocity_differences': False,
            'generation_uses_ground_truth': False,
            'native_sensor_kernel_modified': False,
            'writes_native_qacc_or_warmstart': False,
            'refreshes_cfrc_int_or_cfrc_ext': False,
            'host_step_calls_including_capture': self.host_step_calls,
            'host_capture_step_calls': self.host_capture_step_calls,
            'sources': self.sources,
        }
        if include_device_counts:
            self._require_host_read()
            counts = self.execution_counts.numpy()
            result['actual_device_advance_copies'] = int(counts[0])
            result['actual_device_cacc_exports'] = int(counts[1])
        return result

    def uninstall(self, *, captured_graphs_discarded: bool = False) -> None:
        """Restore the instance method; previously captured graphs stay patched.

        If capture was observed, the caller must first discard all graphs that
        can reference this object's buffers and state that fact explicitly.
        """
        with _PATCH_LOCK:
            if not self.installed:
                return
            if self.device.is_capturing:
                raise RuntimeError('Cannot uninstall acceleration export during CUDA graph capture.')
            if self.host_capture_step_calls and not captured_graphs_discarded:
                raise RuntimeError('Discard captured graphs before uninstalling acceleration export.')
            if self.solver._mujoco_warp_step != self._installed_step:
                raise RuntimeError('Solver step was replaced externally; refusing to overwrite it on uninstall.')
            if getattr(self.solver, _MARKER, None) is not self:
                raise RuntimeError('Solver exporter ownership changed; refusing to uninstall another layer.')
            if self._original_instance_step is _MISSING:
                delattr(self.solver, '_mujoco_warp_step')
            else:
                self.solver._mujoco_warp_step = self._original_instance_step
            delattr(self.solver, _MARKER)
            self.installed = False


def install_acceleration_export(solver: Any) -> IntegrationAccelerationExport:
    """Install before CUDA graph capture; retain the returned exporter object."""
    return IntegrationAccelerationExport(solver).install()
