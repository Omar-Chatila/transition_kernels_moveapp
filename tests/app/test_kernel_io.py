"""Round trips and optional integration with the installed random_walk package."""

import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from kernelcma.types import Kernel2D

from app.artifacts import export_kernels
from app.kernel_io import load_kernel_bundle


class TestKernelBundle(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.output = Path(directory.name)
        io = SimpleNamespace(create_artifacts_file=lambda name: str(self.output / name))
        # An asymmetric kernel detects accidental transpose/flip during export.
        self.density = np.arange(1, 26, dtype=float).reshape(5, 5)
        info = Kernel2D(
            self.density, rnge=10, reso=5, dx=4, radius_cells=2,
            retained_mass=0.99, mass_percentile=0.99, dt_model_s=300,
        )
        export_kernels(io, [np.int64(7), 'walk/../?', 'missing'], {
            mode: ([info, info, None], dt, {'dt_tolerance': 0.1})
            for mode, dt in [('correlated', 300), ('heading_independent', 100)]
        }, state_col='behaviour', native_dt_s=300)

    def bundle_path(self, mode='heading_independent'):
        return self.output / f'kernels_{mode}.npz'

    def rewrite_bundle(self, mutate):
        with np.load(self.bundle_path(), allow_pickle=False) as archive:
            arrays = {key: archive[key].copy() for key in archive.files}
        manifest = json.loads(str(arrays['manifest'].item()))
        mutate(manifest, arrays)
        arrays['manifest'] = json.dumps(manifest)
        np.savez_compressed(self.bundle_path(), **arrays)

    def test_roundtrip_preserves_labels_axes_and_mode_timestep(self):
        for mode, dt in [('correlated', 300), ('heading_independent', 100)]:
            bundle = load_kernel_bundle(self.bundle_path(mode))
            self.assertEqual(set(bundle.kernels), {7, 'walk/../?'})
            self.assertIs(type(next(iter(bundle.kernels))), int)
            np.testing.assert_array_equal(bundle.kernels[7], self.density / self.density.sum())
            self.assertEqual(bundle.metadata[7]['dt_model_s'], dt)
            self.assertEqual(bundle.manifest['states'][2]['status'], 'insufficient_steps')

    def test_apply_prepares_walker_and_preserves_physical_metadata(self):
        bundle = load_kernel_bundle(self.bundle_path())
        calls = []
        walker = SimpleNamespace(animal_proc=None)
        def prepare(**kwargs):
            calls.append(kwargs)
            walker.animal_proc = object()
        walker._process_movebank_data = prepare
        bundle.apply_to(walker)
        self.assertEqual(calls, [{'create_landcover': True}])
        self.assertTrue(walker.is_brownian)
        self.assertEqual(walker.kernel_state_col, 'behaviour')
        self.assertEqual(walker.state_kernel_metadata[7]['dt_model_s'], 100)
        self.assertEqual(walker.rnge, 10)
        self.assertFalse(np.shares_memory(walker.state_kernels[7], bundle.kernels[7]))
        load_kernel_bundle(self.bundle_path('correlated')).apply_to(walker)
        self.assertFalse(walker.is_brownian)
        self.assertEqual(len(calls), 1)

    def test_rejects_unknown_version(self):
        self.rewrite_bundle(lambda manifest, arrays: manifest.update(format_version=999))
        with self.assertRaisesRegex(ValueError, 'format/version'):
            load_kernel_bundle(self.bundle_path())

    def test_rejects_invalid_probability_matrix(self):
        self.rewrite_bundle(lambda manifest, arrays: arrays['state_000'].__setitem__((0, 0), np.nan))
        with self.assertRaisesRegex(ValueError, 'finite'):
            load_kernel_bundle(self.bundle_path())

    def test_rejects_unnormalized_matrix(self):
        self.rewrite_bundle(lambda manifest, arrays: arrays.update(state_000=arrays['state_000'] * 0.99))
        with self.assertRaisesRegex(ValueError, 'not normalized'):
            load_kernel_bundle(self.bundle_path())

    def test_rejects_missing_model_time(self):
        self.rewrite_bundle(lambda manifest, arrays: manifest['states'][0].update(dt_model_s=0))
        with self.assertRaisesRegex(ValueError, 'dt_model_s'):
            load_kernel_bundle(self.bundle_path())

    @unittest.skipUnless(importlib.util.find_spec('randomwalks'), 'Requires the random_walk package')
    def test_rw_policy_resampling_and_native_kernel_factory(self):
        from randomwalks import StateDependentWalker
        from randomwalks.bindings.data_structures.Kernels import KernelFactory
        from randomwalks.core.MovementPolicy import AdaptiveKernelMovementPolicy
        from randomwalks.core.StateKernelHelper import _kernel_is_clipped_to_mass
        from randomwalks.core.WalkerHelper import WalkerHelper

        for mode, expected_steps in [('correlated', 1), ('heading_independent', 3)]:
            bundle = load_kernel_bundle(self.bundle_path(mode))
            walker = object.__new__(StateDependentWalker)
            walker.animal_proc = object()  # Terrain preparation is unrelated to this format test.
            bundle.apply_to(walker)
            matrix, info = walker.state_kernels[7], walker.state_kernel_metadata[7]
            self.assertTrue(_kernel_is_clipped_to_mass(matrix, info, 0.99))
            T, S = AdaptiveKernelMovementPolicy().resolve_for_kernel(
                (0, 0), (1, 1), '2026-01-01T00:00:00', '2026-01-01T00:05:00',
                state=7, kernel=matrix, kernel_range_m=info['rnge'],
                kernel_timestep_s=info['dt_model_s'], cell_size_m=2,
            )
            self.assertEqual((T, S), (expected_steps, 5))
            runtime = WalkerHelper.runtime_kernel(matrix, S, 2, walker.rnge, externally_supplied=False)
            self.assertEqual(runtime.shape, (11, 11))
            self.assertAlmostEqual(runtime.sum(), 1)
            if walker.is_brownian:
                native = KernelFactory.matrix_from_array(runtime)
                try:
                    np.testing.assert_array_equal(native.to_numpy(), runtime)
                finally:
                    native.free()
            else:
                native = KernelFactory.correlated_from_matrix(runtime, directions=8)
                try:
                    self.assertTrue(native)
                    self.assertTrue(np.isfinite(native.sum()))
                    self.assertGreater(native.sum(), 0)
                finally:
                    native.free()
