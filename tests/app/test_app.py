"""End-to-end checks for kernel selection, model time and MoveApps artifacts."""

from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import matplotlib.pyplot as plt
import movingpandas as mpd
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from app.app import App, _prepare_points
from app.kernel_io import load_kernel_bundle
from app.settings import Settings
from sdk.moveapps_io import MoveAppsIo
from sdk.moveapps_pickle import MoveAppsPickle
from tests.config.definitions import ROOT_DIR


FIXTURE = Path(ROOT_DIR) / 'tests/resources/app/RW_Test__Workflow_Instance_004__Behavioral_Annotation_Segmentation__2026-10-13_16-15-32.pickle'


def collection(state_col='state', states=None):
    count = 18
    df = pd.DataFrame({
        'time': pd.date_range('2026-01-01', periods=count, freq='5min'),
        'track': ['a'] * count,
        'x': 500000 + np.cumsum([0] + [12, 18, 15, 24, 16, 20, 14, 22, 13, 19, 17, 21, 11, 25, 14, 18, 16]),
        'y': 5700000 + np.cumsum([0] + [2, -3, 4, -2, 1, 3, -4, 2, 1, -1, 4, -3, 2, 1, -2, 3, -1]),
        state_col: states if states is not None else ['walking'] * count,
    })
    # Deliberately misleading column: the actual trajectory time is its index.
    df['timestamp'] = pd.Timestamp('1999-01-01')
    return mpd.TrajectoryCollection(df, traj_id_col='track', t='time', x='x', y='y', crs='EPSG:32632')


class TestApp(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.output = Path(self.directory.name)
        env = patch.dict(os.environ, {'APP_ARTIFACTS_DIR': str(self.output)})
        env.start()
        self.addCleanup(env.stop)
        self.app = App(MoveAppsIo())
        self.config = {'resolution': 31, 'n_components': 1}

    def load_kernel(self, archive, mode):
        with ZipFile(archive) as bundle:
            with np.load(BytesIO(bundle.read(f'{mode}.npz')), allow_pickle=False) as kernel:
                return {name: kernel[name].copy() for name in kernel.files}

    def test_provided_collection_defaults(self):
        data = MoveAppsPickle.read(str(FIXTURE))
        before = data.to_point_gdf().copy(deep=True)
        figures_before = set(plt.get_fignums())
        self.assertIs(self.app.execute(data, {}), data)
        assert_frame_equal(data.to_point_gdf(), before)
        self.assertEqual(set(plt.get_fignums()), figures_before)
        summary = json.loads((self.output / 'kernels_summary.json').read_text())
        self.assertEqual({entry['state_value'] for entry in summary['states']}, {'0', '1'})
        for state in summary['states']:
            with ZipFile(self.output / state['archive']) as bundle:
                metadata = json.loads(bundle.read('metadata.json'))
                self.assertEqual(metadata['state_value'], state['state_value'])
                for entry in metadata['kernels']:
                    if entry['status'] == 'insufficient_steps':
                        self.assertNotIn(f"{entry['mode']}.npz", bundle.namelist())
                        continue
                    kernel = self.load_kernel(self.output / state['archive'], entry['mode'])
                    density = np.load(BytesIO(bundle.read(entry['density'])), allow_pickle=False)
                    np.testing.assert_array_equal(density, kernel['Z'])
                    self.assertEqual(kernel['Z'].shape, (201, 201))
                    self.assertTrue(np.isfinite(kernel['Z']).all())
                    self.assertTrue((kernel['Z'] >= 0).all())
                    self.assertAlmostEqual(float(kernel['Z'].sum() * kernel['dx'] ** 2), 0.99, places=6)
                    self.assertEqual(str(kernel['state_value']), state['state_value'])
                    self.assertTrue((self.output / entry['plot']).read_bytes().startswith(b'\x89PNG'))
        for mode in ('correlated', 'heading_independent'):
            self.assertTrue((self.output / f'{mode}_overview.png').exists())
            bundle = load_kernel_bundle(self.output / summary['bundles'][mode])
            self.assertEqual(set(bundle.kernels), {1} if mode == 'correlated' else {0, 1})
            for entry in bundle.manifest['states']:
                if entry['status'] != 'fitted':
                    continue
                state = entry['state_value']
                matrix = bundle.kernels[state]
                np.testing.assert_array_equal(
                    np.load(self.output / entry['matrix'], allow_pickle=False), matrix,
                )
                self.assertAlmostEqual(matrix.sum(), 1)
                self.assertEqual(matrix.dtype, np.float64)
                density = self.load_kernel(self.output / f"{entry['array_key']}_kernels.zip", mode)['Z']
                np.testing.assert_allclose(matrix, density / density.sum())

    def test_single_modes_do_not_fit_or_export_unselected_type(self):
        for mode, unused_fit in [('correlated', 'pure_brw_grouped'), ('heading_independent', 'pure_cor_grouped')]:
            with self.subTest(mode=mode):
                with TemporaryDirectory() as output, patch.dict(os.environ, {'APP_ARTIFACTS_DIR': output}):
                    with patch(f'app.app.{unused_fit}', side_effect=AssertionError('Unselected mode was fitted')):
                        self.app.execute(collection(), {**self.config, 'kernel_mode': mode})
                    with ZipFile(Path(output) / 'state_000_kernels.zip') as bundle:
                        self.assertEqual(set(bundle.namelist()), {f'{mode}.npy', f'{mode}.npz', 'metadata.json'})
                    self.assertEqual(len(list(Path(output).glob('*.png'))), 2)

    def test_time_factor_scales_only_heading_independent_displacements(self):
        results = {}
        for factor in (1, 3):
            with TemporaryDirectory() as output, patch.dict(os.environ, {'APP_ARTIFACTS_DIR': output}):
                self.app.execute(collection(), {**self.config, 'time_factor': factor})
                results[factor] = {
                    mode: self.load_kernel(Path(output) / 'state_000_kernels.zip', mode)
                    for mode in ('correlated', 'heading_independent')
                }
        np.testing.assert_allclose(results[1]['correlated']['Z'], results[3]['correlated']['Z'])
        self.assertEqual(results[3]['correlated']['dt_model_s'], 300)
        self.assertEqual(results[3]['heading_independent']['dt_model_s'], 100)

        def mean_x(kernel):
            centers = (np.arange(int(kernel['reso'])) + 0.5) * kernel['dx'] - kernel['rnge']
            return float((kernel['Z'] * centers).sum() / kernel['Z'].sum())

        ratio = mean_x(results[3]['heading_independent']) / mean_x(results[1]['heading_independent'])
        self.assertAlmostEqual(ratio, 1 / 3, delta=0.01)

    def test_custom_state_column_and_filename_safe_labels(self):
        self.app.execute(collection('behaviour', ['walk/../../?'] * 18), {
            **self.config, 'state_col': 'behaviour', 'kernel_mode': 'heading_independent',
        })
        kernel = self.load_kernel(self.output / 'state_000_kernels.zip', 'heading_independent')
        self.assertEqual(str(kernel['state_value']), 'walk/../../?')
        self.assertTrue((self.output / 'state_000_heading_independent.png').exists())

    def test_missing_annotation_column(self):
        with self.assertRaisesRegex(ValueError, 'Missing annotation column'):
            self.app.execute(collection(), {'state_col': 'does_not_exist'})
        self.assertFalse(list(self.output.iterdir()))

    def test_unmodelled_fixes_are_kept_in_training_sequence(self):
        data = collection(states=['walking'] * 8 + [None, -1] + ['walking'] * 8)
        points = _prepare_points(data, 'state')
        self.assertEqual(len(points), 18)
        self.assertEqual(points.loc[8, 'state'], -1)
        self.assertEqual(points.loc[9, 'state'], -1)
        self.assertTrue(points['timestamp'].equals(pd.Series(data.to_point_gdf().index)))
        self.assertIsNone(data.trajectories[0].df.iloc[8]['state'])

    def test_no_modelled_states(self):
        with self.assertRaisesRegex(ValueError, 'No annotated states'):
            self.app.execute(collection(states=[-1] * 18), self.config)

    def test_insufficient_steps_are_reported_and_figures_closed(self):
        existing_figures = set(plt.get_fignums())
        with self.assertRaisesRegex(ValueError, 'No kernels could be fitted'):
            self.app.execute(collection(), {**self.config, 'min_steps': 1000})
        self.assertEqual(set(plt.get_fignums()), existing_figures)
        self.assertFalse(list(self.output.glob('*.zip')))
        summary = json.loads((self.output / 'kernels_summary.json').read_text())
        self.assertEqual(summary['bundles'], {})
        self.assertTrue(all(entry['status'] == 'insufficient_steps' for entry in summary['states'][0]['kernels']))


class TestSettings(unittest.TestCase):
    def test_appspec_matches_defaults_and_development_configuration_is_valid(self):
        spec = json.loads((Path(ROOT_DIR) / 'appspec.json').read_text())
        declared = {entry['id']: entry['defaultValue'] for entry in spec['settings']}
        local = json.loads((Path(ROOT_DIR) / 'app-configuration.json').read_text())
        self.assertEqual(Settings.from_config(declared), Settings())
        Settings.from_config(local)  # Local runs may intentionally override defaults.
        self.assertEqual(set(declared), set(vars(Settings())))

    def test_invalid_settings(self):
        cases = {
            'state_col': ['', None], 'kernel_mode': ['brownian', 'typo'],
            'time_factor': [0, 0.5, True, 'nan', 'inf'],
            'dt_tolerance': [-0.1], 'resolution': [0, 2, 200, 201.5, True],
            'mass_percentile': [0, 1, 99], 'n_components': [0, 1.5],
            'covariance_type': ['bad'], 'reg_covar': [-1, 0],
            'min_steps': [2], 'random_state': [-1, 1.5],
        }
        for name, values in cases.items():
            for value in values:
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    Settings.from_config({name: value})
