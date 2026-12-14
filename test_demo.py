"""Offline checks. Run with python -m unittest -v test_demo."""
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
from generate_demo import generate_demo, SECTIONS
import pygeoftir as ftir


class DemoTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.sample, self.paths = generate_demo(self.root)
        self.library = ftir.load_reference_library(self.paths['Synthetic'], 'Synthetic')

    def _single_files(self):
        """Two representations of one pixel beside other input files."""
        spa = self.root / 'selected.spa'
        csv = self.root / 'selected.csv'
        with ZipFile(self.sample) as archive:
            spa.write_bytes(archive.read('Section_1/pixel_03.spa'))
            (self.root / 'neighbor.spa').write_bytes(archive.read('Section_1/pixel_00.spa'))
        percent, _ = ftir.spa_from_bytes(spa.read_bytes())
        ratio = percent.copy()
        ratio[:, 1] /= 100
        np.savetxt(csv, ratio, delimiter=',', header='wavenumber,reflectance', comments='')
        np.savetxt(self.root / 'neighbor.csv', percent, delimiter=',')
        return (spa, percent), (csv, ratio)

    def test_single_file_ignores_neighbors(self):
        for path, expected in self._single_files():
            with self.subTest(path=path.name), ftir.SampleCatalog(path) as catalog:
                self.assertEqual(len(catalog.sections), 1)
                section = catalog.select(0)
                self.assertEqual(len(section), 1)
                self.assertEqual(section.raw_bytes(0), path.read_bytes())
                data, _ = section.read(0)
                np.testing.assert_allclose(data, expected)

    def test_preview_preserves_reflectance_ratios(self):
        _, (csv, ratio) = self._single_files()
        output = self.root / 'preview'
        ftir.main(['--sample', str(csv), '--input-representation', 'reflectance_ratio',
                   '--run', 'preview', '--output-root', str(output)])
        table, = output.rglob('processed_spectrum.csv')
        image, = output.rglob('processed_spectrum.png')
        self.assertEqual(image.read_bytes()[:8], b'\x89PNG\r\n\x1a\n')
        preview = pd.read_csv(table)
        self.assertFalse(preview.empty)
        expected = np.interp(preview['wavenumber_cm-1'], ratio[::-1, 0], ratio[::-1, 1])
        np.testing.assert_allclose(preview['raw'], expected)

    def test_rejects_multi_pixel_csv(self):
        matrix = b'wavenumber,pixel_1,pixel_2\n' + b''.join(
            f'{x},0.12,0.34\n'.encode() for x in range(800, 840, 4))
        with self.assertRaises(ValueError):
            ftir.read_text_spectrum(matrix)

    def test_point_ranking_and_unknowns(self):
        matcher = ftir.ReflectanceMatcher(self.library)
        with ftir.SampleCatalog(self.sample) as catalog:
            self.assertEqual(len(catalog.sections), 2)
            for section, labels in zip(catalog.sections, SECTIONS):
                self.assertEqual(len(section), len(labels))
                for i, label in enumerate(labels):
                    result = matcher.rank_spectrum(section, i)
                    self.assertEqual(result.mineral.nunique(), 3)
                    self.assertEqual(result.accepted_for_modal.sum(), int(label != 'D'))
                    self.assertTrue((result.database == 'Synthetic').all())
                    if label != 'D':
                        self.assertEqual(result.iloc[0].mineral, 'Synthetic ' + label)
                    else:
                        self.assertFalse(result.passed_threshold.any())

    def test_whole_sample(self):
        with ftir.SampleCatalog(self.sample) as catalog:
            report = ftir.run_whole_sample(
                catalog, ftir.ReflectanceMatcher(self.library), self.root / 'results',
                acquisition_background='synthetic', batch_size=2)
        self.assertEqual(report.coverage['scored_spectra'], 12)
        self.assertEqual(report.coverage['matched_spectra'], 10)
        self.assertEqual(report.coverage['unclassified_spectra'], 2)
        self.assertEqual(report.composition.set_index('mineral').matched_spectra.to_dict(),
                         {'Synthetic A': 4, 'Synthetic B': 3, 'Synthetic C': 3})

    def test_no_instrument_attribution(self):
        self.assertEqual(set(self.library.table.measurement_geometry), {'Mathematical simulation'})
        with self.assertRaises(ValueError):
            ftir.load_reference_library(self.paths['Synthetic'], 'CSIRO')

    def test_preserve_modified_files(self):
        self.assertEqual(generate_demo(self.root), (self.sample, self.paths))
        self.sample.write_bytes(b'local changes')
        with self.assertRaises(FileExistsError):
            generate_demo(self.root)
        self.assertEqual(self.sample.read_bytes(), b'local changes')


if __name__ == '__main__':
    unittest.main()
