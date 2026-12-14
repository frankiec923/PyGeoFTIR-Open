# PyGeoFTIR

Plot and process an FTIR reflectance spectrum, compare it with mineral references, or count assignments across an entire map. All analysis runs locally on your computer.

**[Download the full project ZIP](https://github.com/frankiec923/PyGeoFTIR-Open/archive/refs/heads/main.zip)** · [Read the notebook](PyGeoFTIR.ipynb) · [Review the Python code](pygeoftir.py) · [Go to your own data](#analyze-your-own-spectrum)

| What you want to do | Where to start |
| --- | --- |
| Follow an interactive example with plots | Open [PyGeoFTIR.ipynb](PyGeoFTIR.ipynb) in JupyterLab. |
| Run a file or batch from a terminal | Use [pygeoftir.py](pygeoftir.py), the Python script used by the notebook. |
| Check a new instrument export | [Preview one file](#analyze-your-own-spectrum). No reference library is needed. |
| Rank candidate minerals | [Add compatible measured references](#match-a-sample-to-mineral-references) and check the overlay and similarity scores. |

## Instrument used for data collection

The original PyGeoFTIR study used a **Thermo Scientific Nicolet iN10 MX Infrared Imaging Microscope** (Thermo Fisher Scientific) in reflectance mode to collect FTIR spectra and maps. The acquisition software was **OMNIC Picta**. [View the manufacturer's instrument specifications](https://documents.thermofisher.com/TFS-Assets/MSD/Specification-Sheets/nicolet-in10-mx-infrared-imaging-microscope-ps51511.pdf).

The public demo uses simulated spectra. To analyze measurements from another instrument, export each reflectance spectrum as a [two-column CSV](#analyze-your-own-spectrum).

## Download and install

1. On GitHub, choose **Code → Download ZIP**. Extract the ZIP before opening any files. For individual downloads, open a file on GitHub and choose **Download raw file**. Keep the notebook, [pygeoftir.py](pygeoftir.py), [generate_demo.py](generate_demo.py) and [requirements.txt](requirements.txt) in the same folder. The notebook imports both Python files.
2. With Anaconda or Miniconda installed, open Terminal on macOS or Linux, or Anaconda Prompt on Windows. Change to the extracted folder containing `requirements.txt`. For example, run `cd ~/Downloads/PyGeoFTIR-Open-main` on macOS if you extracted it in Downloads.
3. Create the environment once and install the dependencies. The example was tested with Python 3.13.

```bash
conda create -n pygeoftir python=3.13 -y
conda activate pygeoftir
python -m pip install -r requirements.txt
```

If you already have an active Python 3.13 virtual environment, run just the pip command. In a new terminal session, return to the project folder and activate your environment again.

## Try the demo

### Jupyter notebook

```bash
python -m jupyterlab PyGeoFTIR.ipynb
```

Choose **Run → Run All Cells**. The default `DEMO = True` generates a small map and three artificial references under `demo/`. Everything comes from mathematical curves. After installation, this example needs no internet connection or instrument files.

| Expected result | Section 1 | Section 2 | Total |
| --- | ---: | ---: | ---: |
| Synthetic A | 3 | 1 | 4 |
| Synthetic B | 1 | 2 | 3 |
| Synthetic C | 1 | 2 | 3 |
| Unclassified | 1 | 1 | 2 |
| **Spectra** | **6** | **6** | **12** |

The last cell checks these totals. Try setting `FTIR_INDEX = 5` in **Main settings** and rerun from that cell. This pixel has no counterpart in the library. Even though one curve ranks first, its similarity falls below the cutoff and the pixel remains unclassified.

### Python script

Run these commands from the extracted project folder to generate the demo, process both sections and run the offline tests.

```bash
python generate_demo.py
python pygeoftir.py --sample demo/synthetic_map.zip --synthetic demo/synthetic_references.zip --run whole
python -m unittest -v test_demo
```

## Analyze your own spectrum

### 1. Check the instrument export

Use **reflectance** data. Check the measurement mode and units in the instrument software before proceeding. Absorbance, ATR absorbance and transmission spectra are outside this workflow. Changing a column label does not convert them.

| Input | How to prepare it |
| --- | --- |
| `.spa` | Use one spectrum per supported Thermo OMNIC SPA file with a wavenumber axis. If the reader rejects the layout, export the original reflectance spectrum as CSV. |
| `.csv` | Save one spectrum per file. Column 1 is wavenumber in cm⁻¹ and column 2 is reflectance. Use a decimal point, unique wavenumbers and an optional header. Split a multi-pixel matrix into individual files. |

Here are the first few rows of an illustrative percentage CSV. Keep the **complete spectrum** in the actual file.

```csv
wavenumber_cm-1,reflectance_percent
4000,32.10
3996,32.24
3992,32.31
```

The default comparison range is 715–3000 cm⁻¹. The program requires at least 98% sample coverage on that grid and skips interpolation across gaps wider than 12 cm⁻¹. Use consistent units across the sample.

### 2. Open your file in Jupyter

Create a folder named `data` alongside the notebook. Copy your file there, leaving the original unchanged. In **Main settings**, set `DEMO = False` and edit the lines under `else:` to match your file. Keep the other settings in the cell.

```python
    SAMPLE_FOLDER = PROJECT_ROOT / "data" / "sample.spa"
    REFERENCE_PATHS = {}
    INPUT_REPRESENTATION = "reflection_percent"
```

For a CSV, change `"sample.spa"` to your CSV filename. Use `"reflection_percent"` when 32% is stored as `32`, or `"reflectance_ratio"` when stored as `0.32`. For a single file, keep `SECTION_FILE = 0` and `FTIR_INDEX = 0`.

Choose **Kernel → Restart Kernel and Run All Cells**. Section 2 shows the original spectrum, the smoothing and baseline, and the normalized result. The notebook prints the results folder. Empty reference settings skip mineral matching.

### 3. Or use the terminal

For a percent-reflectance SPA, run

```bash
python pygeoftir.py --sample "data/sample.spa" --run preview
```

For a fractional reflectance CSV, run

```bash
python pygeoftir.py --sample "data/sample.csv" --input-representation reflectance_ratio --run preview
```

Replace the quoted path with your filename. Both formats accept either unit setting. The default is percent. Use `python pygeoftir.py --help` to see all options.

## Match a sample to mineral references

The demo curves have no mineral identities. For real matches, obtain a compatible measured library from a [provider below](#reference-formats). Keep it in a separate `references/` folder. For example, place the original USGS splib07a NIC4 mineral text records in `references/USGS/`, preserving their filenames and headers. Select records appropriate for the sample and measurement geometry.

**Notebook** — Replace the empty dictionary in the real-data branch with the entry below and restart the kernel and run all cells. Review the imported and excluded records in Section 1, confirm your spectrum in Section 2, then inspect the candidate table and overlay in Section 3.

```python
    REFERENCE_PATHS = {"USGS": PROJECT_ROOT / "references" / "USGS"}
```

**Terminal** — Use the same folder with the script. Add `--input-representation reflectance_ratio` if the sample stores fractions.

```bash
python pygeoftir.py --sample "data/sample.spa" --usgs "references/USGS" --run point
```

### Process a map

Put one file per pixel in a folder for each section, such as `data/map/Section_1/pixel_001.spa`. Point `SAMPLE_FOLDER` or `--sample` to `data/map`, a map ZIP or a directory of section ZIPs. In automatic mode, ZIPs take precedence over extracted copies. Keep references, results and duplicate exports outside the map folder.

1. Check the inventory in Section 2. Both section and pixel indices start at zero. In the terminal, use `--section 0 --index 0 --run point` with the desired sample and reference paths.
2. For a notebook trial, set `RUN_SECTION = True` and `MAX_SECTION_SPECTRA = 128`. Restore the limit to `None` for a full section. The equivalent full-section command uses `--run section`.
3. Set `RUN_WHOLE_SAMPLE = True` or use `--run whole` for every section. This ignores the preview limit. Retain checkpoints to resume an unchanged run.

## Find and read the results

Open the path printed by the notebook or terminal under `results/`. Change `OUTPUT_ROOT` or use `--output-root` to save elsewhere.

| Run | Files to inspect |
| --- | --- |
| Preview | `processed_spectrum.png` and `processed_spectrum.csv` show resampled reflectance as a fraction, smoothing, baseline and normalized signal. `processing.json` records the settings. |
| One point | `ranked_minerals.csv` lists candidates. Check `accepted_for_modal` and inspect `match_rank_1.png`. A first-place result can still be unclassified. |
| Section or map | Start with `coverage.csv`, then review `modal_composition.csv`, `modal_composition.pdf` and `section_counts.csv`. Check unscorable and unassessed spectra before drawing conclusions. |

If a file cannot be found, confirm the displayed working folder and spelling. For a coverage error, check that the first column is wavenumber, that the spectrum spans the selected interval and that there are no large gaps. If you change the comparison interval in the notebook, document the change and validate the new settings against known samples.

## Reference formats

Obtain measured spectra from their providers. The readers support specific formats, so a full database download may need preparation. See the import code and exclusion tables for the exact accepted records.

| Source | Input expected by the reader |
| --- | --- |
| [USGS Spectral Library v7](https://doi.org/10.5066/F7RR1WDJ) | Original splib07a NIC4 RREF or AREF text files, one column with 4,595 values and the record header. |
| [IRIS](https://iris.uni-muenster.de/) | Original text exports including measurement parameters. The importer checks reviewed sample IDs and labels. |
| [Mendeley Data](https://doi.org/10.17632/fpdvs2hh2t.1) | Supported external-reflection DPT files or matching DPT CSV conversions. The reader checks author labels and signal metadata. |
| [CSIRO MIR](https://doi.org/10.25919/e11n-q040) | Prepared CSV package with one `index.csv`. The importer expects an indexed conversion, not the original database archive. |

The CSV package index uses `csv_path`, `spectrum_id`, `mineral`, `source_label` and `reference_use`. The last field selects `single_mineral` or `group`. Each curve has `wavelength_nm`, `wavenumber_cm-1` and fractional `reflectance` columns. The synthetic generator demonstrates the layout. Its `data_origin=synthetic` flag keeps artificial references separate from measured libraries.

## Interpret a match

The default comparison uses 715–3000 cm⁻¹ at 4 cm⁻¹ spacing, Savitzky–Golay smoothing and asymmetric least-squares baseline correction. The score combines shape correlation (55%), first-derivative correlation (20%) and one minus normalized root-mean-square error (25%). Each term is clipped to the interval from zero to one.

A pixel contributes to at most one label. Only the highest unrounded score **strictly above 90%** qualifies. Coverage is the fraction of indexed spectra assigned. The score measures spectral similarity and has no calibrated probability interpretation. A missing reference, a mixed pixel or a difference in measurement geometry can affect the result. Check proposed mineral identities against independently characterized samples before interpreting pixel counts as mineral abundance. Pixel percentages and bulk XRD weight fractions measure different quantities.

## Data and license

The [MIT License](LICENSE) covers the software and documentation. The two embedded NIC4 coordinate arrays come from [Kokaly et al. (2017), USGS Spectral Library Version 7 Data](https://www.usgs.gov/data/usgs-spectral-library-version-7-data), marked CC0 by USGS. The arrays supply axis coordinates only. Other providers' data remain subject to their respective terms. Cite the original datasets and measurement publications when using them.

Run the workflow locally. The demo SPA fixtures exercise the built-in reader and are unsuitable for instrument use. For real projects, keep input data, checkpoints, exports and notebooks with saved outputs out of public commits. Tables and figures may include local paths, identifiers and spectral values.
