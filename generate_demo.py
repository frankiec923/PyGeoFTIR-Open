"""Generate a reproducible PyGeoFTIR example using only mathematical curves.

Run python generate_demo.py to write the two ZIPs to ./demo/.

The reference ZIP follows the CSIRO reader's file layout. None of the spectra
are from CSIRO, a physical sample or an instrument. The small SPA fixtures
exercise PyGeoFTIR's fast reader only. They are not files for instrument use.
"""

from io import BytesIO, StringIO
from pathlib import Path
import struct
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np


# Peak positions in inverse centimetres. D is deliberately absent from the
# reference set so the example includes two below-threshold spectra.
PEAKS = {
    "A": (915, 1055, 1490, 2380),
    "B": (835, 1170, 1725, 2120),
    "C": (1000, 1375, 1860, 2600),
    "D": (1240, 1600, 1960, 2840),
}
SECTIONS = ("AAABCD", "BBACCD")


def _curve(x, label):
    """Smooth synthetic reflectance ratios on a gently sloping baseline."""
    y = 0.12 + 0.00001 * x
    for center, amplitude, width in zip(PEAKS[label], (0.22, 0.31, 0.17, 0.09),
                                        (22, 33, 46, 63)):
        y += amplitude * np.exp(-0.5 * ((x - center) / width) ** 2)
    return y


def _spa(x, y, title):
    """Encode just the two binary blocks needed by the fast SPA reader."""
    header = bytearray(360)
    header[:18] = b"Spectral Data File"
    title = title.encode("ascii")
    header[30:30 + len(title)] = title
    struct.pack_into("<H", header, 294, 2)
    struct.pack_into("<BxII", header, 304, 2, 336, 24)
    struct.pack_into("<BxII", header, 320, 3, 360, 4 * len(y))
    # Unit codes 1 and 21 denote wavenumber and reflectance.
    struct.pack_into("<IB3xB3xff", header, 340, len(x), 1, 21, x[0], x[-1])
    return bytes(header) + y.astype("<f4").tobytes()


def _archive(path, members):
    """Use fixed ZIP timestamps for reproducibility and protect existing files."""
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name, data in members.items():
            archive.writestr(ZipInfo(name), data, compress_type=ZIP_DEFLATED)
    data = buffer.getvalue()
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError(f"Choose a new demo folder to preserve {path}")
    else:
        with path.open("xb") as stream:
            stream.write(data)


def generate_demo(root):
    """Return (sample ZIP, reference paths) for two sections of six pixels each."""
    root = Path(root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    sample_path = root / "synthetic_map.zip"
    ref_path = root / "synthetic_references.zip"

    # References use fractions on a regular wavelength grid.
    wavelength = np.arange(2500.0, 25001.0, 4.0)
    wavenumber = 1e7 / wavelength
    index = ["csv_path,spectrum_id,mineral,source_label,reference_use,data_origin"]
    refs = {}
    for label in "ABC":
        filename = f"curves/{label}.csv"
        index.append(f"{filename},SIM-{label},Synthetic {label},Synthetic {label},single_mineral,synthetic")
        csv = StringIO()
        csv.write("wavelength_nm,wavenumber_cm-1,reflectance\n")
        points = np.column_stack((wavelength, wavenumber, _curve(wavenumber, label)))
        np.savetxt(csv, points, fmt="%.10g", delimiter=",")
        refs[filename] = csv.getvalue()
    refs["index.csv"] = "\n".join(index) + "\n"
    _archive(ref_path, refs)

    # Sample pixels use percentage reflectance with small shifts and noise.
    rng = np.random.default_rng(2026)
    x = np.arange(4000.0, 399.0, -4.0)
    pixels = {}
    for section, labels in enumerate(SECTIONS, start=1):
        for pixel, label in enumerate(labels):
            signal = _curve(x + rng.uniform(-2, 2), label)
            y = 100 * (signal * rng.uniform(0.95, 1.05) + rng.normal(0, 0.0005, len(x)))
            name = f"Section_{section}/pixel_{pixel:02d}.spa"
            pixels[name] = _spa(x, y, f"Synthetic section {section}, pixel {pixel}")
    _archive(sample_path, pixels)
    return sample_path, {"Synthetic": ref_path}


if __name__ == "__main__":
    sample, libraries = generate_demo(Path.cwd() / "demo")
    print(sample)
    for path in libraries.values():
        print(path)
