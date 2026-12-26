"""
Fuzzy bearing replacement - Step 1 on Modal:
download the bearing datasets and extract per-snapshot vibration features.

  Development dataset : XJTU-SY   (15 run-to-failure bearings, 3 conditions)
  Intermediate check  : PRONOSTIA (FEMTO: 6 run-to-failure + 11 truncated
                                   bearings with known remaining life)
  (The Paderborn time-varying dataset gets its own loader once its
   description file has been read.)

Run from VS Code's terminal, in this folder:
    python -m modal run modal_step1.py
    python -m modal run modal_step1.py --out results_fuzzy

What runs where:
  * On Modal: phmd downloads each dataset into the container's temporary disk;
    the raw CSV files are read one snapshot at a time and reduced to features.
    XJTU-SY and PRONOSTIA run in two containers in parallel.
    Nothing is stored on a Modal volume; the raw data disappears with the
    container.
  * On your PC: the feature tables come back and are written to --out,
    together with a per-bearing summary and RMS plots.

Why phmd's own loaders are not used for the signals:
  1. loading a long XJTU-SY bearing through pandas needs >10 GB of RAM;
  2. phmd's XJTU-SY reader overwrites V_acc with H_acc
     (X['V_acc'] = X['H_acc'].astype(...)), so the vertical channel is lost.
phmd is used only to download and unzip.

Output columns (one row per vibration snapshot):
  dataset, bearing, condition, split, k, t_h, rul_h, life_h,
  rms_h, rms_v, peak_h, peak_v, kurt_h, kurt_v
    t_h    : time since the start of the test (hours)
    rul_h  : remaining time to failure at this snapshot (hours)
    life_h : t_h + rul_h  (failure time, hours)
"""

import io
import os
import re
import glob

import modal

app = modal.App("fuzzy-bearing-step1")

image = (
    modal.Image.debian_slim(python_version="3.11")
    # phmd pins pandas 2.0.3 / scipy 1.10.1, which are built against NumPy 1.x
    .pip_install("numpy<2", "phmd", "tqdm", "requests")
)

CACHE_DIR = "/tmp/phmd_cache"           # container's temporary disk

XJTU_SNAPSHOT_MIN = 1.0                 # one 1.28 s snapshot every minute
PRON_SNAPSHOT_S = 10.0                  # one 0.1 s snapshot every 10 seconds

# Remaining life (seconds) after the last available snapshot of the 11
# truncated PRONOSTIA test bearings (IEEE PHM 2012 challenge ground truth;
# identical to TEST_RULS in phmd/readers/pronostia.py).
PRON_TEST_RUL_S = {
    "Bearing1_3": 5730, "Bearing1_4": 339,  "Bearing1_5": 1610,
    "Bearing1_6": 1460, "Bearing1_7": 7570, "Bearing2_3": 7530,
    "Bearing2_4": 1390, "Bearing2_5": 3090, "Bearing2_6": 1290,
    "Bearing2_7": 580,  "Bearing3_3": 820,
}

BEARING_RE = re.compile(r"^Bearing(\d)_(\d)$")


# -----------------------------------------------------------------------------
# Feature extraction (runs inside the Modal containers)
# -----------------------------------------------------------------------------
def snapshot_features(h, v):
    """RMS, peak and kurtosis of the horizontal and vertical channels."""
    import numpy as np

    def feats(x):
        x = np.asarray(x, dtype=np.float64)
        x = x - x.mean()
        rms = np.sqrt(np.mean(x ** 2))
        peak = np.max(np.abs(x))
        kurt = np.mean(x ** 4) / (np.mean(x ** 2) ** 2 + 1e-12)
        return rms, peak, kurt

    rh, ph, kh = feats(h)
    rv, pv, kv = feats(v)
    return dict(rms_h=rh, rms_v=rv, peak_h=ph, peak_v=pv, kurt_h=kh, kurt_v=kv)


def storage_dir(cache_dir):
    """phmd stores everything under <cache_dir>/datasets/ (phmd.utils.get_storage_dir)."""
    from phmd.utils import get_storage_dir
    return get_storage_dir(cache_dir)


def find_bearing_dirs(root, must_contain=()):
    """Return {bearing_name: path} for every BearingX_Y folder below root that
    holds CSV files and whose path contains all strings in must_contain."""
    found = {}
    for path in glob.glob(os.path.join(root, "**", "Bearing*_*"), recursive=True):
        name = os.path.basename(path.rstrip("/"))
        if not (os.path.isdir(path) and BEARING_RE.match(name)):
            continue
        low = path.lower()
        if not all(m.lower() in low for m in must_contain):
            continue
        if not glob.glob(os.path.join(path, "*.csv")):
            continue
        found[name] = path
    return dict(sorted(found.items()))


def show_tree(root, max_depth=4, max_entries=40):
    """Print the folder layout below root (used when bearings are not found)."""
    print(f"Folder layout below {root}:", flush=True)
    shown = 0
    for dirpath, dirnames, filenames in os.walk(root):
        depth = dirpath[len(root):].count(os.sep)
        if depth > max_depth:
            continue
        print(f"{'  ' * depth}{os.path.basename(dirpath) or dirpath}/  "
              f"({len(dirnames)} folders, {len(filenames)} files"
              f"{', e.g. ' + filenames[0] if filenames else ''})", flush=True)
        shown += 1
        if shown >= max_entries:
            print("  ...", flush=True)
            break


def numeric_key(path):
    """Sort '12.csv' or 'acc_00012.csv' by their number."""
    return int(re.findall(r"(\d+)", os.path.basename(path))[-1])


def extract_xjtu_local(cache_dir=CACHE_DIR, do_download=True):
    import pandas as pd
    if do_download:
        from phmd.download import download
        download("XJTU-SY", cache_dir=cache_dir, unzip=True)

    root = storage_dir(cache_dir)
    bearings = find_bearing_dirs(root, must_contain=("xjtu",))
    if len(bearings) != 15:
        show_tree(root)
        raise RuntimeError(f"Expected 15 XJTU-SY bearings, found {len(bearings)}: {list(bearings)}")

    rows = []
    for name, path in bearings.items():
        cond = int(BEARING_RE.match(name).group(1))
        files = sorted(glob.glob(os.path.join(path, "*.csv")), key=numeric_key)
        n = len(files)
        for k, f in enumerate(files, start=1):
            df = pd.read_csv(f)                      # header: Horizontal, Vertical
            feats = snapshot_features(df.iloc[:, 0].values, df.iloc[:, 1].values)
            t_h = (k - 1) * XJTU_SNAPSHOT_MIN / 60.0
            rul_h = (n - k) * XJTU_SNAPSHOT_MIN / 60.0   # failure at the last snapshot
            rows.append(dict(dataset="XJTU-SY", bearing=name, condition=cond,
                             split="run_to_failure", k=k, t_h=t_h, rul_h=rul_h,
                             life_h=t_h + rul_h, **feats))
        print(f"XJTU-SY {name}: {n} snapshots, life = {(n - 1) / 60:.2f} h", flush=True)
    return pd.DataFrame(rows)


def extract_pronostia_local(cache_dir=CACHE_DIR, do_download=True):
    import pandas as pd
    if do_download:
        from phmd.download import download
        download("PRONOSTIA", cache_dir=cache_dir, unzip=True)

    root = storage_dir(cache_dir)
    rows = []
    for split_dir, split, expected in [("train", "run_to_failure", 6), ("test", "truncated", 11)]:
        bearings = find_bearing_dirs(root, must_contain=("pronostia", os.sep + split_dir))
        if len(bearings) != expected:
            show_tree(root)
            raise RuntimeError(f"Expected {expected} PRONOSTIA {split_dir} bearings, "
                               f"found {len(bearings)}: {list(bearings)}")
        for name, path in bearings.items():
            if split == "truncated" and name not in PRON_TEST_RUL_S:
                print(f"  skipping {name}: no ground-truth remaining life", flush=True)
                continue
            cond = int(BEARING_RE.match(name).group(1))
            files = sorted(glob.glob(os.path.join(path, "acc_*.csv")), key=numeric_key)
            n = len(files)
            extra_s = PRON_TEST_RUL_S.get(name, 0) if split == "truncated" else 0
            for k, f in enumerate(files, start=1):
                # columns: hour, minute, second, microsecond, horizontal, vertical
                # (some files use ';' as separator)
                df = pd.read_csv(f, header=None, sep=None, engine="python")
                feats = snapshot_features(df.iloc[:, 4].values, df.iloc[:, 5].values)
                t_h = (k - 1) * PRON_SNAPSHOT_S / 3600.0
                rul_h = ((n - k) * PRON_SNAPSHOT_S + extra_s) / 3600.0
                rows.append(dict(dataset="PRONOSTIA", bearing=name, condition=cond,
                                 split=split, k=k, t_h=t_h, rul_h=rul_h,
                                 life_h=t_h + rul_h, **feats))
            print(f"PRONOSTIA {name} ({split}): {n} snapshots, "
                  f"life = {rows[-1]['life_h']:.2f} h", flush=True)
    return pd.DataFrame(rows)


# -----------------------------------------------------------------------------
# Modal functions: each returns its feature table as CSV text
# -----------------------------------------------------------------------------
@app.function(image=image, cpu=2.0, memory=4096, timeout=4 * 3600)
def extract_xjtu() -> str:
    return extract_xjtu_local().to_csv(index=False)


@app.function(image=image, cpu=2.0, memory=4096, timeout=4 * 3600)
def extract_pronostia() -> str:
    return extract_pronostia_local().to_csv(index=False)


# -----------------------------------------------------------------------------
# Local side: save tables, summary and plots
# -----------------------------------------------------------------------------
def summarize_and_plot(xjtu, pron, out):
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out, exist_ok=True)
    xjtu.to_csv(os.path.join(out, "xjtu_snapshots.csv"), index=False)
    pron.to_csv(os.path.join(out, "pronostia_snapshots.csv"), index=False)

    summary = (pd.concat([xjtu, pron])
               .groupby(["dataset", "split", "bearing"], sort=False)
               .agg(condition=("condition", "first"),
                    snapshots=("k", "max"),
                    life_h=("life_h", "first"),
                    rms_start=("rms_h", lambda s: s.iloc[:10].mean()),
                    rms_end=("rms_h", lambda s: s.iloc[-10:].mean()))
               .reset_index())
    summary.to_csv(os.path.join(out, "bearing_summary.csv"), index=False)
    print(summary.to_string(index=False))

    for ds_name, df in [("XJTU-SY", xjtu), ("PRONOSTIA", pron)]:
        names = df.bearing.unique()
        ncol = 5
        nrow = int(np.ceil(len(names) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 2.4 * nrow), squeeze=False)
        for ax, name in zip(axes.flat, names):
            d = df[df.bearing == name]
            ax.plot(d.t_h, d.rms_h, lw=0.8)
            ax.set_title(f"{name} ({d.split.iloc[0][:5]})", fontsize=9)
            ax.set_xlabel("t (h)", fontsize=8)
            ax.tick_params(labelsize=7)
        for ax in axes.flat[len(names):]:
            ax.axis("off")
        fig.suptitle(f"{ds_name}: horizontal RMS over time")
        fig.tight_layout()
        path = os.path.join(out, f"rms_{ds_name}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"saved {path}")


@app.local_entrypoint()
def main(out: str = "results_fuzzy"):
    import pandas as pd

    print("== Starting XJTU-SY and PRONOSTIA extraction on Modal (in parallel)")
    job_x = extract_xjtu.spawn()
    job_p = extract_pronostia.spawn()

    xjtu = pd.read_csv(io.StringIO(job_x.get()))
    print(f"== XJTU-SY done: {len(xjtu)} snapshots")
    pron = pd.read_csv(io.StringIO(job_p.get()))
    print(f"== PRONOSTIA done: {len(pron)} snapshots")

    summarize_and_plot(xjtu, pron, out)
    print(f"== Done. Results in {os.path.abspath(out)}")