"""
Fuzzy bearing replacement - Step 1b on Modal: PRONOSTIA FULL test set.

The 11 PRONOSTIA test bearings were released twice: truncated (used in step 6, run 1)
and complete until failure ("Full_Test_Set"). This script extracts the same
per-snapshot features as step 1 from the COMPLETE recordings, so step 6 can be rerun
with the same pre-declared design on full data.

Source (tried in order, on Modal):
  1. GitHub mirror of the IEEE PHM 2012 challenge data, sparse checkout of Full_Test_Set:
     https://github.com/Lucky-Loek/ieee-phm-2012-data-challenge-dataset
  2. NASA Prognostics Data Repository zip (nested archives are unpacked):
     https://phm-datasets.s3.amazonaws.com/NASA/10.+FEMTO+Bearing.zip
Nothing is stored on a Modal volume.

Checks printed locally:
  * 11 bearings found;
  * each full recording is at least as long as its truncated version, and
    full length - truncated length ~ ground-truth RUL / 10 s;
  * the RMS of the overlapping part equals the truncated recording (same experiment).

Output (local): results_fuzzy/pronostia_full_snapshots.csv
  same columns as step 1, dataset = PRONOSTIA, split = full_test,
  rul_h = time to the last snapshot (the failure), life_h = total duration.

Run:   python -m modal run modal_step1b_fulltest.py
"""

import io
import os
import re
import glob

import modal

app = modal.App("fuzzy-bearing-step1b-fulltest")
image = (modal.Image.debian_slim(python_version="3.11")
         .apt_install("git", "unzip")
         .pip_install("numpy<2", "pandas", "requests"))

WORK = "/tmp/femto"
GIT_URL = "https://github.com/Lucky-Loek/ieee-phm-2012-data-challenge-dataset.git"
NASA_URL = "https://phm-datasets.s3.amazonaws.com/NASA/10.+FEMTO+Bearing.zip"
TEST_BEARINGS = ["Bearing1_3", "Bearing1_4", "Bearing1_5", "Bearing1_6", "Bearing1_7",
                 "Bearing2_3", "Bearing2_4", "Bearing2_5", "Bearing2_6", "Bearing2_7",
                 "Bearing3_3"]
PRON_TEST_RUL_S = {"Bearing1_3": 5730, "Bearing1_4": 339, "Bearing1_5": 1610,
                   "Bearing1_6": 1460, "Bearing1_7": 7570, "Bearing2_3": 7530,
                   "Bearing2_4": 1390, "Bearing2_5": 3090, "Bearing2_6": 1290,
                   "Bearing2_7": 580, "Bearing3_3": 820}
SNAPSHOT_S = 10.0


def snapshot_features(h, v):
    import numpy as np

    def feats(x):
        x = np.asarray(x, dtype=np.float64)
        x = x - x.mean()
        return (np.sqrt(np.mean(x ** 2)), np.max(np.abs(x)),
                np.mean(x ** 4) / (np.mean(x ** 2) ** 2 + 1e-12))
    rh, ph, kh = feats(h)
    rv, pv, kv = feats(v)
    return dict(rms_h=rh, rms_v=rv, peak_h=ph, peak_v=pv, kurt_h=kh, kurt_v=kv)


def numeric_key(path):
    return int(re.findall(r"(\d+)", os.path.basename(path))[-1])


def find_full_test_dirs(root):
    """{bearing: folder} for test bearings below a folder whose path mentions 'full'."""
    found = {}
    for path in glob.glob(os.path.join(root, "**", "Bearing*_*"), recursive=True):
        name = os.path.basename(path.rstrip("/"))
        rel = os.path.relpath(path, root).lower()
        if (name in TEST_BEARINGS and os.path.isdir(path) and "full" in rel
                and glob.glob(os.path.join(path, "acc_*.csv"))):
            found[name] = path
    return found


def get_from_github():
    import subprocess
    dest = os.path.join(WORK, "git")
    cmds = [["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", GIT_URL, dest],
            ["git", "-C", dest, "sparse-checkout", "set", "Full_Test_Set"]]
    for c in cmds:
        print(" ".join(c), flush=True)
        subprocess.run(c, check=True)
    return dest


def get_from_nasa():
    import subprocess
    import zipfile
    import requests
    dest = os.path.join(WORK, "nasa")
    os.makedirs(dest, exist_ok=True)
    zpath = os.path.join(dest, "femto.zip")
    print(f"downloading {NASA_URL}", flush=True)
    with requests.get(NASA_URL, stream=True, timeout=600) as r:
        r.raise_for_status()
        with open(zpath, "wb") as fh:
            for chunk in r.iter_content(1 << 22):
                fh.write(chunk)
    # unpack nested zips until no new zip appears
    done = set()
    while True:
        zips = [z for z in glob.glob(os.path.join(dest, "**", "*.zip"), recursive=True) if z not in done]
        if not zips:
            break
        for z in zips:
            print(f"unzip {z}", flush=True)
            try:
                with zipfile.ZipFile(z) as zf:
                    zf.extractall(os.path.dirname(z))
            except zipfile.BadZipFile:
                subprocess.run(["unzip", "-o", "-q", z, "-d", os.path.dirname(z)], check=False)
            done.add(z)
    return dest


def show_tree(root, max_depth=3):
    for dirpath, dirnames, filenames in os.walk(root):
        depth = dirpath[len(root):].count(os.sep)
        if depth <= max_depth:
            print(f"{'  ' * depth}{os.path.basename(dirpath)}/ ({len(dirnames)} dirs, {len(filenames)} files)")


@app.function(image=image, cpu=2.0, memory=4096, timeout=3 * 3600)
def extract_full_test() -> str:
    import pandas as pd
    os.makedirs(WORK, exist_ok=True)
    found = {}
    for getter in (get_from_github, get_from_nasa):
        try:
            root = getter()
            found = find_full_test_dirs(root)
            print(f"{getter.__name__}: found {len(found)} full-test bearings", flush=True)
            if len(found) == len(TEST_BEARINGS):
                break
            show_tree(root)
        except Exception as e:                       # try the next source
            print(f"{getter.__name__} failed: {e!r}", flush=True)
    if len(found) != len(TEST_BEARINGS):
        raise RuntimeError(f"Full_Test_Set not found completely: {sorted(found)}")

    rows = []
    for name in TEST_BEARINGS:
        files = sorted(glob.glob(os.path.join(found[name], "acc_*.csv")), key=numeric_key)
        n = len(files)
        cond = int(name[7])
        for k, f in enumerate(files, start=1):
            df = pd.read_csv(f, header=None, sep=None, engine="python")
            feats = snapshot_features(df.iloc[:, 4].values, df.iloc[:, 5].values)
            t_h = (k - 1) * SNAPSHOT_S / 3600.0
            rul_h = (n - k) * SNAPSHOT_S / 3600.0
            rows.append(dict(dataset="PRONOSTIA", bearing=name, condition=cond, split="full_test",
                             k=k, t_h=t_h, rul_h=rul_h, life_h=t_h + rul_h, **feats))
        print(f"{name}: {n} snapshots, life = {(n - 1) * SNAPSHOT_S / 3600:.2f} h", flush=True)
    return pd.DataFrame(rows).to_csv(index=False)


@app.local_entrypoint()
def main(out: str = "results_fuzzy"):
    import numpy as np
    import pandas as pd
    os.makedirs(out, exist_ok=True)
    full = pd.read_csv(io.StringIO(extract_full_test.remote()))
    path = os.path.join(out, "pronostia_full_snapshots.csv")
    full.to_csv(path, index=False)
    print(f"saved {path} ({len(full)} snapshots)")

    trunc_path = os.path.join(out, "pronostia_snapshots.csv")
    if os.path.exists(trunc_path):
        tr = pd.read_csv(trunc_path)
        tr = tr[tr.split == "truncated"]
        print("\n== Check against the truncated recordings")
        rows = []
        for b in sorted(full.bearing.unique()):
            f, t = full[full.bearing == b].sort_values("k"), tr[tr.bearing == b].sort_values("k")
            n_ov = min(len(f), len(t))
            same = np.allclose(f.rms_h.values[:n_ov], t.rms_h.values[:n_ov], rtol=1e-6, atol=1e-9)
            rows.append(dict(bearing=b, n_full=len(f), n_truncated=len(t),
                             extra_snapshots=len(f) - len(t),
                             expected_from_ground_truth=PRON_TEST_RUL_S[b] / SNAPSHOT_S,
                             overlap_identical=same))
        print(pd.DataFrame(rows).to_string(index=False))
    print("\n== Done. Next: python step2_indicators.py, then python step6_pronostia.py --test full_test")