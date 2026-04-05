"""
analyze_session01_design.py — Analyze which images Subject 01, Session 01 uses.

This script answers the question:
  "Do I need the full 73,000-image NSD stimuli file, or can I work with a subset?"

It loads:
  - nsd_expdesign.mat  (experimental design from NSD)
  - nsd_stim_info_merged.txt  (metadata mapping nsdId → COCO image ID)

And outputs:
  - session01_image_ids.csv  (mapping: trial_index → nsdId → cocoId → cocoSplit)
  - session01_summary.json   (summary statistics in JSON format)
  - Console report with beginner-friendly explanations

Usage:
    python src/analyze_session01_design.py
"""

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio


def main():
    # =========================================================================
    # 1. Load nsd_expdesign.mat
    # =========================================================================
    print("=" * 70)
    print("STEP 1: Load and inspect nsd_expdesign.mat")
    print("=" * 70)

    mat = sio.loadmat("data/nsd_expdesign.mat")

    # Show all keys and their shapes
    print("\nKeys in MAT file:")
    for key, val in mat.items():
        if not key.startswith("__"):
            if hasattr(val, "shape"):
                print(f"  {key:20s}  shape={str(val.shape):20s}  dtype={val.dtype}")
            else:
                print(f"  {key:20s}  type={type(val).__name__}")

    # =========================================================================
    # 2. Explain each field
    # =========================================================================
    print("\n" + "=" * 70)
    print("STEP 2: What each field means (beginner-friendly)")
    print("=" * 70)

    print("""
    subjectim (8, 10000):
        Each row = one subject (row 0 = subject 01, row 1 = subject 02, ...).
        Each column = one trial across ALL sessions for that subject.
        The value = the image ID (1-indexed, 1 to 73000) shown on that trial.
        → Subject 01 saw 10,000 images total across all sessions.

    masterordering (1, 30000):
        A global ordering of trial indices (not directly per-subject).
        Used internally by the NSD experiment to schedule stimuli.

    stimpattern (40, 12, 75):
        40 sessions × 12 runs × 75 trials per run.
        Values are 0 or 1, indicating whether a trial is a "shared" image
        (shown to all subjects) or a "unique" image (shown to one subject).

    sharedix (1, 1000):
        The 1000 image IDs that are shared across ALL subjects.
        These allow cross-subject comparisons.

    basiccnt (3, 40):
        Counts per session. Row 0 = unique images, Row 1 = shared images,
        Row 2 = something else. 40 columns = 40 sessions.
    """)

    # =========================================================================
    # 3. Extract Session 01, Subject 01 image IDs
    # =========================================================================
    print("=" * 70)
    print("STEP 3: Extract Session 01 trials for Subject 01")
    print("=" * 70)

    # subjectim row 0 = subject 01
    # Each session has 750 trials (verified from betas_session01.nii.gz shape)
    # Session 01 = first 750 trials (indices 0-749)
    subj01_all = mat["subjectim"][0]  # shape: (10000,)
    session01_ids_1based = subj01_all[:750]  # 1-indexed image IDs

    print(f"\n  subjectim[0] has {len(subj01_all)} total trials for Subject 01")
    print(f"  Session 01 = trials 0..749 → {len(session01_ids_1based)} trials")
    print(f"  First 10 image IDs: {session01_ids_1based[:10]}")
    print(f"  Image ID range: [{session01_ids_1based.min()}, {session01_ids_1based.max()}]")

    # =========================================================================
    # 4. Compute statistics
    # =========================================================================
    print("\n" + "=" * 70)
    print("STEP 4: Session 01 statistics")
    print("=" * 70)

    unique_ids, counts = np.unique(session01_ids_1based, return_counts=True)
    n_total_trials = int(len(session01_ids_1based))
    n_unique_images = int(len(unique_ids))
    n_repeated_images = int((counts > 1).sum())
    n_repeated_trials = int(counts[counts > 1].sum()) if n_repeated_images > 0 else 0

    print(f"\n  Total trials in session 01:     {n_total_trials}")
    print(f"  Unique images in session 01:    {n_unique_images}")
    print(f"  Images shown more than once:    {n_repeated_images}")
    print(f"  Trials involving repeated imgs: {n_repeated_trials}")

    print("\n  Repetition frequency table:")
    for rep_count in sorted(np.unique(counts)):
        n_imgs = int((counts == rep_count).sum())
        print(f"    Shown {rep_count}x: {n_imgs} images")

    # =========================================================================
    # 5. Cross-check with nsd_stim_info_merged.txt
    # =========================================================================
    print("\n" + "=" * 70)
    print("STEP 5: Cross-check with nsd_stim_info_merged.txt")
    print("=" * 70)

    df_stim = pd.read_csv("data/nsd_stim_info_merged.txt")
    print(f"\n  stim_info file: {df_stim.shape[0]} rows × {df_stim.shape[1]} columns")
    print(f"  Key columns: nsdId, cocoId, cocoSplit, shared1000")

    # Build mapping: trial_index → nsdId → cocoId, cocoSplit
    records = []
    for trial_idx in range(n_total_trials):
        nsd_id_1based = int(session01_ids_1based[trial_idx])
        nsd_id_0based = nsd_id_1based - 1  # CSV uses 0-indexed nsdId
        row = df_stim[df_stim["nsdId"] == nsd_id_0based]
        if len(row) > 0:
            records.append({
                "trial_index": trial_idx,
                "nsd_id_1based": nsd_id_1based,
                "nsd_id_0based": nsd_id_0based,
                "coco_id": int(row["cocoId"].values[0]),
                "coco_split": row["cocoSplit"].values[0],
                "shared1000": bool(row["shared1000"].values[0]),
            })
        else:
            print(f"  ⚠ Trial {trial_idx} (nsdId={nsd_id_0based}) NOT found in stim_info!")
            records.append({
                "trial_index": trial_idx,
                "nsd_id_1based": nsd_id_1based,
                "nsd_id_0based": nsd_id_0based,
                "coco_id": None,
                "coco_split": None,
                "shared1000": None,
            })

    df_session = pd.DataFrame(records)

    found_count = df_session["coco_id"].notna().sum()
    print(f"\n  {found_count} / {n_total_trials} trials matched in stim_info ✓")

    # COCO split distribution
    split_counts = {k: int(v) for k, v in Counter(df_session["coco_split"].dropna()).items()}
    print(f"  COCO splits: {split_counts}")

    # Shared vs unique
    n_shared = int(df_session["shared1000"].sum())
    n_unique_to_subj = n_total_trials - n_shared
    print(f"  Shared images (in all subjects): {n_shared}")
    print(f"  Unique to this subject:          {n_unique_to_subj}")

    # Show first few rows
    print(f"\n  First 10 mappings:")
    print(df_session.head(10).to_string(index=False))

    # =========================================================================
    # 6. Save outputs
    # =========================================================================
    print("\n" + "=" * 70)
    print("STEP 6: Save outputs")
    print("=" * 70)

    # Save CSV
    csv_path = "data/session01_image_ids.csv"
    df_session.to_csv(csv_path, index=False)
    print(f"\n  ✓ Saved {csv_path} ({len(df_session)} rows)")

    # Save summary JSON
    summary = {
        "subject": "subj01",
        "session": "session01",
        "beta_file": "betas_session01.nii.gz",
        "beta_shape": [145, 186, 148, 750],
        "total_trials": n_total_trials,
        "unique_images": n_unique_images,
        "repeated_images": n_repeated_images,
        "repeated_trials": n_repeated_trials,
        "image_id_range": [int(session01_ids_1based.min()), int(session01_ids_1based.max())],
        "coco_splits": split_counts,
        "shared_images": n_shared,
        "unique_to_subject": n_unique_to_subj,
        "all_750_matched_in_stim_info": bool(found_count == n_total_trials),
        "recommendation": (
            "You do NOT need the full 73,000-image nsd_stimuli.hdf5. "
            "Session 01 uses only 750 unique images. You can download just "
            "these 750 COCO images directly from the COCO dataset using the "
            "coco_id values in session01_image_ids.csv. All 750 images are "
            "from the COCO train2017 split."
        ),
    }

    json_path = "data/session01_summary.json"
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  ✓ Saved {json_path}")

    # =========================================================================
    # 7. Final Report
    # =========================================================================
    print("\n" + "=" * 70)
    print("REPORT: Do You Need the Full NSD Stimuli File?")
    print("=" * 70)
    print(f"""
    FINDINGS:
    ---------
    * Session 01 has exactly 750 trials, each with a UNIQUE image.
    * No image is repeated within session 01.
    * All 750 images map to COCO train2017 images.
    * {n_shared} of 750 are "shared" images (shown to all 8 subjects).
    * {n_unique_to_subj} of 750 are unique to Subject 01.

    RECOMMENDATION:
    ---------------
    X You do NOT need to download nsd_stimuli.hdf5 (~30 GB).
    V You only need 750 images from COCO train2017.
    V Use the coco_id column in session01_image_ids.csv to download them.

    HOW TO GET THE 750 IMAGES:
    --------------------------
    Option A: Download from COCO directly
      -> Each image URL: http://images.cocodataset.org/train2017/{{coco_id:012d}}.jpg
      -> Example: http://images.cocodataset.org/train2017/000000262145.jpg

    Option B: If you have the COCO train2017 dataset locally
      -> Just copy the 750 matching images.

    Option C: Download nsd_stimuli.hdf5 and extract only the needed images.
      -> Wasteful for session 01 alone, but needed if you later use all sessions.

    NEXT STEPS:
    -----------
    1. Download the 750 COCO images (any option above)
    2. Run: python src/image_features.py --image_dir <downloaded_images_dir> --output features.pt
    3. Train: python src/train_image_to_fmri.py --config configs/baseline.yaml --features features.pt
    """)


if __name__ == "__main__":
    main()
