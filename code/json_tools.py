#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Mar  4 16:56:24 2026

@author: wormulon
"""
import os
import json
import shutil
import csv


def rename_coco_images(
    coco_json_path: str,
    images_dir: str,
    replacement_dict: dict,
    csv_path: str = None,
    csv_column_index: int = 2,  # column 3 (0-based indexing)
    dry_run: bool = False
):
    """
    Rename image files and update COCO JSON and optionally a CSV file.

    Parameters
    ----------
    coco_json_path : str
        Path to COCO JSON file
    images_dir : str
        Directory containing image files
    replacement_dict : dict
        Dictionary of {query_string: replacement_string}
    csv_path : str, optional
        Path to CSV file to update
    csv_column_index : int
        Column index containing filenames (default = 2 for column 3)
    dry_run : bool
        If True, only prints what would change
    """

    # =========================
    # ---- LOAD COCO JSON ----
    # =========================
    with open(coco_json_path, 'r') as f:
        coco_data = json.load(f)

    images = coco_data.get("images", [])
    rename_map = {}

    # ---- Compute new filenames ----
    for img in images:
        old_name = img["file_name"]
        new_name = old_name

        for query, replacement in replacement_dict.items():
            new_name = new_name.replace(query, replacement)

        if new_name != old_name:
            rename_map[old_name] = new_name

    if not rename_map:
        print("No filenames require renaming.")
    else:
        print(f"{len(rename_map)} files will be renamed.")

    # =========================
    # ---- SAFETY CHECKS ----
    # =========================
    new_names = list(rename_map.values())
    if len(new_names) != len(set(new_names)):
        raise ValueError("Collision detected: multiple files would get the same new name.")

    for new_name in new_names:
        if os.path.exists(os.path.join(images_dir, new_name)):
            raise ValueError(f"Target file already exists: {new_name}")

    # =========================
    # ---- RENAME FILES ----
    # =========================
    for old_name, new_name in rename_map.items():
        old_path = os.path.join(images_dir, old_name)
        new_path = os.path.join(images_dir, new_name)

        if not os.path.exists(old_path):
            print(f"WARNING: File missing on disk: {old_name}")
            continue

        print(f"{old_name}  -->  {new_name}")

        if not dry_run:
            shutil.move(old_path, new_path)

    # =========================
    # ---- UPDATE JSON ----
    # =========================
    for img in images:
        old_name = img["file_name"]
        if old_name in rename_map:
            img["file_name"] = rename_map[old_name]

    if not dry_run:
        json_backup = coco_json_path.replace(".json", "_backup.json")
        shutil.copy(coco_json_path, json_backup)

        with open(coco_json_path, 'w') as f:
            json.dump(coco_data, f, indent=4)

        print(f"JSON updated. Backup saved to: {json_backup}")

    # =========================
    # ---- UPDATE CSV ----
    # =========================
    if csv_path is not None:
        print("\nUpdating CSV...")

        updated_rows = []

        with open(csv_path, 'r', newline='') as csvfile:
            reader = csv.reader(csvfile)
            rows = list(reader)

        for row in rows:
            if len(row) > csv_column_index:
                old_name = row[csv_column_index]
                new_name = old_name

                for query, replacement in replacement_dict.items():
                    new_name = new_name.replace(query, replacement)

                if new_name != old_name:
                    print(f"CSV: {old_name}  -->  {new_name}")
                    row[csv_column_index] = new_name

            updated_rows.append(row)

        if not dry_run:
            csv_backup = csv_path.replace(".csv", "_backup.csv")
            shutil.copy(csv_path, csv_backup)

            with open(csv_path, 'w', newline='') as csvfile:
                writer = csv.writer(csvfile)
                writer.writerows(updated_rows)

            print(f"CSV updated. Backup saved to: {csv_backup}")

    print("\nDone.")