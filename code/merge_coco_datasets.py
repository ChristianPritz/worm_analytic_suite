#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Sep 18 16:53:53 2026

@author: wormulon
"""

import json
from pathlib import Path
from copy import deepcopy


def merge_coco_datasets(
    image_folder: str,
    json_files: list[str],
    output_filename: str,
):
    """
    Merge multiple COCO annotation files into a single COCO dataset.

    The input datasets are cleaned before merging:

    1. Images whose file_name cannot be found in image_folder are removed.
    2. Annotations referring to removed/non-existent images are removed.
    3. Images are considered identical based on their `file_name`.
       Duplicate images are merged only once.
    4. Image IDs are remapped to globally unique IDs.
    5. Annotation IDs are remapped to globally unique IDs.
    6. Categories are merged by category name and category IDs are remapped.
    7. All other annotation fields are preserved.

    Parameters
    ----------
    image_folder : str
        Folder containing the actual image files.

    json_files : list[str]
        List of COCO JSON files to merge.

    output_filename : str
        Path of the resulting merged COCO JSON file.

    Returns
    -------
    dict
        The merged COCO dictionary.

    Example
    -------
    merged = merge_coco_datasets(
        image_folder="/data/images",
        json_files=[
            "/data/dataset1.json",
            "/data/dataset2.json",
            "/data/dataset3.json",
        ],
        output_filename="/data/merged.json",
    )
    """

    image_folder = Path(image_folder)
    output_filename = Path(output_filename)

    if not image_folder.exists():
        raise FileNotFoundError(
            f"Image folder does not exist: {image_folder}"
        )

    if not image_folder.is_dir():
        raise NotADirectoryError(
            f"Image folder is not a directory: {image_folder}"
        )

    if not json_files:
        raise ValueError("json_files must contain at least one JSON file.")

    # ------------------------------------------------------------------
    # Helper: check whether an image exists
    # ------------------------------------------------------------------

    def image_exists(file_name):
        """
        Check whether an image referenced by COCO `file_name` exists.

        COCO file names are normally relative paths. Therefore:
            image_folder / file_name

        is checked first.

        Path separators are normalized to the local OS.
        """

        if not file_name:
            return False

        # COCO normally uses "/" even on Windows.
        normalized_name = str(file_name).replace("\\", "/")

        candidate = image_folder.joinpath(*normalized_name.split("/"))

        return candidate.is_file()

    # ------------------------------------------------------------------
    # Load and clean all datasets first
    # ------------------------------------------------------------------

    cleaned_datasets = []

    for json_file in json_files:

        json_path = Path(json_file)

        if not json_path.exists():
            raise FileNotFoundError(
                f"COCO JSON file does not exist: {json_path}"
            )

        print("\n" + "=" * 70)
        print(f"Loading: {json_path}")
        print("=" * 70)

        with open(json_path, "r", encoding="utf-8") as f:
            coco = json.load(f)

        if not isinstance(coco, dict):
            raise ValueError(
                f"Invalid COCO JSON structure in {json_path}"
            )

        images = coco.get("images", [])
        annotations = coco.get("annotations", [])
        categories = coco.get("categories", [])

        print(f"Original images:      {len(images)}")
        print(f"Original annotations: {len(annotations)}")

        # --------------------------------------------------------------
        # Clean images
        # --------------------------------------------------------------

        valid_images = []
        valid_image_ids = set()

        missing_images = 0

        for image in images:

            if "id" not in image:
                print(
                    "[WARNING] Image without ID encountered. "
                    "Removing image."
                )
                missing_images += 1
                continue

            file_name = image.get("file_name")

            if not image_exists(file_name):
                print(
                    f"[REMOVE IMAGE] "
                    f"id={image.get('id')} "
                    f"file_name={file_name}"
                )
                missing_images += 1
                continue

            valid_images.append(deepcopy(image))
            valid_image_ids.add(image["id"])

        # --------------------------------------------------------------
        # Clean annotations
        # --------------------------------------------------------------

        valid_annotations = []
        removed_annotations = 0

        for annotation in annotations:

            image_id = annotation.get("image_id")

            if image_id not in valid_image_ids:
                print(
                    f"[REMOVE ANNOTATION] "
                    f"id={annotation.get('id')} "
                    f"image_id={image_id}"
                )
                removed_annotations += 1
                continue

            valid_annotations.append(deepcopy(annotation))

        print(f"Valid images:         {len(valid_images)}")
        print(f"Missing images:       {missing_images}")
        print(f"Valid annotations:    {len(valid_annotations)}")
        print(f"Removed annotations:  {removed_annotations}")

        cleaned_datasets.append({
            "images": valid_images,
            "annotations": valid_annotations,
            "categories": deepcopy(categories),
        })

    # ==================================================================
    # MERGING
    # ==================================================================

    merged = {
        "images": [],
        "annotations": [],
        "categories": [],
    }

    # ------------------------------------------------------------------
    # Category handling
    #
    # Categories are identified by name.
    #
    # Example:
    #
    # Dataset A:
    #   id=1, name="person"
    #
    # Dataset B:
    #   id=7, name="person"
    #
    # Both become one category in the merged dataset.
    # ------------------------------------------------------------------

    category_name_to_id = {}
    next_category_id = 1

    # ------------------------------------------------------------------
    # Image handling
    #
    # Identity = file_name
    #
    # This means:
    #
    # Dataset 1:
    #   id=10, file_name="images/cat.jpg"
    #
    # Dataset 2:
    #   id=42, file_name="images/cat.jpg"
    #
    # become ONE image.
    # ------------------------------------------------------------------

    image_name_to_id = {}
    next_image_id = 1

    # ------------------------------------------------------------------
    # Annotation handling
    # ------------------------------------------------------------------

    next_annotation_id = 1

    total_duplicate_images = 0

    # ------------------------------------------------------------------
    # Process every cleaned dataset
    # ------------------------------------------------------------------

    for dataset_index, dataset in enumerate(cleaned_datasets, start=1):

        print("\n" + "-" * 70)
        print(f"Merging dataset {dataset_index}/{len(cleaned_datasets)}")
        print("-" * 70)

        old_image_id_to_new_image_id = {}

        # ==============================================================
        # 1. Categories
        # ==============================================================

        old_category_id_to_new_category_id = {}

        for category in dataset["categories"]:

            if "id" not in category:
                print(
                    "[WARNING] Category without ID encountered. "
                    "Skipping category."
                )
                continue

            old_category_id = category["id"]
            category_name = category.get("name")

            # Use category name as identity.
            category_key = category_name

            if category_key not in category_name_to_id:

                new_category_id = next_category_id
                next_category_id += 1

                category_name_to_id[category_key] = new_category_id

                new_category = deepcopy(category)
                new_category["id"] = new_category_id

                merged["categories"].append(new_category)

            old_category_id_to_new_category_id[
                old_category_id
            ] = category_name_to_id[category_key]

        # ==============================================================
        # 2. Images
        # ==============================================================

        for image in dataset["images"]:

            old_image_id = image["id"]
            file_name = image["file_name"]

            # Normalize path separators so that:
            #
            # images/foo.jpg
            #
            # and
            #
            # images\foo.jpg
            #
            # are treated as the same image.
            normalized_file_name = str(file_name).replace("\\", "/")

            if normalized_file_name in image_name_to_id:

                # Image already exists in an earlier dataset.
                new_image_id = image_name_to_id[normalized_file_name]

                total_duplicate_images += 1

            else:

                new_image_id = next_image_id
                next_image_id += 1

                image_name_to_id[normalized_file_name] = new_image_id

                new_image = deepcopy(image)
                new_image["id"] = new_image_id

                # Normalize file_name in the output.
                new_image["file_name"] = normalized_file_name

                merged["images"].append(new_image)

            # Important:
            # Even if this image was a duplicate, annotations from
            # this dataset must point to the already-existing image ID.
            old_image_id_to_new_image_id[
                old_image_id
            ] = new_image_id

        # ==============================================================
        # 3. Annotations
        # ==============================================================

        for annotation in dataset["annotations"]:

            old_image_id = annotation["image_id"]

            # This should normally always succeed because annotations
            # were cleaned above, but keep the check for robustness.
            if old_image_id not in old_image_id_to_new_image_id:
                print(
                    f"[WARNING] Annotation {annotation.get('id')} "
                    f"references unknown image ID {old_image_id}. "
                    f"Skipping."
                )
                continue

            new_annotation = deepcopy(annotation)

            # ----------------------------------------------------------
            # New globally unique annotation ID
            # ----------------------------------------------------------

            new_annotation["id"] = next_annotation_id
            next_annotation_id += 1

            # ----------------------------------------------------------
            # Remap image ID
            # ----------------------------------------------------------

            new_annotation["image_id"] = (
                old_image_id_to_new_image_id[old_image_id]
            )

            # ----------------------------------------------------------
            # Remap category ID
            # ----------------------------------------------------------

            old_category_id = annotation.get("category_id")

            if old_category_id in old_category_id_to_new_category_id:

                new_annotation["category_id"] = (
                    old_category_id_to_new_category_id[
                        old_category_id
                    ]
                )

            else:
                print(
                    f"[WARNING] Annotation "
                    f"{annotation.get('id')} references category "
                    f"{old_category_id}, which does not exist in "
                    f"the dataset categories. Skipping annotation."
                )
                continue

            # ----------------------------------------------------------
            # Preserve everything else exactly as supplied.
            #
            # For example:
            #
            # {
            #     "bbox": [...],
            #     "area": ...,
            #     "iscrowd": 0,
            #     "score": ...,
            #     "segmentation": [...],
            #     "keypoints": [...],
            #     "num_keypoints": ...
            # }
            # ----------------------------------------------------------

            merged["annotations"].append(new_annotation)

    # ==================================================================
    # Save
    # ==================================================================

    output_filename.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(output_filename, "w", encoding="utf-8") as f:
        json.dump(
            merged,
            f,
            indent=4,
            ensure_ascii=False
        )

    # ==================================================================
    # Summary
    # ==================================================================

    print("\n" + "=" * 70)
    print("COCO MERGE COMPLETE")
    print("=" * 70)

    print(f"Input datasets:       {len(json_files)}")
    print(f"Merged images:        {len(merged['images'])}")
    print(f"Duplicate images:     {total_duplicate_images}")
    print(f"Merged annotations:    {len(merged['annotations'])}")
    print(f"Merged categories:     {len(merged['categories'])}")
    print(f"Output:               {output_filename}")
    print("=" * 70)

    return merged