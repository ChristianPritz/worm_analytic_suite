import os, json, cv2, csv, sys, platform
import tkinter as tk
from tkinter import ttk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from skimage.morphology import skeletonize
import networkx as nx
from networkx.exception import NetworkXNoPath
from skimage.draw import polygon as sk_polygon
from IPython import embed
from scipy.ndimage import gaussian_filter1d


def get_worm_centerline(poly, plot=False, padding=10):
    """
    Extract centerline from an open or closed worm polygon.

    Parameters:
    - poly: Nx2 array of xy points (polygon of worm outline)
    - plot: bool, if True plot polygon and centerline
    - padding: int, pixels to pad around polygon in mask

    Returns:
    - centerline: Mx2 array of xy coords along centerline
    - length: float, length of centerline in pixels
    """

    def convert2array(plist):
        print("THIS IS NOT A NP.ARRAY!!!!!!!!!!!!!!!!!!!!")
        worm = np.empty((int(len(plist) / 2), 2))
        w = np.asarray(plist)
        worm[:, 0] = w[np.arange(0, len(plist), 2)]
        worm[:, 1] = w[np.arange(1, len(plist), 2)]
        return worm

    if isinstance(poly, list):
        poly = convert2array(poly)

    poly = np.array(poly)

    # 1. Close polygon if open
    if not np.array_equal(poly[0], poly[-1]):
        poly = np.vstack([poly, poly[0]])

    # Shift polygon coords to positive with padding
    min_xy = poly.min(axis=0) - padding
    poly_shifted = poly - min_xy

    # Define mask size with padding
    max_xy = poly_shifted.max(axis=0) + padding
    img_shape = (
        int(np.ceil(max_xy[1])) + 1,
        int(np.ceil(max_xy[0])) + 1,
    )  # rows, cols (y,x)

    # 2. Create binary mask by rasterizing polygon
    rr, cc = sk_polygon(poly_shifted[:, 1], poly_shifted[:, 0], img_shape)
    mask = np.zeros(img_shape, dtype=np.uint8)
    mask[rr, cc] = 1
    area = np.sum(mask)

    # 3. Morphological close to clean mask
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # 4. Skeletonize mask (convert to boolean)
    skeleton = skeletonize(mask > 0)

    # 5. Build graph from skeleton pixels
    G = nx.Graph()
    ys, xs = np.where(skeleton)
    pixels = list(zip(xs, ys))
    for x, y in pixels:
        G.add_node((x, y))
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                if dx == 0 and dy == 0:
                    continue
                neighbor = (x + dx, y + dy)
                if neighbor in G.nodes:
                    G.add_edge((x, y), neighbor)

    # 6. Find endpoints (nodes with degree 1)
    endpoints = [n for n, d in G.degree() if d == 1]

    if len(endpoints) < 2:
        raise ValueError("Could not find two endpoints in skeleton.")

    # If more than 2 endpoints, pick farthest apart
    if len(endpoints) > 2:
        max_dist = 0
        for i in range(len(endpoints)):
            for j in range(i + 1, len(endpoints)):
                dist = np.linalg.norm(
                    np.array(endpoints[i]) - np.array(endpoints[j])
                )
                if dist > max_dist:
                    max_dist = dist
                    end1, end2 = endpoints[i], endpoints[j]
    else:
        end1, end2 = endpoints

    # 7. Shortest path = centerline

    # 7. Try to find shortest path = centerline
    try:
        path = nx.shortest_path(G, source=end1, target=end2)
    except NetworkXNoPath:
        print(
            f"⚠️ No path between {end1} and {end2}. Trying fallback method..."
        )

        # Fallback: use the longest shortest path among all endpoint pairs
        fallback_path = []
        max_len = 0
        for i in range(len(endpoints)):
            for j in range(i + 1, len(endpoints)):
                try:
                    p = nx.shortest_path(
                        G, source=endpoints[i], target=endpoints[j]
                    )
                    if len(p) > max_len:
                        max_len = len(p)
                        fallback_path = p
                except NetworkXNoPath:
                    continue

        if not fallback_path:
            raise ValueError(
                f"No connected path found in skeleton for polygon."
            )
        path = fallback_path

    centerline = np.array(path)
    # Shift back to original coordinate system
    centerline = centerline + min_xy[::-1]  # note: (x,y) vs (row,col)
    # centerline is currently (x,y) but path nodes are (x,y) with y=row, x=col

    # Correct order of coordinates to xy (flip axis)
    centerline_xy = centerline[:, [0, 1]]  # x,y

    # 8. Calculate length along centerline
    diffs = np.diff(centerline_xy, axis=0)
    segment_lengths = np.linalg.norm(diffs, axis=1)
    length = np.sum(segment_lengths)

    dx = np.min(poly[:, 0]) - padding / 2
    dy = np.min(poly[:, 1]) - padding / 2
    ex = np.min(centerline_xy[:, 0]) - padding
    ey = np.min(centerline_xy[:, 1]) - padding

    print(dx, dy)
    centerline_xy = (
        centerline
        + np.tile([dx, dy], (centerline_xy.shape[0], 1))
        - np.tile([ex, ey], (centerline_xy.shape[0], 1))
    )

    # Plot if requested
    if plot:
        plt.figure(figsize=(8, 6))
        plt.plot(poly[:, 0], poly[:, 1], "b-", label="Worm outline")
        plt.plot(
            centerline_xy[:, 0],
            centerline_xy[:, 1],
            "r-",
            linewidth=2,
            label="Centerline",
        )
        plt.axis("equal")
        plt.legend()
        plt.title(f"Worm centerline length: {length:.2f} px")
        plt.show()

    return centerline_xy, length, area


def merge_annotation_folder(
    anno_dir, color_csv, output_point_csv, output_area_json
):
    """
    Merges all annotation CSV and JSON files in a folder and saves them as single combined files.
    Cleans up the JSON files using global class mapping.
    """
    all_points = []
    all_json = {
        "images": [],
        "annotations": [],
        "categories": [],  # Will be overwritten during cleanup
    }
    image_id = 1
    annotation_id = 1

    # Temporary directory to hold cleaned JSONs
    cleaned_jsons = []

    # Process files
    for file in os.listdir(anno_dir):
        full_path = os.path.join(anno_dir, file)

        if file.endswith(".csv"):
            df = pd.read_csv(full_path, header=None)
            all_points.append(df)

        elif file.endswith(".json"):
            # Clean JSON in-place
            class_clean_up(full_path, color_csv)
            with open(full_path, "r") as f:
                data = json.load(f)

            img_id_map = {}
            for img in data.get("images", []):
                new_img = img.copy()
                new_img["id"] = image_id
                img_id_map[img["id"]] = image_id
                all_json["images"].append(new_img)
                image_id += 1

            for ann in data.get("annotations", []):
                new_ann = ann.copy()
                new_ann["id"] = annotation_id
                new_ann["image_id"] = img_id_map[ann["image_id"]]
                all_json["annotations"].append(new_ann)
                annotation_id += 1

            # Overwrite categories later, just pick one from last cleaned JSON
            all_json["categories"] = data.get("categories", [])

    # Save merged CSV
    if all_points:
        merged_df = pd.concat(all_points, ignore_index=True)
        merged_df.to_csv(output_point_csv, header=False, index=False)

    # Save merged JSON
    with open(output_area_json, "w") as f:
        json.dump(all_json, f, indent=2)

    print(f"✅ Merged CSV saved to: {output_point_csv}")
    print(f"✅ Merged JSON saved to: {output_area_json}")


def class_clean_up(json_path, csv_path, output_path=None):
    """
    Syncs class IDs in a COCO-style JSON annotation file with global IDs from a CSV file.
    Preserves class names and updates both 'annotations' and 'categories' sections.

    Parameters:
        json_path (str): Path to the JSON annotation file.
        csv_path (str): Path to the CSV file containing class names and global IDs.
        output_path (str, optional): Path to save the corrected JSON. If None, overwrites input JSON.
    """
    # Load CSV and create name → global ID mapping
    class_df = pd.read_csv(csv_path, header=None)
    name_to_id = dict(zip(class_df[0], class_df[4]))

    # Load JSON
    with open(json_path, "r") as f:
        data = json.load(f)

    # Build name → original ID mapping from JSON
    original_id_to_name = {
        cat["id"]: cat["name"] for cat in data.get("categories", [])
    }
    name_to_original_id = {v: k for k, v in original_id_to_name.items()}

    # Update 'annotations' with new global IDs
    for ann in data.get("annotations", []):
        old_id = ann["category_id"]
        class_name = original_id_to_name.get(old_id)
        if class_name in name_to_id:
            ann["category_id"] = name_to_id[class_name]
        else:
            print(
                f"⚠️ Warning: Class name '{class_name}' not found in CSV. Skipping."
            )

    # Rebuild 'categories' with correct IDs
    updated_categories = []
    used_names = set()
    for class_name, global_id in name_to_id.items():
        if class_name not in used_names:
            updated_categories.append(
                {"id": int(global_id), "name": class_name, "supercategory": ""}
            )
            used_names.add(class_name)

    data["categories"] = updated_categories

    # Save corrected JSON
    save_path = output_path if output_path else json_path
    with open(save_path, "w") as f:
        json.dump(data, f, indent=2)

    print(f"✅ Class cleanup completed and saved to: {save_path}")


def transform_single_segmentation(segmentation, params):
    """
    Smooth and interpolate a single COCO polygon segmentation.

    Parameters
    ----------
    segmentation : list
        COCO polygon segmentation:
        [
            [x1, y1, x2, y2, ..., xn, yn],   # polygon 1
            [x1, y1, x2, y2, ..., xn, yn],   # polygon 2 (optional)
        ]

    params : dict
        {
            "smoothing": {
                "enabled": True,
                "sigma": 2.0
            },
            "interpolation": {
                "mode": "fixed_points",   # "fixed_points" or "fixed_density"
                "num_points": 200,
                "density": 0.1
            }
        }

    Returns
    -------
    list
        Transformed segmentation (same COCO format)
    """

    if not isinstance(segmentation, list):
        # RLE or invalid format — return unchanged
        return segmentation

    smoothing_enabled = params.get("smoothing", {}).get("enabled", False)
    sigma = params.get("smoothing", {}).get("sigma", 0.8)

    interp_mode = params.get("interpolation", {}).get("mode", "fixed_points")
    num_points = params.get("interpolation", {}).get("num_points", 200)
    density = params.get("interpolation", {}).get("density", 0.025)

    new_polygons = []

    for poly in segmentation:
        coords = np.array(poly).reshape(-1, 2)

        if len(coords) < 3:
            continue

        # Ensure closed polygon
        if not np.allclose(coords[0], coords[-1]):
            coords = np.vstack([coords, coords[0]])

        x = coords[:, 0]
        y = coords[:, 1]

        # ----------------------------
        # SMOOTHING
        # ----------------------------
        if smoothing_enabled:
            x = gaussian_filter1d(x, sigma=sigma, mode="wrap")
            y = gaussian_filter1d(y, sigma=sigma, mode="wrap")

        smoothed = np.column_stack([x, y])

        # ----------------------------
        # ARC LENGTH PARAMETRIZATION
        # ----------------------------
        deltas = np.diff(smoothed, axis=0)
        seg_lengths = np.sqrt((deltas**2).sum(axis=1))
        cumulative = np.insert(np.cumsum(seg_lengths), 0, 0)
        total_length = cumulative[-1]

        if total_length == 0:
            continue

        # ----------------------------
        # INTERPOLATION
        # ----------------------------
        if interp_mode == "fixed_points":
            target_n = num_points

        elif interp_mode == "fixed_density":
            target_n = max(int(total_length * density), 10)

        else:
            raise ValueError(
                "Interpolation mode must be 'fixed_points' or 'fixed_density'"
            )

        new_distances = np.linspace(0, total_length, target_n)

        new_x = np.interp(new_distances, cumulative, x)
        new_y = np.interp(new_distances, cumulative, y)

        new_coords = np.column_stack([new_x, new_y]).flatten().tolist()
        new_polygons.append(new_coords)

    return new_polygons


class AnnotationTool:
    def __init__(self, image_dir, point_csv, area_json, color_csv):

        # syncing the area data csv with global class ids........................
        # class_clean_up(area_json, color_csv)
        self.image_dir = image_dir
        self.point_csv_path = point_csv
        self.area_json_path = area_json

        print(point_csv)
        self.point_df = pd.read_csv(
            point_csv,
            header=None,
            names=["class", "x", "y", "image_name", "width", "height"],
        )
        self.point_df = self.point_df.astype({"x": float, "y": float})

        with open(area_json, "r") as f:
            self.area_data = json.load(f)

        self.ensure_keypoint_fields()

        with open(area_json, "r") as f:
            self.area_data = json.load(f)

        self.class_colors, self.class_names, self.class_ids = (
            self.load_colors_and_classes(color_csv)
        )

        # self.image_files = sorted(list(set(self.point_df['image_name'].tolist())))
        self.image_files = sorted(
            [img["file_name"] for img in self.area_data.get("images", [])]
        )

        self.current_index = 0
        self.selection_box = None
        self.root = tk.Tk()
        self.inspector = None
        self.inspector_canvas = None
        self.inspector_zoom = tk.DoubleVar(master=self.root, value=4.0)
        self.inspector_image = None
        self.root.title("Annotation Tool")

        self.screen_width = self.root.winfo_screenwidth()
        self.screen_height = self.root.winfo_screenheight()
        self.max_width = self.screen_width - 100
        self.max_height = self.screen_height - 150

        self.canvas = tk.Canvas(self.root)
        self.canvas.pack(fill=tk.BOTH, expand=True)

        # LEFT CLICK → Brush only
        # self.canvas.bind("<B1-Motion>", self.on_paint_motion)

        # RIGHT CLICK → Selection system

        if platform.system() == "Darwin":
            self.canvas.bind("<Button-2>", self.on_click)
            self.canvas.bind("<B2-Motion>", self.on_drag)
            self.canvas.bind("<ButtonRelease-2>", self.on_release)
        else:
            self.canvas.bind("<Button-3>", self.on_click)
            self.canvas.bind("<B3-Motion>", self.on_drag)
            self.canvas.bind("<ButtonRelease-3>", self.on_release)

        # Inspector window
        self.inspector_point_items = {}
        self.inspector_polygon_items = {}
        self.inspector_vertex_handles = {}
        self.inspector_active_selection = None
        self.inspector_dragging = False
        self.inspector_offset = (0, 0)
        self.inspector_scale = 1.0
        # ----------------------------------------
        # COCO keypoint support
        # ----------------------------------------
        self.num_supported_keypoints = 2
        self.keypoint_names = ["head", "tail"]

        # ----------------------------------------
        # New instance drawing state
        # ----------------------------------------
        self.creating_instance = False
        self.new_polygon = []
        self.new_polygon_preview = None
        self.new_polygon_items = []

        # ---- Brush State (must exist before bindings) ----
        self.brush_active = False
        self.brush_size = tk.IntVar(value=20)
        self.modified_pixels = set()
        # ----------------------------------------
        # Head/Tail annotation mode
        # ----------------------------------------
        self.add_keypoints_mode = False
        self.pending_keypoints = []
        self.annotating_ann_idx = None
        # ----------------------------------------
        # Keypoint editing
        # ----------------------------------------
        self.dragging_keypoint = None
        self.dragging = False

        # =============================
        # CONTROL PANEL (2 CLEAN ROWS)
        # =============================

        self.control_frame = tk.Frame(self.root)
        self.control_frame.pack(side=tk.BOTTOM, fill=tk.X)

        # -----------------------------
        # ROW 1 — Navigation + Class + Report
        # -----------------------------
        self.row1 = tk.Frame(self.control_frame)
        self.row1.pack(fill=tk.X, pady=4)

        self.prev_button = tk.Button(
            self.row1, text="Previous", command=self.prev_image
        )
        self.prev_button.pack(side=tk.LEFT, padx=5)

        self.next_button = tk.Button(
            self.row1, text="Next", command=self.next_image
        )
        self.next_button.pack(side=tk.LEFT, padx=5)

        self.image_name_label = tk.Label(self.row1, anchor=tk.W)
        self.image_name_label.pack(side=tk.LEFT, padx=(10, 5))
        self.image_name_label.bind("<Button-1>", self.copy_image_name)

        self.class_var = tk.StringVar(self.root)
        self.class_dropdown = tk.OptionMenu(
            self.row1,
            self.class_var,
            *self.class_colors.keys(),
            command=self.update_class,
        )
        self.class_dropdown.pack(side=tk.LEFT, padx=15)

        self.reporter_button = tk.Button(
            self.row1,
            text="Open Report",
            command=lambda: AnnotationReporter(self),
        )
        self.reporter_button.pack(side=tk.RIGHT, padx=5)

        # ---- is_crowd Toggle Button ----
        self.iscrowd_button = tk.Button(
            self.row1,
            text="is_crowd: -",
            command=self.toggle_iscrowd,
            bg="lightgrey",
        )
        self.iscrowd_button.pack(side=tk.LEFT, padx=10)

        # -----------------------------
        # ROW 2 — Brush + Transform + Save + Pixel Size + Exit
        # -----------------------------
        self.row2 = tk.Frame(self.control_frame)
        self.row2.pack(fill=tk.X, pady=4)

        # Brush Button
        self.brush_button = tk.Button(
            self.row2, text="Activate Brush", command=self.toggle_brush
        )
        self.brush_button.pack(side=tk.LEFT, padx=5)

        self.default_button_bg = self.brush_button.cget("bg")

        # Brush Slider
        self.brush_slider = tk.Scale(
            self.row2,
            from_=1,
            to=100,
            orient=tk.HORIZONTAL,
            label="Brush Size",
            variable=self.brush_size,
            length=180,
        )
        self.brush_slider.pack(side=tk.LEFT, padx=5)

        # Transform Button
        self.transform_button = tk.Button(
            self.row2, text="Transform", command=self.open_transform_dialog
        )
        self.transform_button.pack(side=tk.LEFT, padx=10)

        # Save Mask Button
        self.save_mask_button = tk.Button(
            self.row2, text="Save Mask", command=self.save_masked_image
        )
        self.save_mask_button.pack(side=tk.LEFT, padx=5)

        # Pixel Size
        self.pixelsize = 1.1374
        self.pixelsize_var = tk.StringVar(value=str(self.pixelsize))

        self.pixelsize_label = tk.Label(self.row2, text="Pixel size:")
        self.pixelsize_label.pack(side=tk.LEFT, padx=(15, 2))

        self.pixelsize_entry = tk.Entry(
            self.row2, textvariable=self.pixelsize_var, width=6
        )
        self.pixelsize_entry.pack(side=tk.LEFT)
        self.pixelsize_entry.bind("<Return>", self.update_pixelsize)

        # Dataset and instance actions
        self.new_instance_button = tk.Button(
            self.row2, text="New Instance", command=self.start_new_instance
        )
        self.new_instance_button.pack(side=tk.LEFT, padx=5)

        self.delete_button = tk.Button(
            self.row2, text="delete instance", command=self.delete_active_selection
        )
        self.delete_button.pack(side=tk.LEFT, padx=5)

        self.delete_image_button = tk.Button(
            self.row2, text="delete image", command=self.delete_current_image
        )
        self.delete_image_button.pack(side=tk.LEFT, padx=5)

        # Exit Button
        self.exit_button = tk.Button(
            self.row2, text="Exit", command=self.root.destroy
        )
        self.exit_button.pack(side=tk.RIGHT, padx=5)

        # Bind paint motion
        self.canvas.bind("<B1-Motion>", self.on_paint_motion)
        self.canvas.bind("<Motion>", self.preview_new_polygon)
        self.canvas.bind("<Button-1>", self.on_left_click)

        self.load_image()
        self.root.mainloop()

    def inspector_keypoint_click(self, event):

        if not self.add_keypoints_mode:
            return

        cx = self.inspector_canvas.canvasx(event.x)
        cy = self.inspector_canvas.canvasy(event.y)

        zoom = self.inspector_scale
        xoff, yoff = self.inspector_offset

        orig_x = cx / zoom + xoff
        orig_y = cy / zoom + yoff

        self.pending_keypoints.append((orig_x, orig_y))

        #
        # Draw temporary marker
        #

        self.draw_keypoint_marker(
            self.inspector_canvas,
            cx,
            cy,
            len(self.pending_keypoints) - 1,
            "yellow",
            tags=("temporary_keypoint",),
        )

        #
        # Finished?
        #

        if len(self.pending_keypoints) < 2:
            return

        ann = self.area_data["annotations"][self.annotating_ann_idx]

        self.set_annotation_keypoints(ann, self.pending_keypoints)

        self.save_annotations()

        self.add_keypoints_mode = False

        self.pending_keypoints = []

        self.annotating_ann_idx = None

        self.inspector.config(cursor="")

        self.refresh_both_windows(preserve_selection=True)

    def get_annotation_keypoints(self, ann):
        """
        Returns a list of keypoints.

        Output:
            [
                (x1, y1, v1),
                (x2, y2, v2),
                ...
            ]

        Missing keypoints are returned as None.
        """

        if "keypoints" not in ann:
            return [None] * self.num_supported_keypoints

        kp = ann["keypoints"]

        result = []

        for i in range(self.num_supported_keypoints):

            j = i * 3

            if j + 2 >= len(kp):
                result.append(None)
                continue

            x = kp[j]
            y = kp[j + 1]
            v = kp[j + 2]

            if v == 0:
                result.append(None)
            else:
                result.append((float(x), float(y), int(v)))

        return result

    def clear_annotation_keypoints(self, ann):

        ann["keypoints"] = [0.0, 0.0, 0, 0.0, 0.0, 0]

        ann["num_keypoints"] = 0

    def ensure_keypoint_fields(self):

        for ann in self.area_data["annotations"]:

            if "keypoints" not in ann:

                ann["keypoints"] = [0.0, 0.0, 0, 0.0, 0.0, 0]

            if "num_keypoints" not in ann:

                ann["num_keypoints"] = 0

    def set_annotation_keypoints(self, ann, keypoints):
        """
        keypoints:

        [
            (x, y),
            (x, y),
            ...
        ]

        None means "not labelled".
        """

        coco = []

        visible = 0

        for kp in keypoints:

            if kp is None:

                coco.extend([0.0, 0.0, 0])

            else:

                # get_annotation_keypoints() returns COCO-style (x, y, v)
                # triples, while newly placed/dragged points may be (x, y)
                # pairs.  Accept both and preserve an existing visibility flag.
                if len(kp) == 2:
                    x, y = kp
                    visibility = 2
                elif len(kp) == 3:
                    x, y, visibility = kp
                    visibility = int(visibility)
                else:
                    raise ValueError(
                        "A keypoint must be (x, y) or (x, y, visibility)"
                    )

                coco.extend([float(x), float(y), visibility])

                if visibility > 0:
                    visible += 1

        ann["keypoints"] = coco
        ann["num_keypoints"] = visible

    def draw_keypoint_marker(self, canvas, x, y, kp_idx, color, tags=()):
        """Draw a large, image-visible marker and return all its canvas items."""
        marker_tags = tuple(tags)

        if kp_idx == 0:  # head: cross/plus
            radius = 11
            return [
                canvas.create_line(
                    x - radius, y, x + radius, y,
                    fill=color, width=4, tags=marker_tags,
                ),
                canvas.create_line(
                    x, y - radius, x, y + radius,
                    fill=color, width=4, tags=marker_tags,
                ),
            ]

        # tail: large unfilled circle.  The empty fill lets the image show
        # through, which is the useful equivalent of transparency in Tk Canvas.
        radius = 12
        return [
            canvas.create_oval(
                x - radius, y - radius, x + radius, y + radius,
                fill="", outline=color, width=4, tags=marker_tags,
            )
        ]

    def on_left_click(self, event):

        if self.creating_instance:
            self.add_polygon_vertex(event)
            return

    def preview_new_polygon(self, event):

        if not self.creating_instance:
            return

        self.redraw_new_polygon()

        if len(self.new_polygon) == 0:
            return

        x0, y0 = self.new_polygon[-1]

        self.canvas.create_line(
            x0 * self.scale_factor,
            y0 * self.scale_factor,
            event.x,
            event.y,
            fill="yellow",
            dash=(3, 2),
            tags="newpoly",
        )

    def finish_new_polygon(self, event):

        if not self.creating_instance:
            return

        if len(self.new_polygon) < 3:
            return

        self.ask_new_instance_class()

    def ask_new_instance_class(self):

        win = tk.Toplevel(self.root)
        win.transient(self.root)
        win.title("New Instance")

        tk.Label(win, text="Class").pack(padx=10, pady=(10, 0))

        class_names = list(self.class_colors.keys())

        class_var = tk.StringVar(value=class_names[0])

        combo = ttk.Combobox(
            win,
            textvariable=class_var,
            values=class_names,
            state="readonly",
            width=20,
        )
        combo.pack(padx=10, pady=10)

        def ok():
            self.save_new_annotation(class_var.get())
            win.destroy()

        def cancel():
            self.cancel_new_instance()
            win.destroy()

        tk.Button(win, text="OK", command=ok).pack(
            side=tk.LEFT, padx=10, pady=10
        )
        tk.Button(win, text="Cancel", command=cancel).pack(
            side=tk.RIGHT, padx=10, pady=10
        )
        win.update_idletasks()
        win.wait_visibility()
        win.grab_set()

    def save_new_annotation(self, class_name):

        # --------------------------------------------------
        # Find category ID
        # --------------------------------------------------

        category_id = None

        for cat in self.area_data["categories"]:
            if cat["name"] == class_name:
                category_id = cat["id"]
                break

        if category_id is None:
            messagebox.showerror("Error", f"Unknown class '{class_name}'.")
            return

        # --------------------------------------------------
        # Find current image ID
        # --------------------------------------------------
        image_id = self.get_current_image_id()
        if image_id is None:
            messagebox.showerror("Error", "Current image not found.")
            return
        new_id = self.get_next_annotation_id()

        # --------------------------------------------------
        # Convert polygon
        # --------------------------------------------------

        segmentation = []

        for x, y in self.new_polygon:
            segmentation.extend([float(x), float(y)])

        xs = segmentation[0::2]
        ys = segmentation[1::2]

        bbox = [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)]

        area = float(
            cv2.contourArea(np.asarray(self.new_polygon, dtype=np.float32))
        )

        annotation = {
            "id": new_id,
            "image_id": image_id,
            "category_id": category_id,
            "bbox": bbox,
            "area": area,
            "iscrowd": 0,
            "score": 1.0,
            "segmentation": [segmentation],
        }

        self.area_data["annotations"].append(annotation)

        self.save_annotations()

        self.cancel_new_instance()

        self.load_image()

    def get_current_image_id(self):
        for img in self.area_data["images"]:
            if img["file_name"] == self.image_name:
                return img["id"]
        return None

    def cancel_new_instance(self):
        self.creating_instance = False
        self.new_polygon = []
        self.canvas.delete("newpoly")
        self.root.config(cursor="")

    def get_next_annotation_id(self):
        if not self.area_data["annotations"]:
            return 1
        return max(a["id"] for a in self.area_data["annotations"]) + 1

    def start_new_instance(self):

        self.creating_instance = True
        self.new_polygon = []

        self.canvas.delete("newpoly")

        self.root.config(cursor="crosshair")

        print("Drawing new instance...")

    # def on_combined_motion(self, event):
    #     if self.brush_active:
    #         self.on_paint_motion(event)
    #     else:
    #         self.on_drag(event)
    def update_iscrowd_button(self):
        """
        Updates button text + color based on current polygon selection.
        """
        if not self.active_selection:
            self.iscrowd_button.config(text="is_crowd: -", bg="lightgrey")
            return

        sel_type, data = self.active_selection

        if sel_type not in ("polygon", "polygon_ann"):
            self.iscrowd_button.config(text="is_crowd: -", bg="lightgrey")
            return

        if sel_type == "polygon":
            _, ann_idx, _ = data
        else:
            ann_idx = data

        ann = self.area_data["annotations"][ann_idx]

        # default to 0 if missing
        iscrowd = ann.get("iscrowd", 0)

        if iscrowd == 1:
            self.iscrowd_button.config(text="is_crowd: 1", bg="red")
        else:
            self.iscrowd_button.config(text="is_crowd: 0", bg="lightgrey")

    def toggle_iscrowd(self):
        """
        Toggle iscrowd between 0 and 1 and update JSON.
        """
        if not self.active_selection:
            return

        sel_type, data = self.active_selection

        if sel_type not in ("polygon", "polygon_ann"):
            return

        if sel_type == "polygon":
            _, ann_idx, _ = data
        else:
            ann_idx = data

        ann = self.area_data["annotations"][ann_idx]

        current = ann.get("iscrowd", 0)
        new_value = 0 if current == 1 else 1

        ann["iscrowd"] = new_value

        self.save_annotations()
        self.update_iscrowd_button()

        if hasattr(self, "reporter_update_callback"):
            self.reporter_update_callback()

        print(f"iscrowd set to {new_value}")

    def delete_active_selection(self):

        if not self.active_selection:
            return

        sel_type, data = self.active_selection
        updated = False

        # ---- Delete point ----
        if sel_type == "point":
            idx = self.point_items[data]
            self.point_df = self.point_df.drop(idx).reset_index(drop=True)
            updated = True

        # ---- Delete polygon ----
        elif sel_type in ("polygon", "polygon_ann"):
            if sel_type == "polygon":
                _, ann_idx, _ = data
            else:
                ann_idx = data

            del self.area_data["annotations"][ann_idx]
            updated = True

        if updated:
            self.active_selection = None
            self.save_annotations()
            self.refresh_both_windows(preserve_selection=False)

            if hasattr(self, "reporter_update_callback"):
                self.reporter_update_callback()

    def delete_current_image(self):
        """Remove the displayed image and all of its COCO and CSV annotations."""
        if not self.image_files:
            return

        image_name = self.image_name
        image_id = self.get_current_image_id()
        if image_id is None:
            messagebox.showerror("Error", "Current image not found in the dataset.")
            return

        if not messagebox.askyesno(
            "Delete image",
            f"Delete '{image_name}' and all its annotations from the dataset?",
        ):
            return

        old_area_data = self.area_data
        old_point_df = self.point_df
        self.area_data = {
            **old_area_data,
            "images": [
                img for img in old_area_data["images"] if img["id"] != image_id
            ],
            "annotations": [
                ann
                for ann in old_area_data["annotations"]
                if ann["image_id"] != image_id
            ],
        }
        self.point_df = old_point_df[
            old_point_df["image_name"] != image_name
        ].reset_index(drop=True)

        try:
            self.save_annotations()
            image_path = os.path.join(self.image_dir, image_name)
            if os.path.exists(image_path):
                os.remove(image_path)
        except Exception as exc:
            self.area_data = old_area_data
            self.point_df = old_point_df
            try:
                self.save_annotations()
            except Exception as restore_exc:
                messagebox.showerror(
                    "Delete image failed",
                    f"Could not delete '{image_name}': {exc}\n"
                    f"Could not restore annotation files: {restore_exc}",
                )
                return
            messagebox.showerror(
                "Delete image failed", f"Could not delete '{image_name}': {exc}"
            )
            return

        self.image_files.pop(self.current_index)
        self.current_index = min(self.current_index, len(self.image_files) - 1)
        self.active_selection = None
        self.selection_box = None
        self.cancel_new_instance()
        self.add_keypoints_mode = False
        self.pending_keypoints = []
        self.annotating_ann_idx = None
        self.close_inspector()
        self.load_image()

        if hasattr(self, "reporter_update_callback"):
            self.reporter_update_callback()

    def open_transform_dialog(self):

        if self.active_selection is None:
            messagebox.showinfo("Info", "No annotation selected.")
            return

        sel_type, data = self.active_selection

        if sel_type not in ("polygon", "polygon_ann"):
            messagebox.showinfo("Info", "Please select an area segmentation.")
            return

        # determine ann_idx
        if sel_type == "polygon":
            _, ann_idx, _ = data
        else:
            ann_idx = data

        self.transform_window = tk.Toplevel(self.root)
        self.transform_window.title("Transform Segmentation")
        self.transform_window.geometry("300x300")

        # --- Smoothing ---
        tk.Label(self.transform_window, text="Smoothing").pack()

        self.smooth_enabled = tk.BooleanVar(value=True)
        tk.Checkbutton(
            self.transform_window, text="Enable", variable=self.smooth_enabled
        ).pack()

        tk.Label(self.transform_window, text="Sigma").pack()
        self.sigma_var = tk.DoubleVar(value=0.7)
        tk.Entry(self.transform_window, textvariable=self.sigma_var).pack()

        # --- Interpolation Mode ---
        tk.Label(self.transform_window, text="Interpolation Mode").pack()

        self.interp_mode = tk.StringVar(value="fixed_density")
        tk.Radiobutton(
            self.transform_window,
            text="Fixed Points",
            variable=self.interp_mode,
            value="fixed_points",
        ).pack()

        tk.Radiobutton(
            self.transform_window,
            text="Fixed Density",
            variable=self.interp_mode,
            value="fixed_density",
        ).pack()

        tk.Label(self.transform_window, text="Num Points").pack()
        self.num_points_var = tk.IntVar(value=200)
        tk.Entry(
            self.transform_window, textvariable=self.num_points_var
        ).pack()

        tk.Label(self.transform_window, text="Density").pack()
        self.density_var = tk.DoubleVar(value=0.025)
        tk.Entry(self.transform_window, textvariable=self.density_var).pack()

        tk.Button(
            self.transform_window,
            text="Apply",
            command=lambda: self.apply_transformation(ann_idx),
        ).pack(pady=10)

    def apply_transformation(self, ann_idx):

        try:
            params = {
                "smoothing": {
                    "enabled": self.smooth_enabled.get(),
                    "sigma": float(self.sigma_var.get()),
                },
                "interpolation": {
                    "mode": self.interp_mode.get(),
                    "num_points": int(self.num_points_var.get()),
                    "density": float(self.density_var.get()),
                },
            }

            segmentation = self.area_data["annotations"][ann_idx][
                "segmentation"
            ]

            new_seg = transform_single_segmentation(segmentation, params)

            self.area_data["annotations"][ann_idx]["segmentation"] = new_seg

            # Save JSON
            self.save_annotations()

            # Close dialog
            self.transform_window.destroy()

            # Refresh UI properly
            self.refresh_both_windows(preserve_selection=True)

            # Update reporter if open
            if hasattr(self, "reporter_update_callback"):
                self.reporter_update_callback()

            print("✅ Segmentation transformed.")

        except Exception as e:
            messagebox.showerror("Error", str(e))

    def update_inspector_from_selection(self):

        if self.active_selection is None or self.inspector is None:
            return

        zoom = self.inspector_zoom.get()
        self.inspector_scale = zoom
        img = self.cv_image.copy()

        sel_type, data = self.active_selection

        if sel_type == "point":
            i = self.point_items[data]
            x = int(self.point_df.at[i, "x"])
            y = int(self.point_df.at[i, "y"])
            half = 60

            x0 = max(0, x - half)
            y0 = max(0, y - half)
            x1 = min(img.shape[1], x + half)
            y1 = min(img.shape[0], y + half)

        else:
            if sel_type == "polygon":
                _, ann_idx, _ = data
            else:
                ann_idx = data

            coords = self.area_data["annotations"][ann_idx]["segmentation"][0]
            xs = np.array(coords[0::2])
            ys = np.array(coords[1::2])

            pad = 20
            x0 = max(0, int(xs.min() - pad))
            x1 = min(img.shape[1], int(xs.max() + pad))
            y0 = max(0, int(ys.min() - pad))
            y1 = min(img.shape[0], int(ys.max() + pad))

        self.inspector_offset = (x0, y0)

        crop = img[y0:y1, x0:x1]
        if crop.size == 0:
            return

        h, w = crop.shape[:2]
        crop = cv2.resize(
            crop,
            (int(w * zoom), int(h * zoom)),
            interpolation=cv2.INTER_NEAREST,
        )

        pil = Image.fromarray(crop)
        self.inspector_image = ImageTk.PhotoImage(pil)

        self.inspector_canvas.delete("all")
        self.inspector_canvas.create_image(
            0, 0, anchor=tk.NW, image=self.inspector_image
        )

        self.inspector_canvas.config(
            scrollregion=(
                0,
                0,
                self.inspector_image.width(),
                self.inspector_image.height(),
            )
        )

        self.display_inspector_annotations()

    def inspector_click(self, event):

        current = self.inspector_canvas.find_withtag(tk.CURRENT)
        if not current:
            return

        item = current[0]

        if item in self.inspector_point_items:
            self.inspector_active_selection = ("point", item)
            self.inspector_dragging = True
            return

        if item in self.inspector_vertex_handles:
            ann_idx, coord_idx = self.inspector_vertex_handles[item]
            self.inspector_active_selection = ("vertex", ann_idx, coord_idx)
            self.inspector_dragging = True
            return
        if item in self.inspector_keypoint_items:

            ann_idx, kp_idx = self.inspector_keypoint_items[item]

            self.dragging_keypoint = (ann_idx, kp_idx)

            return
        if item in self.keypoint_items:

            ann_idx, kp_idx = self.keypoint_items[item]

            self.active_selection = ("keypoint", ann_idx, kp_idx)

            return

    def inspector_release(self, event):

        if self.dragging_keypoint is not None:
            self.dragging_keypoint = None
            self.save_annotations()
            self.refresh_both_windows(preserve_selection=True)
            return

        if not self.inspector_dragging:
            return

        # 🔥 CRITICAL FIX
        cx = self.inspector_canvas.canvasx(event.x)
        cy = self.inspector_canvas.canvasy(event.y)

        zoom = self.inspector_scale
        x_off, y_off = self.inspector_offset

        orig_x = cx / zoom + x_off
        orig_y = cy / zoom + y_off

        if self.inspector_active_selection[0] == "point":
            item = self.inspector_active_selection[1]
            idx = self.inspector_point_items[item]
            self.point_df.at[idx, "x"] = orig_x
            self.point_df.at[idx, "y"] = orig_y

        elif self.inspector_active_selection[0] == "vertex":
            ann_idx, coord_idx = self.inspector_active_selection[1:]
            coords = self.area_data["annotations"][ann_idx]["segmentation"][0]
            coords[coord_idx] = orig_x
            coords[coord_idx + 1] = orig_y

        self.inspector_dragging = False
        self.dragging_keypoint = None
        self.save_annotations()

        # 🔥 DO NOT call load_image() here
        self.refresh_both_windows(preserve_selection=True)

    def display_inspector_annotations(self):

        self.inspector_point_items.clear()
        self.inspector_polygon_items.clear()
        self.inspector_vertex_handles.clear()
        self.inspector_keypoint_items = {}

        if self.active_selection is None:
            return

        zoom = self.inspector_scale
        x_off, y_off = self.inspector_offset
        sel_type, data = self.active_selection

        # -----------------------------
        # POINT SELECTION
        # -----------------------------
        if sel_type == "point":
            item = data
            idx = self.point_items[item]
            row = self.point_df.loc[idx]

            x = (row["x"] - x_off) * zoom
            y = (row["y"] - y_off) * zoom

            color = self.class_colors.get(row["class"], (255, 255, 255))
            hex_color = self.rgb_to_hex(color)

            point_item = self.inspector_canvas.create_oval(
                x - 6,
                y - 6,
                x + 6,
                y + 6,
                fill=hex_color,
                outline="white",
                width=2,
            )

            self.inspector_point_items[point_item] = idx
            return

        # -----------------------------
        # POLYGON SELECTION
        # -----------------------------
        if sel_type == "polygon":
            _, ann_idx, _ = data
        elif sel_type == "polygon_ann":
            ann_idx = data
        else:
            return

        ann = self.area_data["annotations"][ann_idx]
        coords = ann["segmentation"][0]

        scaled = []
        for i in range(0, len(coords), 2):
            x = (coords[i] - x_off) * zoom
            y = (coords[i + 1] - y_off) * zoom
            scaled.extend([x, y])

        class_id = ann["category_id"]
        class_name = next(
            (
                c["name"]
                for c in self.area_data["categories"]
                if c["id"] == class_id
            ),
            "",
        )
        color = self.class_colors.get(class_name, (255, 255, 255))
        hex_color = self.rgb_to_hex(color)

        poly_item = self.inspector_canvas.create_polygon(
            *scaled, fill="", outline=hex_color, width=2
        )

        self.inspector_polygon_items[poly_item] = ann_idx

        # --- draw vertex handles ---
        for i in range(0, len(scaled), 2):
            vx = scaled[i]
            vy = scaled[i + 1]

            handle = self.inspector_canvas.create_oval(
                vx - 4, vy - 4, vx + 4, vy + 4, fill=hex_color, outline="black"
            )

            # store exact coordinate index
            self.inspector_vertex_handles[handle] = (ann_idx, i)
        kps = self.get_annotation_keypoints(ann)

        for kp_idx, kp in enumerate(kps):

            if kp is None:
                continue

            x = (kp[0] - x_off) * zoom
            y = (kp[1] - y_off) * zoom

            items = self.draw_keypoint_marker(
                self.inspector_canvas, x, y, kp_idx, hex_color
            )

            for item in items:
                self.inspector_keypoint_items[item] = (ann_idx, kp_idx)

    def inspector_drag(self, event):

        if self.dragging_keypoint is not None:

            ann_idx, kp_idx = self.dragging_keypoint

            cx = self.inspector_canvas.canvasx(event.x)
            cy = self.inspector_canvas.canvasy(event.y)

            zoom = self.inspector_scale
            ox, oy = self.inspector_offset

            x = cx / zoom + ox
            y = cy / zoom + oy

            ann = self.area_data["annotations"][ann_idx]

            kps = self.get_annotation_keypoints(ann)

            visibility = kps[kp_idx][2] if kps[kp_idx] is not None else 2
            kps[kp_idx] = (x, y, visibility)

            self.set_annotation_keypoints(ann, kps)

            self.display_inspector_annotations()
            self.display_annotations()

            return

        if not self.inspector_dragging:
            return

        cx = self.inspector_canvas.canvasx(event.x)
        cy = self.inspector_canvas.canvasy(event.y)

        if self.inspector_active_selection[0] == "point":
            item = self.inspector_active_selection[1]
            self.inspector_canvas.coords(item, cx - 6, cy - 6, cx + 6, cy + 6)

        elif self.inspector_active_selection[0] == "vertex":
            ann_idx, coord_idx = self.inspector_active_selection[1:]

            for h, (a, c) in self.inspector_vertex_handles.items():
                if a == ann_idx and c == coord_idx:
                    self.inspector_canvas.coords(
                        h, cx - 4, cy - 4, cx + 4, cy + 4
                    )
                    break

    def sync_from_inspector(self):
        self.load_image()
        if self.inspector:
            self.update_inspector_from_selection()

    def sync_from_main(self):
        if self.inspector:
            self.update_inspector_from_selection()

    def refresh_both_windows(self, preserve_selection=True):

        current_selection = (
            self.active_selection if preserve_selection else None
        )

        self.load_image()

        if preserve_selection:
            self.active_selection = current_selection

            # redraw selection box
            if self.active_selection:
                sel_type, data = self.active_selection

                if sel_type == "point":
                    idx = self.point_items[data]
                    x = self.point_df.at[idx, "x"] * self.scale_factor
                    y = self.point_df.at[idx, "y"] * self.scale_factor
                    self.draw_point_selection_box(x, y)

                elif sel_type in ("polygon", "polygon_ann"):
                    if sel_type == "polygon":
                        _, ann_idx, _ = data
                    else:
                        ann_idx = data

                    coords = self.area_data["annotations"][ann_idx][
                        "segmentation"
                    ][0]
                    scaled = [
                        (
                            coords[i] * self.scale_factor,
                            coords[i + 1] * self.scale_factor,
                        )
                        for i in range(0, len(coords), 2)
                    ]

                    self.draw_polygon_selection_box(scaled)

        if self.inspector:
            self.update_inspector_from_selection()
        self.update_iscrowd_button()

    def toggle_brush(self):
        self.brush_active = not self.brush_active

        if self.brush_active:
            self.brush_button.config(text="Deactivate Brush", bg="red")
        else:
            self.brush_button.config(
                text="Activate Brush", bg=self.default_button_bg
            )

    def on_paint_motion(self, event):

        if not self.brush_active:
            return

        x_canvas, y_canvas = event.x, event.y
        radius = self.brush_size.get() // 2

        # ---- Draw on display ----
        self.canvas.create_oval(
            x_canvas - radius,
            y_canvas - radius,
            x_canvas + radius,
            y_canvas + radius,
            fill="black",
            outline="black",
        )

        # ---- Convert to original resolution ----
        orig_x = int(x_canvas / self.scale_factor)
        orig_y = int(y_canvas / self.scale_factor)
        orig_radius = int(radius / self.scale_factor)

        ox0 = max(0, orig_x - orig_radius)
        oy0 = max(0, orig_y - orig_radius)
        ox1 = min(self.orig_width, orig_x + orig_radius)
        oy1 = min(self.orig_height, orig_y + orig_radius)

        self.cv_image[oy0:oy1, ox0:ox1] = 0

        for yy in range(oy0, oy1):
            for xx in range(ox0, ox1):
                self.modified_pixels.add((yy, xx))

    def save_masked_image(self):

        if not self.modified_pixels:
            messagebox.showinfo("Info", "No mask changes to save.")
            return

        save_path = os.path.join(self.image_dir, self.image_name)

        # Convert back to BGR for OpenCV save
        bgr = cv2.cvtColor(self.cv_image, cv2.COLOR_RGB2BGR)
        cv2.imwrite(save_path, bgr)

        messagebox.showinfo("Saved", f"Image saved:\n{save_path}")
        print(
            f"Saved masked image with {len(self.modified_pixels)} modified pixels."
        )

    def open_inspector(self):
        if self.inspector is not None:
            return

        self.inspector = tk.Toplevel(self.root)
        self.inspector.title("Instance Inspector")
        self.inspector.geometry("450x450")

        # --- layout frames ---
        container = tk.Frame(self.inspector)
        container.pack(fill=tk.BOTH, expand=True)

        canvas_frame = tk.Frame(container)
        canvas_frame.pack(fill=tk.BOTH, expand=True)

        control_frame = tk.Frame(container)
        control_frame.pack(fill=tk.X)

        # --- scrollbars ---
        vbar = tk.Scrollbar(canvas_frame, orient=tk.VERTICAL)
        hbar = tk.Scrollbar(canvas_frame, orient=tk.HORIZONTAL)

        self.inspector_canvas = tk.Canvas(
            canvas_frame,
            bg="black",
            xscrollcommand=hbar.set,
            yscrollcommand=vbar.set,
        )

        vbar.config(command=self.inspector_canvas.yview)
        hbar.config(command=self.inspector_canvas.xview)

        vbar.pack(side=tk.RIGHT, fill=tk.Y)
        hbar.pack(side=tk.BOTTOM, fill=tk.X)
        self.inspector_canvas.pack(fill=tk.BOTH, expand=True)

        # --- zoom controls (ALWAYS visible) ---
        tk.Label(control_frame, text="Zoom").pack(side=tk.LEFT, padx=5)

        zoom_slider = tk.Scale(
            control_frame,
            from_=1,
            to=12,
            resolution=0.5,
            orient=tk.HORIZONTAL,
            variable=self.inspector_zoom,
            command=lambda _: self.update_inspector_from_selection(),
        )
        zoom_slider.pack(fill=tk.X, expand=True, padx=5)

        self.add_headtail_button = tk.Button(
            control_frame,
            text="Add Head && Tail",
            command=self.start_keypoint_annotation,
        )

        self.add_headtail_button.pack(fill=tk.X, padx=5, pady=(5, 5))

        # --- key bindings -------
        self.inspector_canvas.bind("<Button-1>", self.inspector_click)
        self.inspector_canvas.bind("<B1-Motion>", self.inspector_drag)
        self.inspector_canvas.bind("<ButtonRelease-1>", self.inspector_release)

        # --- panning bindings ---
        self.inspector_canvas.bind("<ButtonPress-2>", self._start_pan)
        self.inspector_canvas.bind("<B2-Motion>", self._do_pan)

        # Linux / Windows mouse wheel
        self.inspector_canvas.bind("<MouseWheel>", self._on_mousewheel)
        # macOS
        self.inspector_canvas.bind("<Button-4>", self._on_mousewheel)
        self.inspector_canvas.bind("<Button-5>", self._on_mousewheel)

        self.inspector_canvas.focus_set()
        self.inspector_canvas.bind("<Key-d>", self.inspector_delete_vertex)
        self.inspector_canvas.bind("<Key-a>", self.inspector_add_vertex)
        if platform.system() == "Darwin":

            self.inspector_canvas.bind(
                "<Button-2>",
                self.inspector_keypoint_click
            )
        
        else:
        
            self.inspector_canvas.bind(
                "<Button-3>",
                self.inspector_keypoint_click
            )

        self.inspector.protocol("WM_DELETE_WINDOW", self.close_inspector)

    def start_keypoint_annotation(self):

        if self.active_selection is None:
            messagebox.showinfo(
                "Select Instance", "Please select an instance first."
            )
            return

        sel_type, data = self.active_selection

        if sel_type == "polygon":
            _, ann_idx, _ = data

        elif sel_type == "polygon_ann":
            ann_idx = data

        else:
            messagebox.showinfo(
                "Select Instance", "Please select an instance."
            )
            return

        self.annotating_ann_idx = ann_idx
        self.pending_keypoints = []
        self.add_keypoints_mode = True

        self.inspector.config(cursor="crosshair")

        print("Click HEAD then TAIL with the right mouse button.")

    def inspector_delete_vertex(self, event):

        if not self.active_selection:
            return

        sel_type, data = self.active_selection

        if sel_type not in ("polygon", "polygon_ann"):
            return

        if sel_type == "polygon":
            _, ann_idx, _ = data
        else:
            ann_idx = data

        coords = self.area_data["annotations"][ann_idx]["segmentation"][0]

        # Convert cursor to original coordinates
        cx = self.inspector_canvas.canvasx(event.x)
        cy = self.inspector_canvas.canvasy(event.y)

        zoom = self.inspector_scale
        x_off, y_off = self.inspector_offset

        orig_x = cx / zoom + x_off
        orig_y = cy / zoom + y_off

        pts = np.array(
            [(coords[i], coords[i + 1]) for i in range(0, len(coords), 2)]
        )

        dists = np.sqrt((pts[:, 0] - orig_x) ** 2 + (pts[:, 1] - orig_y) ** 2)
        min_idx = np.argmin(dists)

        if dists[min_idx] > 10:
            return

        if len(coords) <= 6:  # minimum 3 vertices
            return

        del coords[min_idx * 2 : min_idx * 2 + 2]

        self.save_annotations()
        self.refresh_both_windows(preserve_selection=True)

        if hasattr(self, "reporter_update_callback"):
            self.reporter_update_callback()

    def inspector_add_vertex(self, event):

        if not self.active_selection:
            return

        sel_type, data = self.active_selection

        if sel_type not in ("polygon", "polygon_ann"):
            return

        if sel_type == "polygon":
            _, ann_idx, _ = data
        else:
            ann_idx = data

        coords = self.area_data["annotations"][ann_idx]["segmentation"][0]

        cx = self.inspector_canvas.canvasx(event.x)
        cy = self.inspector_canvas.canvasy(event.y)

        zoom = self.inspector_scale
        x_off, y_off = self.inspector_offset

        orig_x = cx / zoom + x_off
        orig_y = cy / zoom + y_off

        pts = np.array(
            [(coords[i], coords[i + 1]) for i in range(0, len(coords), 2)]
        )

        # compute distances
        dists = np.sqrt((pts[:, 0] - orig_x) ** 2 + (pts[:, 1] - orig_y) ** 2)
        nearest_two = np.argsort(dists)[:2]

        if len(nearest_two) < 2:
            return

        i1, i2 = sorted(nearest_two)

        # insert AFTER the smaller index
        insert_pos = (i2) * 2

        coords.insert(insert_pos, orig_y)
        coords.insert(insert_pos, orig_x)

        self.save_annotations()
        self.refresh_both_windows(preserve_selection=True)

        if hasattr(self, "reporter_update_callback"):
            self.reporter_update_callback()

    def _start_pan(self, event):
        self.inspector_canvas.scan_mark(event.x, event.y)

    def _do_pan(self, event):
        self.inspector_canvas.scan_dragto(event.x, event.y, gain=1)

    def _on_mousewheel(self, event):
        if event.num == 5 or event.delta < 0:
            self.inspector_canvas.yview_scroll(1, "units")
        else:
            self.inspector_canvas.yview_scroll(-1, "units")

    def close_inspector(self):
        if self.inspector:
            self.inspector.destroy()
        self.inspector = None

        # def update_inspector_from_selection(self):
        #     if self.active_selection is None or self.inspector is None:
        #         return

        zoom = self.inspector_zoom.get()
        img = self.cv_image.copy()

        sel_type, data = self.active_selection

        if sel_type == "point":
            i = self.point_items[data]
            x = int(self.point_df.at[i, "x"])
            y = int(self.point_df.at[i, "y"])
            half = 30
            crop = img[
                max(0, y - half) : min(img.shape[0], y + half),
                max(0, x - half) : min(img.shape[1], x + half),
            ]

        else:  # polygon or polygon_ann
            if sel_type == "polygon":
                _, ann_idx, _ = data
            else:
                ann_idx = data

            coords = self.area_data["annotations"][ann_idx]["segmentation"][0]
            xs = np.array(coords[0::2]).astype(int)
            ys = np.array(coords[1::2]).astype(int)

            pad = 10
            x0, x1 = max(0, xs.min() - pad), min(img.shape[1], xs.max() + pad)
            y0, y1 = max(0, ys.min() - pad), min(img.shape[0], ys.max() + pad)

            crop = img[y0:y1, x0:x1]

        if crop.size == 0:
            return

        h, w = crop.shape[:2]
        crop = cv2.resize(
            crop,
            (int(w * zoom), int(h * zoom)),
            interpolation=cv2.INTER_NEAREST,
        )

        pil = Image.fromarray(crop)
        self.inspector_image = ImageTk.PhotoImage(pil)

        self.inspector_canvas.delete("all")
        self.inspector_canvas.delete("all")

        img_id = self.inspector_canvas.create_image(
            0, 0, anchor=tk.NW, image=self.inspector_image
        )

        # VERY IMPORTANT: define scrollable area
        self.inspector_canvas.config(
            scrollregion=(
                0,
                0,
                self.inspector_image.width(),
                self.inspector_image.height(),
            )
        )
        self.inspector_canvas.create_image(
            0, 0, anchor=tk.NW, image=self.inspector_image
        )

    def clear_selection_box(self):
        if self.selection_box is not None:
            self.canvas.delete(self.selection_box)
            self.selection_box = None

    def draw_point_selection_box(self, x, y, size=50):
        self.clear_selection_box()
        half = size // 2
        self.selection_box = self.canvas.create_rectangle(
            x - half, y - half, x + half, y + half, outline="red", width=2
        )

    def draw_polygon_selection_box(self, coords_scaled):
        """
        coords_scaled: list of (x,y) in *canvas coordinates*
        """
        self.clear_selection_box()
        xs = [p[0] for p in coords_scaled]
        ys = [p[1] for p in coords_scaled]

        self.selection_box = self.canvas.create_rectangle(
            min(xs), min(ys), max(xs), max(ys), outline="red", width=2
        )

    def next_image(self):
        if not self.image_files:
            return
        print("fired next button")
        # embed()
        self.current_index = (self.current_index + 1) % len(self.image_files)
        self.load_image()

    def prev_image(self):
        if not self.image_files:
            return
        self.current_index = (self.current_index - 1) % len(self.image_files)
        self.load_image()

    def copy_image_name(self, event=None):
        if self.image_name is None:
            return
        self.root.clipboard_clear()
        self.root.clipboard_append(self.image_name)

    def load_colors_and_classes(self, color_csv):
        df = pd.read_csv(color_csv, header=None)
        colors = {
            row[0]: (int(row[1]), int(row[2]), int(row[3]))
            for _, row in df.iterrows()
        }
        class_names = df[df.columns[0]].to_numpy()
        class_ids = df[df.columns[4]].to_numpy()
        return colors, class_names, class_ids

    def update_pixelsize(self, event=None):
        try:
            val = float(self.pixelsize_var.get())
            self.pixelsize = val
            print(f"✅ Pixel size updated to: {self.pixelsize}")
        except ValueError:
            print("⚠️ Invalid pixel size. Must be a float.")
            self.pixelsize_var.set(
                str(self.pixelsize)
            )  # Reset to last valid value

    def load_image(self):
        self.canvas.delete("all")
        image_controls = (
            self.prev_button,
            self.next_button,
            self.delete_image_button,
            self.delete_button,
            self.new_instance_button,
            self.brush_button,
            self.transform_button,
            self.save_mask_button,
            self.iscrowd_button,
        )
        for button in image_controls:
            button.config(state=tk.NORMAL if self.image_files else tk.DISABLED)

        if not self.image_files:
            self.image_name = None
            self.image_name_label.config(text="Image: (none)", cursor="")
            self.active_selection = None
            self.point_items = {}
            self.polygon_items = {}
            self.vertex_handles = {}
            self.keypoint_items = {}
            self.canvas.create_text(20, 20, anchor=tk.NW, text="No images in dataset")
            return

        self.image_name = self.image_files[self.current_index]
        self.image_name_label.config(text=f"Image: {self.image_name}", cursor="hand2")
        path = os.path.join(self.image_dir, self.image_name)
        print(path)
        self.cv_image = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
        self.orig_height, self.orig_width = self.cv_image.shape[:2]

        scale_w = self.max_width / self.orig_width
        scale_h = self.max_height / self.orig_height
        self.scale_factor = min(scale_w, scale_h, 1.0)

        new_width = int(self.orig_width * self.scale_factor)
        new_height = int(self.orig_height * self.scale_factor)
        resized_image = cv2.resize(
            self.cv_image,
            (new_width, new_height),
            interpolation=cv2.INTER_AREA,
        )

        self.pil_image = Image.fromarray(resized_image)
        self.tk_image = ImageTk.PhotoImage(self.pil_image)
        self.canvas.config(width=new_width, height=new_height)
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.tk_image)
        self.display_annotations()
        # self.active_selection = None
        # self.active_selection = None
        # self.clear_selection_box()
        # self.clear_selection_box()
        if self.inspector:
            self.inspector_canvas.delete("all")

    def display_annotations(self):
        self.point_items = {}
        self.polygon_items = {}
        self.vertex_handles = {}
        self.keypoint_items = {}

        for i, row in self.point_df[
            self.point_df["image_name"] == self.image_name
        ].iterrows():
            x, y = row["x"] * self.scale_factor, row["y"] * self.scale_factor
            class_name = row["class"]
            color = self.class_colors.get(class_name, (255, 255, 255))
            hex_color = self.rgb_to_hex(color)
            item = self.canvas.create_oval(
                x - 5,
                y - 5,
                x + 5,
                y + 5,
                fill=hex_color,
                outline="black",
                tags=("point", f"point_{i}"),
            )
            self.point_items[item] = i

        image_id = None
        for img in self.area_data["images"]:
            if img["file_name"] == self.image_name:
                image_id = img["id"]
                break
        if image_id is None:
            return

        for ann_idx, ann in enumerate(self.area_data["annotations"]):

            if ann["image_id"] != image_id:
                continue

            class_id = ann["category_id"]
            class_name = next(
                (
                    c["name"]
                    for c in self.area_data["categories"]
                    if c["id"] == class_id
                ),
                "",
            )

            color = self.class_colors.get(class_name, (255, 255, 255))
            hex_color = self.rgb_to_hex(color)

            #
            # Draw polygon
            #
            coords = ann["segmentation"][0]

            points = [
                (
                    coords[i] * self.scale_factor,
                    coords[i + 1] * self.scale_factor,
                )
                for i in range(0, len(coords), 2)
            ]

            poly_item = self.canvas.create_polygon(
                *[v for p in points for v in p],
                fill="",
                outline=hex_color,
                width=2,
                tags="polygon",
            )

            self.polygon_items[poly_item] = (ann_idx, coords)

            #
            # Draw polygon vertices
            #
            for i, (vx, vy) in enumerate(points):
                handle = self.canvas.create_oval(
                    vx - 2,
                    vy - 2,
                    vx + 2,
                    vy + 2,
                    fill=hex_color,
                    outline="black",
                    tags="vertex",
                )

                self.vertex_handles[handle] = (poly_item, ann_idx, i * 2)

            #
            # Draw keypoints
            #
            kps = self.get_annotation_keypoints(ann)

            for kp_idx, kp in enumerate(kps):

                if kp is None:
                    continue

                x = kp[0] * self.scale_factor
                y = kp[1] * self.scale_factor

                items = self.draw_keypoint_marker(
                    self.canvas,
                    x,
                    y,
                    kp_idx,
                    hex_color,
                    tags=("keypoint",),
                )

                for item in items:
                    self.keypoint_items[item] = (ann_idx, kp_idx)

    def rgb_to_hex(self, rgb):
        return "#%02x%02x%02x" % rgb

    def on_click(self, event):

        if self.creating_instance:

            self.finish_new_polygon(event)
            return

        x, y = event.x, event.y

        # Check point annotations
        for item in self.point_items:
            i = self.point_items[item]
            px = self.point_df.at[i, "x"] * self.scale_factor
            py = self.point_df.at[i, "y"] * self.scale_factor
            if abs(x - px) <= 5 and abs(y - py) <= 5:
                self.active_selection = ("point", item)
                if self.inspector is None:
                    self.open_inspector()

                self.update_inspector_from_selection()
                self.class_var.set(self.point_df.at[i, "class"])
                self.dragging = True

                # Draw 50x50 selection box
                self.draw_point_selection_box(px, py)
                self.update_iscrowd_button()
                return

        # Check polygon vertex handles
        for handle in self.vertex_handles:
            vx, vy, _, _ = self.canvas.coords(handle)
            if abs(x - (vx + 4)) <= 5 and abs(y - (vy + 4)) <= 5:
                selection = self.vertex_handles[handle]
                item, ann_idx, _ = selection
                class_id = self.area_data["annotations"][ann_idx][
                    "category_id"
                ]
                class_name = next(
                    (
                        c["name"]
                        for c in self.area_data["categories"]
                        if c["id"] == class_id
                    ),
                    "",
                )
                self.active_selection = ("polygon", selection)
                if self.inspector is None:
                    self.open_inspector()

                self.update_inspector_from_selection()
                self.class_var.set(class_name)
                self.dragging = True

                # Draw tight bbox around polygon
                coords = self.area_data["annotations"][ann_idx][
                    "segmentation"
                ][0]
                scaled = [
                    (
                        coords[i] * self.scale_factor,
                        coords[i + 1] * self.scale_factor,
                    )
                    for i in range(0, len(coords), 2)
                ]
                self.draw_polygon_selection_box(scaled)
                self.update_iscrowd_button()
                return
        # ----------------------------------------
        # Check keypoints
        # ----------------------------------------
        for item in self.keypoint_items:

            ann_idx, kp_idx = self.keypoint_items[item]

            kps = self.get_annotation_keypoints(
                self.area_data["annotations"][ann_idx]
            )

            kp = kps[kp_idx]

            if kp is None:
                continue

            px = kp[0] * self.scale_factor
            py = kp[1] * self.scale_factor

            if abs(x - px) <= 8 and abs(y - py) <= 8:

                self.dragging_keypoint = (ann_idx, kp_idx)

                self.active_selection = ("keypoint", ann_idx, kp_idx)

                if self.inspector is None:
                    self.open_inspector()

                self.update_inspector_from_selection()

                self.dragging = True

                return

        # Check full polygon body
        # Check full polygon body
        for item in self.polygon_items:
            if self.canvas.type(
                item
            ) == "polygon" and self.canvas.find_withtag(tk.CURRENT):
                ann_idx, _ = self.polygon_items[item]
                class_id = self.area_data["annotations"][ann_idx][
                    "category_id"
                ]
                class_name = next(
                    (
                        c["name"]
                        for c in self.area_data["categories"]
                        if c["id"] == class_id
                    ),
                    "",
                )
                self.active_selection = ("polygon_ann", ann_idx)
                if self.inspector is None:
                    self.open_inspector()

                self.update_inspector_from_selection()
                self.class_var.set(class_name)
                self.update_iscrowd_button()
                return

        self.active_selection = None
        self.clear_selection_box()
        self.update_iscrowd_button()

    def on_drag(self, event):
        if self.dragging:
            x, y = event.x, event.y

            if self.dragging_keypoint is not None:

                ann_idx, kp_idx = self.dragging_keypoint

                x = self.canvas.canvasx(event.x) / self.scale_factor
                y = self.canvas.canvasy(event.y) / self.scale_factor

                ann = self.area_data["annotations"][ann_idx]

                kps = self.get_annotation_keypoints(ann)

                visibility = kps[kp_idx][2] if kps[kp_idx] is not None else 2
                kps[kp_idx] = (x, y, visibility)

                self.set_annotation_keypoints(ann, kps)

                self.display_annotations()

                if self.inspector is not None:
                    self.display_inspector_annotations()

                return

            if self.active_selection and self.active_selection[0] == "point":
                item = self.active_selection[1]
                i = self.point_items[item]
                self.canvas.coords(item, x - 5, y - 5, x + 5, y + 5)
                self.point_df.at[i, "x"] = float(x / self.scale_factor)
                self.point_df.at[i, "y"] = float(y / self.scale_factor)
                self.draw_point_selection_box(x, y)
                self.save_annotations()
                if self.inspector:
                    self.update_inspector_from_selection()

            elif (
                self.active_selection and self.active_selection[0] == "polygon"
            ):
                item, ann_idx, coord_idx = self.active_selection[1]
                coords = self.area_data["annotations"][ann_idx][
                    "segmentation"
                ][0]
                coords[coord_idx] = x / self.scale_factor
                coords[coord_idx + 1] = y / self.scale_factor
                scaled_coords = [
                    (
                        coords[i] * self.scale_factor,
                        coords[i + 1] * self.scale_factor,
                    )
                    for i in range(0, len(coords), 2)
                ]
                self.canvas.coords(
                    item, *[v for p in scaled_coords for v in p]
                )
                handle = None
                for h, (it, aid, idx) in self.vertex_handles.items():
                    if it == item and aid == ann_idx and idx == coord_idx:
                        handle = h
                        break
                if handle:
                    self.canvas.coords(handle, x - 4, y - 4, x + 4, y + 4)
                self.save_annotations()

                if hasattr(self, "reporter_update_callback"):
                    self.reporter_update_callback()
                self.draw_polygon_selection_box(scaled_coords)

                if self.inspector:
                    self.update_inspector_from_selection()

    def add_polygon_vertex(self, event):

        x = event.x / self.scale_factor
        y = event.y / self.scale_factor

        self.new_polygon.append((x, y))

        self.redraw_new_polygon()

    def redraw_new_polygon(self):

        self.canvas.delete("newpoly")

        pts = []

        for x, y in self.new_polygon:

            sx = x * self.scale_factor
            sy = y * self.scale_factor

            pts.extend([sx, sy])

            self.canvas.create_oval(
                sx - 3,
                sy - 3,
                sx + 3,
                sy + 3,
                fill="yellow",
                outline="black",
                tags="newpoly",
            )

        if len(pts) >= 4:

            self.canvas.create_line(
                *pts, fill="yellow", width=2, tags="newpoly"
            )

    def on_release(self, event):
        self.dragging = False
        self.dragging_keypoint = None
        self.save_annotations()
        # Do NOT reset self.active_selection here!

    def update_class(self, new_class):
        updated = False
        print("Class update for selection:", self.active_selection)

        if self.active_selection:
            sel_type, data = self.active_selection

            if sel_type == "point":
                i = self.point_items[data]
                self.point_df.at[i, "class"] = new_class
                updated = True

            elif sel_type == "polygon":
                _, ann_idx, _ = data
                cat = next(
                    (
                        c
                        for c in self.area_data["categories"]
                        if c["name"] == new_class
                    ),
                    None,
                )
                if cat:
                    self.area_data["annotations"][ann_idx]["category_id"] = (
                        cat["id"]
                    )
                    updated = True

            elif sel_type == "polygon_ann":
                ann_idx = data
                cat = next(
                    (
                        c
                        for c in self.area_data["categories"]
                        if c["name"] == new_class
                    ),
                    None,
                )
                if cat:
                    self.area_data["annotations"][ann_idx]["category_id"] = (
                        cat["id"]
                    )
                    updated = True

        if updated:
            print("Updating annotation")
            self.save_annotations()

            # ✅ Reload updated data from disk
            self.point_df = pd.read_csv(
                self.point_csv_path,
                header=None,
                names=["class", "x", "y", "image_name", "width", "height"],
            )
            self.point_df = self.point_df.astype({"x": float, "y": float})
            with open(self.area_json_path, "r") as f:
                self.area_data = json.load(f)

            self.load_image()

            if hasattr(self, "reporter_update_callback"):
                self.reporter_update_callback()

    def save_annotations(self):
        self.point_df.to_csv(self.point_csv_path, header=False, index=False)
        with open(self.area_json_path, "w") as f:
            json.dump(self.area_data, f, indent=2)


class AnnotationReporter:
    def __init__(self, tool_instance):
        self.tool = tool_instance

        self.window = tk.Toplevel()
        self.window.title("Annotation Report")
        self.window.geometry("800x400")

        self.tree = ttk.Treeview(
            self.window,
            columns=("class", "x", "y", "area", "length"),
            show="headings",
        )
        for col in ("class", "x", "y", "area", "length"):
            self.tree.heading(col, text=col.capitalize())
            self.tree.column(col, width=100, anchor="center")
        self.tree.pack(fill=tk.BOTH, expand=True)

        self.save_button = tk.Button(
            self.window, text="Save as CSV", command=self.save_table_as_csv
        )
        self.save_button.pack(pady=10)

        self.update_table()
        # Set up callback so UI can update the table when needed
        self.tool.reporter_update_callback = self.update_table

    def update_table(self):
        # Clear existing table
        for row in self.tree.get_children():
            self.tree.delete(row)

        # Reload updated annotations
        with open(self.tool.area_json_path, "r") as f:
            area_data = json.load(f)

        image_name = self.tool.image_name
        image_id = next(
            (
                img["id"]
                for img in area_data["images"]
                if img["file_name"] == image_name
            ),
            None,
        )
        if image_id is None:
            return

        for ann in area_data["annotations"]:
            if ann["image_id"] != image_id:
                continue

            # Skip annotations that are points
            if (
                "segmentation" not in ann
                or not ann["segmentation"]
                or not isinstance(ann["segmentation"][0], list)
            ):
                continue

            class_id = ann["category_id"]
            class_name = next(
                (
                    c["name"]
                    for c in area_data["categories"]
                    if c["id"] == class_id
                ),
                "",
            )

            try:
                coords = ann["segmentation"][0]
                poly = [
                    (coords[i], coords[i + 1])
                    for i in range(0, len(coords), 2)
                ]
                poly = np.array(poly)
                center_x, center_y = poly[:, 0].mean(), poly[:, 1].mean()

                centerline, length, area = get_worm_centerline(
                    coords, plot=False
                )
                length /= self.tool.pixelsize
                area /= self.tool.pixelsize

                self.tree.insert(
                    "",
                    "end",
                    values=(
                        class_name,
                        f"{center_x:.1f}",
                        f"{center_y:.1f}",
                        f"{area:.1f}",
                        f"{length:.1f}",
                    ),
                )

            except Exception as e:
                print(f"Error processing annotation: {e}")

    def save_table_as_csv(self):
        file_path = filedialog.asksaveasfilename(
            defaultextension=".csv", filetypes=[("CSV files", "*.csv")]
        )
        if not file_path:
            return

        with open(file_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["class", "x", "y", "area", "length"])
            for row_id in self.tree.get_children():
                row_data = self.tree.item(row_id)["values"]
                writer.writerow(row_data)

        # Image export logic
        export_dir = os.path.dirname(file_path)

        with open(self.tool.area_json_path, "r") as f:
            area_data = json.load(f)

        image_name = self.tool.image_name
        image_id = next(
            (
                img["id"]
                for img in area_data["images"]
                if img["file_name"] == image_name
            ),
            None,
        )
        if image_id is None:
            return

        image_path = os.path.join(self.tool.image_dir, image_name)
        cv_image = cv2.imread(image_path)
        instance_counter = {}

        for ann in area_data["annotations"]:
            if ann["image_id"] != image_id:
                continue

            if "bbox" not in ann:
                continue

            class_id = ann["category_id"]
            class_name = next(
                (
                    c["name"]
                    for c in area_data["categories"]
                    if c["id"] == class_id
                ),
                "",
            )
            x, y, w, h = map(int, ann["bbox"])
            cutout = cv_image[y : y + h, x : x + w]

            instance_counter[class_name] = (
                instance_counter.get(class_name, 0) + 1
            )
            export_name = (
                f"{class_name}_{image_name}_{instance_counter[class_name]}.png"
            )
            export_path = os.path.join(export_dir, export_name)
            cv2.imwrite(export_path, cutout)


if __name__ == "__main__":
    # Allow command-line usage: python script.py base_dir image_dir output_dir
    base_dir = sys.argv[1]
    image_dir = base_dir + "/images/"

    point_csv = base_dir + "/output/" + "annotations_points.csv"
    area_json = base_dir + "/output/" + "annotations_areas.json"
    color_csv = base_dir + "/" + "class_colors.csv"
    print(base_dir)
    print(image_dir)
    print(area_json)
    print(color_csv)

    tool = AnnotationTool(
        image_dir=image_dir,
        point_csv=point_csv,
        area_json=area_json,
        color_csv=color_csv,
    )
