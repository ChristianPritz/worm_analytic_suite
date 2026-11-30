# Worm Analytic Suite

Tools for processing ZEISS `.czi` images into image tiles and COCO annotations using YOLO models.

## Install once

You need **Conda** and a terminal (or Anaconda Prompt). Keep the whole repository folder: `environment.yml`, `setup.py`, `requirements.txt`, `class_colors.csv`, and the `code/` folder work together. The `examples/` folder contains example workflows.

Open a terminal **in the repository folder** (the folder containing this README). If needed, get there with `cd "/full/path/to/worm_analytic_suite"`, using the actual folder location on your computer. Then copy and run:

```bash
conda env create -f environment.yml
conda activate worm_analytic_suite
python -c "from CZI_slicer import Slicer; print('Installation OK')"
```

The first command can take several minutes. If the last command prints `Installation OK`, the installation worked. Each time you open a new terminal, run `conda activate worm_analytic_suite` before using the tools.

## Process a CZI image

You must supply your own `.czi` image and two trained YOLO `.pt` files: one **segmentation** model and one **pose/keypoint** model. These large files are not included in the repository.


## Example workflow

See [examples/workflow_process_czi.py](examples/workflow_process_czi.py) for the longer analysis workflow after CZI processing. It is a lab example with machine-specific paths and exploratory plotting code, so edit those paths and sections for your own data. For a first CZI processing run, use the command above.



