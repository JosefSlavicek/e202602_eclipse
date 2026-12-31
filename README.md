# My attempt to capture and process Solar eclipse images

<a href="results/dusk_glow_soft.png">
  <img src="results/dusk_glow_soft_crop.png" width="100%" alt="Processed solar eclipse composite">
</a>

As a hobby project, I tried my first astrophotography: capturing and processing images of the total solar eclipse of August 12th, 2026, from Trigaza Norte o La Zapatera, Spain. The picture above is merged from many photos with exposure times from 1/8000 s to 0.77 s. There are [other versions](results/) of it.

**All my raw photos are freely available: [download them from Zenodo](https://doi.org/10.5281/zenodo.25825406).**

**Start with the notebook [`vA/pipeline.ipynb`](vA/pipeline.ipynb).** It explains the whole processing step by step, with pictures, and you can read it without running anything.

I consider the result acceptable, but there's still room for improvement:

- The input images were slightly out of focus.
- The sharpening introduces some artifacts, for example dark halos around small bright dots. Don't trust every small curl close to the Moon.
- The final colors are strongly rooted in what was really captured, but optimized for beauty, not for scientific correctness.
- I don't even attempt to compensate for seeing, temporal changes of the corona, and sky brightness changes during the eclipse.

On the positive side, the step that sharpens linear structures (the coronal streamers) works nicely — see `WaveFilter` in [`vA/eclipse_vA/sharpen.py`](vA/eclipse_vA/sharpen.py), a sliding-patch FFT-smoothed unsharp mask.

## What is here

- [`vA`](vA): the processing, from raw photos to finished pictures.
- [`results`](results): the finished pictures in full resolution.
- [`camera`](camera): scripts I used for controlling the camera, including various experiments. Useless for anyone else.

## Running it

The whole pipeline was tested on Linux with an NVIDIA RTX 3090 GPU (24 GB VRAM) and RAM limited to 24 GB. It takes about an hour, and needs about 40 GB of free disk space, in addition to the raw photos. To run it:

1. Download the raw photos (10 GB) from Zenodo: [10.5281/zenodo.25825406](https://doi.org/10.5281/zenodo.25825406). Unpack the ZIP into an empty folder. You get `lights`, `darks` and `flats`.
2. Install [ExifTool](https://exiftool.org), and set up the environment from [`environment.yml`](environment.yml):
   ```
   conda env create -f environment.yml
   conda activate e202602_eclipse
   ```
3. Run the pipeline, with your own folders:
   ```
   python vA/pipeline.py --nef-dir /path/to/raws --workdir /path/to/output
   ```
