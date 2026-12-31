# My attempt to capture and process Solar eclipse images

<a href="results/dusk_glow_soft.png">
  <img src="results/dusk_glow_soft_crop.png" width="100%" alt="Processed solar eclipse composite">
</a>

As a hobby project, I tried my first astrophotography: capturing and processing images of the total solar eclipse of August 12th, 2026, from Trigaza Norte o La Zapatera, Spain. The picture above is made from 175 raw photos with exposure times from 1/8000 s to 0.77 s. There is also [another version](results/daylight.png), with a brighter sky and without the glow.

**Start with the notebook [`vA/pipeline.ipynb`](vA/pipeline.ipynb).** It explains the whole processing step by step, with pictures, and you can read it without running anything.

I consider the result acceptable, but there's still room for improvement:

- The sharpening introduces some artifacts, for example dark halos around small bright dots. Don't trust every small curl close to the Moon.
- The colors are real, but the brightness is not: it is evened out, to show the bright inner corona and the faint outer corona together. The glow is just a matter of taste.
- Changes of the sky's brightness during totality are not corrected.

On the positive side, the step that sharpens linear structures (the coronal streamers) works nicely — see `WaveFilter` in [`vA/eclipse_vA/sharpen.py`](vA/eclipse_vA/sharpen.py), a sliding-patch FFT-smoothed unsharp mask.

## What is here

- [`vA`](vA): the processing, from raw photos to finished pictures.
- [`results`](results): the finished pictures in full resolution.
- [`camera`](camera): scripts I used for controlling the camera, focusing and planning, including various experiments.

## Running it

You'll need Linux, an NVIDIA GPU, about 40 GB of disk space, and about an hour of time. I ran it on RTX 3090 with 24 GB of memory.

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

If you have more GPUs, choose one with `CUDA_VISIBLE_DEVICES`, for example `CUDA_VISIBLE_DEVICES=1 python vA/pipeline.py ...`.
