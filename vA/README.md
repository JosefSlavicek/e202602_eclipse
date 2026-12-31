# The eclipse pipeline

It makes finished pictures of the solar corona from raw photos (`.NEF`) of a total eclipse. How to run it is described in the [main README](../README.md).

- [`pipeline.ipynb`](pipeline.ipynb) explains all the steps, with pictures. Best place to start.
- [`pipeline.py`](pipeline.py) does the same without explanations.
- [`eclipse_vA`](eclipse_vA) is the code of the steps.

## The steps

| Step | Files in `eclipse_vA` |
|---|---|
| Read the photos and measure the errors of the sensor from `darks` and `flats` | `inputs.py`, `darkcal.py`, `flatcal.py` |
| Correct each photo of the eclipse (a "light") | `lightprep.py` |
| Find the Moon in each light | `moon.py` |
| Align all lights by their corona | `register.py` |
| Measure how bright each light is compared with the others | `brightness.py` |
| Measure the Moon's edge exactly | `moon_edge.py` |
| Merge all lights into one image | `merge.py` |
| Even out the brightness, so that the whole corona is visible | `gray.py`, `evening.py`, `prominences.py`, `fill.py`, `contrast.py` |
| Sharpen the fine structures | `sharpen.py` |
| Merge the lights again in color, and make the finished pictures | `color.py`, `looks.py` |

`squares.py` and `rings.py` have helpers for several steps, and `display.py` draws the pictures in the notebook.

## What it saves

- `lights/`: the corrected lights, about 40 GB. Only the pipeline needs them.
- `merged.npy`: the merged image, in brightness per second.
- `gray.png` and `sharpened.png`: the whole corona in gray, before and after sharpening.
- `daylight.png`, `dusk_glow_soft.png`, `dusk_glow_medium.png` and `dusk_glow_strong.png`: the finished pictures.
