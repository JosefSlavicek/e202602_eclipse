# My attempt to capture and process Solar eclipse images

<a href="results/dusk_glow_soft.png">
  <img src="results/dusk_glow_soft.png" width="100%" alt="Processed solar eclipse composite">
</a>

As a hobby project, I tried my first astrophotography: capturing and processing images of the total solar eclipse of August 12th, from Trigaza Norte o La Zapatera, Spain. I consider the result acceptable, but there's still huge room for improvement:

- The image is grayscale, while the actual thing was rich in fascinating colors.
- There is heavy postprocessing, which introduces some unpleasant artifacts (1px white ring around Moon, unnatural variations of corona brightness, variations of background brightness).
- My postprocessing gets confused by the brightest inner corona, so I had to extend the Moon's limb, sacrificing some beautiful protuberances.
- It doesn't model the effects of the atmosphere.

On the positive side, the postprocessing step that sharpens linear structures (the coronal streamers) works nicely — see `WaveFilter` in [`vA/eclipse_vA/sharpen.py`](vA/eclipse_vA/sharpen.py), a sliding-patch FFT-smoothed unsharp mask.

## Running it

You'll need a CUDA-capable GPU. I successfully ran it on machine with 32GB RAM and NVIDIA RTX 3090 GPU.

1. Get the raw data: [`josefslavicek/e202602-eclipse-data2`](https://www.kaggle.com/datasets/josefslavicek/e202602-eclipse-data2) on Kaggle.
2. Set up the environment from [`environment.yml`](environment.yml):
   ```
   conda env create -f environment.yml
   conda activate e202602_eclipse
   ```
3. Run the pipeline (swap in your own data path):
   ```
   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 python vA/pipeline.py \
       --nef-dir /home/slavik/e202602_eclipse/my_raws
   ```
