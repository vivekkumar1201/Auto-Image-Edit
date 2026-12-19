# Depth-aware object relocation

Open index.html for the interactive horizon experiment. It copies an outlined object. The standalone Python pipeline below moves it and fills its old location. Both use the bottom center of the selection as the floor contact.

## Cloud or Mac setup

Use Python 3.12. From this directory run

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python relocate.py court.png moved.png --box 25 35 31 31 --target 150 100 --horizon 20
python relocate.py court.png moved-depth.png --mask ball.png --target 150 100 --depth z.npy
```

Replace the filenames and example pixel coordinates with your own. Use upright images with orientation baked into pixels. Coordinates start at top left. The box contains x, y, width and height for GrabCut. Alternatively supply a grayscale PNG with object 255 and background 0. Choose a new output path each run.

For a level camera and flat floor, give the horizon row in pixels. For depth mode provide an aligned H×W NumPy array of positive optical-axis distances in consistent units. Unknown values can be zero. The code checks a small patch below each contact and rejects sparse or mixed support. A relative disparity visualization cannot supply these ratios. A 5% tolerance for nearer occluders is a starting heuristic. The object is a flat cutout, clipped at frame edges. OpenCV Telea fills small holes but can smear structured backgrounds. Include a separate shadow-removal stage in future work.

## Reading Background Reprojection

The uploaded paper simulates a camera change with a preserved foreground. Here the camera stays fixed and one instance moves. The paper's Wide2Long pairs measure a different task. Section 4 reports a 450/50/100 split. Table 3 gives the following 512-pixel results.

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---:|---:|---:|
| Identity |15.52|0.6286|0.3754|
| Crop 1.1× |16.07|0.6358|0.3544|
| Full |12.95|0.5501|0.5641|

The proposed background-compression measurement has zero valid cases. Baselines have only 19. Report detection coverage alongside conditional errors. The perspective baseline uses zero strength and duplicates identity. The 81.20% mean size error has a 251.27 percentage-point standard deviation, so inspect outliers and report medians. These are paper results, not a replication.

Table 4 supports testing layered visibility and alpha compositing. Removing redundancy reduction improved SSIM to 0.5799. Changing CoAtNet or removing the alpha filter shifted SSIM by less than 0.002. Evaluate edge quality directly before funding matting training. Table 7 favors disabling plane scaling in that experiment. This does not test rigid-object scale under a specified move. Table 9 ranks IWOA last under an equal budget. Section 3.7's per-image predictor was untrained. Start with analytic projection and two layers. Relative Depth Anything V2 Small output needs calibration or a metric replacement.

## Training decision

Use held-out real moves and the protocol in RESEARCH.md. Compare fixed size, known geometry and estimated geometry with identical masks. Record contact and diameter errors before inpainting. If errors cluster around mixed surfaces, train a small support-confidence model on labeled valid/invalid contact patches with scenes split by location. An Apple Silicon Mac can use PyTorch MPS when available for that experiment. No training or GPU is needed for this baseline.
