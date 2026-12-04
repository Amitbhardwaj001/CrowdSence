# Training CSRNet (dense-crowd counting)

YOLO misses people once they block each other (roughly above 2 people/m²). CSRNet estimates the
count from a density map instead. Once `models/csrnet.pth` exists, CrowdSense uses it automatically
for dense zones; the camera panel then shows the counting method as "CSRNet density map".

## How big is it?

| Item | Size | Where it lives |
|---|---|---|
| ShanghaiTech dataset (Part A + B, images and head annotations) | ~330 MB download | Colab / your disk while training |
| ImageNet VGG-16 starting weights (downloaded automatically) | ~530 MB | PyTorch cache while training |
| Density-map cache (made on the first run) | ~30-60 MB | `data/csrnet_cache` |
| **Trained model `csrnet.pth`** | **65 MB** | `models/` in CrowdSense: the only file you keep |

About **1 GB** in total during training, and only the **65 MB model** on your laptop afterwards.
Use a GPU: on a laptop CPU training takes days. Google Colab's free T4 GPU is enough (very roughly an
hour for 200 epochs on Part B; it depends on the GPU Colab gives you).

## Steps (Google Colab, free GPU)

1. **Get the dataset.** Search Kaggle for "ShanghaiTech crowd counting" and download the zip (a free
   Kaggle account is needed), or use the Google Drive link in the original CSRNet repository
   (github.com/leeyeehoo/CSRNet). Upload the zip to your Google Drive.
2. **Open Colab:** colab.research.google.com → *New notebook* → *Runtime* → *Change runtime type* →
   **T4 GPU** → *Save*.
3. **Get the code** (run each block in a cell):
   ```python
   !git clone https://github.com/Amitbhardwaj001/CrowdSence.git
   %cd CrowdSence
   ```
   If the repository is private, upload a zip of the project instead and unzip it with `!unzip`.
4. **Unpack the dataset from Drive:**
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   !unzip -q "/content/drive/MyDrive/<your-zip-name>.zip" -d /content/shanghaitech
   !find /content/shanghaitech -maxdepth 4 -type d -name "part_*"
   ```
   The last line shows where `part_A` and `part_B` are. `--data` must be the folder **above** them.
5. **Quick check (1 minute):**
   ```python
   !python -m crowdsense.vision.train_csrnet --data /content/shanghaitech/ShanghaiTech --part B --epochs 2 --limit 20 --eval-every 1
   ```
   It should print "device cuda" and two epoch lines.
6. **Train for real:**
   ```python
   !python -m crowdsense.vision.train_csrnet --data /content/shanghaitech/ShanghaiTech --part B --epochs 200
   ```
   Every 5 epochs it prints the test error (MAE = average number of people the count is off by per
   image) and saves the best model so far. The CSRNet paper reports an MAE of about 10.6 on Part B
   with longer training; this shorter setup will usually land somewhat above that.
   If Colab disconnects, the best model so far is already saved; copy it out (step 7) before
   starting again.
7. **Download the model:**
   ```python
   from google.colab import files
   files.download('models/csrnet.pth')
   files.download('models/csrnet_metrics.json')
   ```
8. **Install it:** put both files in `crowdsense\models\` on your laptop and restart `start.bat`.
   CrowdSense's environment already has PyTorch, so nothing else needs installing.

## Options

| Flag | Default | Meaning |
|---|---|---|
| `--part` | `B` | `B` = street CCTV (best for CrowdSense), `A` = very dense internet photos, `AB` = both |
| `--epochs` | 200 | training rounds over all images |
| `--batch` | 8 | image crops per step; lower it if the GPU runs out of memory |
| `--crop` | 256 | crop size in pixels (multiple of 8) |
| `--eval-every` | 5 | how often to test and save the best model |
| `--limit` | – | use only N images (quick check) |

## Notes

- `*.pth` files are in `.gitignore`, so the model is not pushed to GitHub. Keep a copy (for example
  in Google Drive) and copy it into `models\` on the expo laptop.
- ShanghaiTech is published for research use; credit it (Zhang et al., CVPR 2016) if you show the model.
- For the expo, say what the model was trained on and its test MAE from `csrnet_metrics.json`.
