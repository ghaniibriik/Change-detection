# Desk Change Detection - WHAT vs WHERE

Fresh AI graduate thesis simplified to 50 lines that runs on CPU.

**Thesis:** Automatic detection for new urban changes in satellite imagery (Python / PyTorch / U-Net + dual attention from medical field).

**This demo:** Same idea on desk photos - before (empty) vs after (+cup).

## What it does
- `before.jpg` vs `after.jpg` -> `diff = abs(after-before)` -> `mask = diff > 0.15`
- White blob = where something new appeared
- `ChannelAttention` = WHAT matters (building vs shadow)
- `SpatialAttention` = WHERE + keeps straight lines, kills noise

## Run (Colab, no GPU needed)
```python
# synthetic test - no files needed
python demo.py
```
For real photos, uncomment `load_real` part at bottom.

For iPhone `.heic` photos in Colab:
```python
!pip install -q pillow-heif
from pillow_heif import register_heif_opener
register_heif_opener()
```

## Results
- `Before / After + new building / Diff / Change mask`
- Tested on synthetic 128x128 + real desk 256x256 from phone, same angle

## Next
- Auto-align for shaky phone (ECC / ORB)
- Adaptive threshold + morphology clean
- Feed real photos through WHAT/WHERE blocks, not just random tensor

Built by AI engineer - PyTorch, U-Net, attention. Open to Computer Vision freelance.
