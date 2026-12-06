from pathlib import Path
import cv2
import numpy as np
import os
from ultralytics import YOLO

baseline = YOLO('runs/cross_dataset/baseline_aegis/weights/best.pt')
multi    = YOLO('runs/cross_dataset/multi_source/weights/best.pt')
print('Models loaded')

img_dir = Path('demo_images')
images = sorted(list(img_dir.glob('*.jpg')) + list(img_dir.glob('*.png')))
print(f'Found {len(images)} images\n')

out_dir = Path('demo_results/comparison')
out_dir.mkdir(parents=True, exist_ok=True)

for i, img_path in enumerate(images, 1):
    print(f'[{i}/{len(images)}] {img_path.name}')
    orig = cv2.imread(str(img_path))
    h, w = orig.shape[:2]
    scale = 640 / h
    orig = cv2.resize(orig, (int(w*scale), 640))

    r1 = baseline.predict(str(img_path), conf=0.25, verbose=False)[0]
    p1 = cv2.cvtColor(r1.plot(), cv2.COLOR_RGB2BGR)
    p1 = cv2.resize(p1, (orig.shape[1], 640))
    n1 = len(r1.boxes) if r1.boxes is not None else 0

    r2 = multi.predict(str(img_path), conf=0.25, verbose=False)[0]
    p2 = cv2.cvtColor(r2.plot(), cv2.COLOR_RGB2BGR)
    p2 = cv2.resize(p2, (orig.shape[1], 640))
    n2 = len(r2.boxes) if r2.boxes is not None else 0

    cv2.putText(orig, 'Original', (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,255,255), 2)
    cv2.putText(p1, f'Baseline ({n1})', (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,165,255), 2)
    cv2.putText(p2, f'Multi-source ({n2})', (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

    comp = np.hstack([orig, p1, p2])
    save_path = out_dir / f'compare_{img_path.stem}.jpg'
    cv2.imwrite(str(save_path), comp)
    print(f'  Baseline: {n1} | Multi-source: {n2}')
    print(f'  Opening: {save_path.name}')

    os.startfile(str(save_path.resolve()))

    # Wait until user presses Enter
    input('  >>> Close the image, then press Enter for next one...')

print('\nAll done!')