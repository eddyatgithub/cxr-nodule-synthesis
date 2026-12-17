#!/bin/bash
# Download the published lung segmentation weights (MIT licence) and check them.
set -e
curl -L -o weights/unet-6v.pt https://raw.githubusercontent.com/IlliaOvcharenko/lung-segmentation/9db34596b7d4390d9277421d219b25712bd27b71/models/unet-6v.pt
python - <<'PY'
import hashlib
h = hashlib.sha256(open('weights/unet-6v.pt', 'rb').read()).hexdigest()
assert h == '300bed9f54b07b07be38331f3764adb7f0c2b33cc1995fc80cf086f782377bda', h
print('weights/unet-6v.pt OK')
PY
