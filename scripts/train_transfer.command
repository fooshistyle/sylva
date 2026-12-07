#!/bin/zsh
# Entraîne MobileNetV2 en transfer learning sur le Mac (≈ 30 à 60 min)
cd "$(dirname "$0")/.."
source .venv/bin/activate
# Poids ImageNet téléchargés avec curl (contourne le problème de certificats SSL de Python)
mkdir -p ~/.keras/models
F=mobilenet_v2_weights_tf_dim_ordering_tf_kernels_1.0_224_no_top.h5
[ -f ~/.keras/models/$F ] || curl -L -o ~/.keras/models/$F \
  https://storage.googleapis.com/tensorflow/keras-applications/mobilenet_v2/$F
python scripts/train_transfer.py 2>&1 | tee models/transfer_log.txt
echo "\nTerminé. Tu peux fermer cette fenêtre."
