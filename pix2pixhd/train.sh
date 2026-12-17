#!/bin/bash
# Train the nodule generator: pix2pixHD with single-channel images and resize-convolution upsampling, two rounds of 3,100 epochs.
# Run from the repository root after prepare/make_generator_patches.py. Each round takes days on one GPU.
# EPOCHS (constant learning rate) and DECAY can be lowered for a quick test;
# a checkpoint is written every 10 epochs, so EPOCHS + DECAY must be a multiple of 10.
set -e
ROOT=$(pwd); EPOCHS=${EPOCHS:-3000}; DECAY=${DECAY:-100}
if [ ! -d third_party/pix2pixHD ]; then
  git clone https://github.com/NVIDIA/pix2pixHD third_party/pix2pixHD
  git -C third_party/pix2pixHD checkout 14b3b3c7fff413086e3b58df52096f16b6891172
  git -C third_party/pix2pixHD apply "$ROOT/pix2pixhd/grayscale_and_resize_conv.patch"
  git -C third_party/pix2pixHD apply "$ROOT/pix2pixhd/python_compat.patch"
fi
cd third_party/pix2pixHD
OPT="--dataroot $ROOT/data/generator_patches --label_nc 0 --input_nc 1 --output_nc 1 --netG global --ngf 64 --norm batch --use_dropout
     --no_instance --no_flip --no_vgg_loss --resize_or_crop none --fineSize 256 --batchSize 4 --lr 0.0002 --niter $EPOCHS --niter_decay $DECAY"
python train.py --name nodule_round1 $OPT
python train.py --name nodule_round2 $OPT --load_pretrain ./checkpoints/nodule_round1
mkdir -p "$ROOT/weights"
if [ -e "$ROOT/weights/generator.pth" ]; then
  # never overwrite an existing generator (for example the one used in the paper)
  cp checkpoints/nodule_round2/latest_net_G.pth "$ROOT/weights/generator_retrained.pth"
  echo "weights/generator.pth exists; the new generator was saved as weights/generator_retrained.pth (use synth/synthesize.py --gen)"
else
  cp checkpoints/nodule_round2/latest_net_G.pth "$ROOT/weights/generator.pth"
fi
