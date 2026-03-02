# Dog vs Cat Transfer Learning Classifier

A binary classifier using TensorFlow and MobileNetV2 trained on the Oxford-IIIT Pet Dataset.

## Setup

1. Install dependencies:
   ```
   pip install tensorflow tensorflow-datasets numpy
   ```

Run python train.py to train and save the model.

Create a folder named test/ and add .jpg or .png images.

Run python test.py to see predictions.

How it works

Uses Transfer Learning with MobileNetV2 (pre-trained on ImageNet).

Maps Oxford-IIIT species labels (1=Cat, 2=Dog) to binary outputs.

Processes images at 224x224 resolution.
