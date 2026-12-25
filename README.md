# Computer vision with PyTorch
Angeliki Vasili · Harokopio University of Athens

I compared nine models on three tasks. The notebooks move from predicting a single class per image to locating pedestrians with boxes and assigning a label to each pixel.

![SegFormer example with input, reference mask, prediction and error map](segformer-example.png)

*Oxford-IIIT Pet test image 0. White pixels in the rightmost panel mark errors.*

## Results
Each table reports one saved Colab run. Training settings and pretrained weights vary across models. Compare scores within each task.

### [Image classification · CIFAR-10](01_image_classification.ipynb)

| Model | Test accuracy |
|---|---:|
| AlexNet | 86.78% |
| VGG-16 | **88.61%** |
| ResNet-18 | 85.09% |

VGG-16 led AlexNet by 1.83 percentage points after three epochs. The test set was monitored during training. A separate validation split would allow a more independent final evaluation.


### [Pedestrian detection · Penn-Fudan](02_pedestrian_detection.ipynb)

| Detector | AP@0.50 | AP@0.50:0.95 |
|---|---:|---:|
| Faster R-CNN | **0.964** | **0.806** |
| RetinaNet | 0.896 | 0.704 |
| FCOS | 0.954 | 0.798 |

Faster R-CNN led FCOS by 0.008 in AP averaged over IoU thresholds. With 136 training images and 34 test images, the ranking may depend on the split. The notebook also explores confidence thresholds and non-maximum suppression.


### [Semantic segmentation · Oxford-IIIT Pet](03_semantic_segmentation.ipynb)

| Model | Mean IoU | Pixel accuracy | Border IoU |
|---|---:|---:|---:|
| U-Net | 0.513 | 76.38% | 0.253 |
| DeepLabV3 | 0.705 | 88.09% | **0.472** |
| SegFormer | **0.727** | **89.77%** | 0.471 |

SegFormer led on mean IoU, yet its border IoU was only 0.471 compared with 0.895 for the background. The boundary was the hardest of the three classes for every model.

## Run the notebooks

In Google Colab, upload one notebook at a time, select a GPU runtime and run all cells in order. Start a fresh runtime for each task. The first cell installs extra packages. Download any checkpoints you want to keep before the runtime is deleted.

For local use, open a fresh Python environment with compatible PyTorch and Torchvision builds and run

```bash
python -m pip install -r requirements.txt
python -m jupyter lab
```

Internet access is required for datasets and pretrained weights. Data downloads to ./data. Remove or move existing .pth checkpoints for a fresh training run. Saved figures show selected examples. Scores and timings can vary across runs and hardware.
