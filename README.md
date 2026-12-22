# ONNX Runtime examples for Unity

[![upm](https://img.shields.io/npm/v/com.github.asus4.onnxruntime?label=upm)](https://www.npmjs.com/package/com.github.asus4.onnxruntime)

Examples of [ONNX Runtime Unity Plugin](https://github.com/asus4/onnxruntime-unity).

**Yolox-Nano**  

<https://github.com/asus4/onnxruntime-unity-examples/assets/357497/96ed9913-41b7-401d-a634-f0e2de4fc3c7>

**NanoSAM**  

<https://github.com/asus4/onnxruntime-unity-examples/assets/357497/5e2b8712-87cc-4a3a-82b7-f217087a0ed1>

**Yolo11 Seg**  

<https://github.com/user-attachments/assets/93c3dccd-569c-4a93-826b-0c9b5b60ebe9>

**Supertonic TTS**  

<https://github.com/user-attachments/assets/0f8d6465-2835-475c-b90d-c08f5befd5dd>

**Motionblicks**

<https://github.com/user-attachments/assets/1822e1fa-7ea2-49ba-bdb3-886c9d71457e>

## Tested environment

- Unity: 6000.7.1f1 (LTS)
- ONNX Runtime: 1.32.0
- macOS, iOS, Android. Windows and Linux are not tested with this version yet.
  - Complete List for [:link: Supported Execution Providers](https://github.com/asus4/onnxruntime-unity?tab=readme-ov-file#execution-providers)

## How to Run

### Try all examples

> [!IMPORTANT]  
> Install [Git-LFS](https://git-lfs.github.com/) to try this repository.

ONNX examples are available in the `Assets/Examples` folder. Pull the repository and open the project in Unity.

The following demos are available:

- [MobileOne](https://github.com/apple/ml-mobileone): Image classification
- [Yolox](https://github.com/Megvii-BaseDetection/YOLOX): Object detection
- [RT-DETRv2](https://github.com/lyuwenyu/RT-DETR): Object detection
- [PicoDet](https://github.com/PaddlePaddle/PaddleDetection/blob/release/2.9/configs/picodet/README_en.md): Object detection
- [NanoSAM](https://github.com/NVIDIA-AI-IOT/nanosam/): Object Segmentation
- [Yolo11-Seg](https://github.com/ultralytics/ultralytics/tree/main/examples/YOLOv8-Segmentation-ONNXRuntime-Python): Object detection and segmentation
- [RTMPose](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose): Multi-person 2D pose estimation (YOLOX person detection + RTMPose-t)
- [Supertonic TTS](https://github.com/supertone-inc/supertonic): Text to Speech
- [MotionBricks](https://github.com/NVlabs/motionbricks): Click-to-move character animation, generated in real time from a single standing pose. The character is the [SOMA](https://github.com/NVlabs/SOMA-X) body model (Apache-2.0). The MotionBricks ONNX model (758 MB) downloads from the original repository on first use, under the [NVIDIA Open Model Agreement](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-agreement/).

### Install pre-built ONNX Runtime via Unity Package Manager (UPM)

Add the following `scopedRegistries` and `dependencies` in `Packages/manifest.json` to install the ONNX Runtime plugin into your project.  
Check out the [asus4/onnxruntime-unity](https://github.com/asus4/onnxruntime-unity) repository for more details.

```json
  "scopedRegistries": [
    {
      "name": "NPM",
      "url": "https://registry.npmjs.com",
      "scopes": [
        "com.github.asus4"
      ]
    }
  ]
  "dependencies": {
    // Core library
    "com.github.asus4.onnxruntime": "0.5.0",
    // (Optional) Utilities for Unity
    "com.github.asus4.onnxruntime.unity": "0.5.0",
    ... other dependencies
  }
```

## How to convert Onnx to Ort format

On the mobile platform, the *.onnx model is not recommended, although it's supported. Convert the Onnx model to Ort format.

Please refer to the [ORT model format](https://onnxruntime.ai/docs/performance/model-optimizations/ort-format-models.html) for more details.

```sh
# Recommend using python virtual environment
pip install onnx
pip install onnxruntime

# In general,
# Use --optimization_style Runtime, when running on mobile GPU
# Use --optimization_style Fixed, when running on mobile CPU
python -m onnxruntime.tools.convert_onnx_models_to_ort your_onnx_file.onnx --optimization_style Runtime
```

## Acknowledgements

- [PINTO_model_zoo](https://github.com/PINTO0309/PINTO_model_zoo): Some ORT models are converted from this repository.

## License

My code is licensed under MIT.  
Please refer to the original licenses of each example in the `Assets/Samples/*` folder.

```markdown
MIT License

Copyright (c) Koki Ibukuro

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
