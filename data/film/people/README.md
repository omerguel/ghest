# Bundled people models

These unmodified ONNX files match `data/ai_models.json`. `src/ai/infer.blood`
embeds them with `#load` for face detection and people masks. No runtime
download is needed. ONNX Runtime is still required.

| File | Model | License | Bytes |
| --- | --- | --- | --- |
| `yunet.onnx` | YuNet, 2023mar | MIT (`LICENSE.yunet`) | 232589 |
| `modnet.onnx` | MODNet, Xenova ONNX export | Apache-2.0 (`LICENSE.modnet`) | 25888640 |

YuNet SHA-256: `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`

MODNet SHA-256: `07c308cf0fc7e6e8b2065a12ed7fc07e1de8febb7dc7839d7b7f15dd66584df9`

- YuNet download: https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
- YuNet source: https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet
- YuNet license: https://raw.githubusercontent.com/opencv/opencv_zoo/main/models/face_detection_yunet/LICENSE
- MODNet download: https://huggingface.co/Xenova/modnet/resolve/main/onnx/model.onnx
- MODNet source: https://github.com/ZHKKKe/MODNet
- MODNet license: https://raw.githubusercontent.com/ZHKKKe/MODNet/master/LICENSE

Keep both license files with distributions that include these models.
