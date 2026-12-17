FROM python:3.12-slim
RUN pip install --no-cache-dir opencv-python-headless==4.10.0.84 numpy==2.1.3
ADD https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx /modelle/yunet.onnx
ADD https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx /modelle/sface.onnx
COPY gesichter.py /app/gesichter.py
CMD ["python", "-u", "/app/gesichter.py"]
