import cv2
import numpy as np
import streamlit as st
import torch
import torchvision.models as models

from config import COCO_INSTANCE_CATEGORY_NAMES


@st.cache_resource
def load_detection_model():
  """載入預訓練 Faster R-CNN 物件與人物偵測模型"""
  model = models.detection.fasterrcnn_resnet50_fpn(
      weights=models.detection.FasterRCNN_ResNet50_FPN_Weights.DEFAULT
  )
  model.eval()
  return model


@st.cache_resource
def load_face_cascade():
  """載入 OpenCV 內建正面人臉 Haar 分類器"""
  cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
  return cv2.CascadeClassifier(cascade_path)


def preprocess_face_for_lbph(gray_face_200: np.ndarray) -> np.ndarray:
  """使用 CLAHE 對 200x200 灰階人臉做局部對比度與光照正規化"""
  clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
  return clahe.apply(gray_face_200)


def extract_face_roi(
    gray_image: np.ndarray,
    face_cascade,
    target_size=(200, 200),
    padding_ratio=0.15,
    fallback_top_ratio=0.75,
):
  """
    從灰階影像擷取人臉區域（註冊與辨識共用）：
    1. 優先以 Haar Cascade 偵測最大人臉並外擴 padding_ratio
    2. 未偵測到正面人臉時，退回取上方 fallback_top_ratio 區域
    """
  if gray_image is None or gray_image.size == 0:
    return None

  h, w = gray_image.shape[:2]
  faces = face_cascade.detectMultiScale(
      gray_image,
      scaleFactor=1.1,
      minNeighbors=5,
      minSize=(45, 45),
  )

  if len(faces) > 0:
    fx, fy, fw, fh = max(faces, key=lambda box: box[2] * box[3])
    pad_w = int(fw * padding_ratio)
    pad_h = int(fh * padding_ratio)
    x0 = max(0, fx - pad_w)
    y0 = max(0, fy - pad_h)
    x1 = min(w, fx + fw + pad_w)
    y1 = min(h, fy + fh + pad_h)
  else:
    x0, y0, x1, y1 = 0, 0, w, max(1, int(h * fallback_top_ratio))

  roi = gray_image[y0:y1, x0:x1]
  if roi.size == 0:
    return None

  resized = cv2.resize(roi, target_size, interpolation=cv2.INTER_AREA)
  return preprocess_face_for_lbph(resized)


def filter_valid_indices(boxes, labels, scores):
  """過濾低信心分數與高度重疊的人物框（簡化版 NMS）"""
  valid_indices = []
  for i, (bbox, label_idx, score) in enumerate(zip(boxes, labels, scores)):
    eng_name = COCO_INSTANCE_CATEGORY_NAMES[label_idx]
    if eng_name == "person":
      if score >= 0.7:
        is_redundant = False
        for j in valid_indices:
          if COCO_INSTANCE_CATEGORY_NAMES[labels[j]] != "person":
            continue
          jb = boxes[j]
          inter_x0 = max(bbox[0], jb[0])
          inter_y0 = max(bbox[1], jb[1])
          inter_x1 = min(bbox[2], jb[2])
          inter_y1 = min(bbox[3], jb[3])
          inter_area = max(0, inter_x1 - inter_x0) * max(
              0, inter_y1 - inter_y0
          )
          box_area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
          if inter_area / (box_area + 1e-5) > 0.3:
            is_redundant = True
            break
        if not is_redundant:
          valid_indices.append(i)
    else:
      if score >= 0.65:
        valid_indices.append(i)
  return valid_indices
