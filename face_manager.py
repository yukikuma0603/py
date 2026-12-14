import os
import pickle
import shutil
import cv2
import numpy as np
from PIL import Image

from config import DATASET_DIR, LABELS_PATH, MODEL_PATH
from detectors import preprocess_face_for_lbph


def create_lbph_recognizer():
  """建立並設定 LBPH 辨識器參數"""
  return cv2.face.LBPHFaceRecognizer_create(
      radius=1,
      neighbors=8,
      grid_x=8,
      grid_y=8,
  )


def read_label_map() -> dict:
  """讀取 labels.pickle，並統一轉為 {id: {'name': ..., 'code': ...}} 格式"""
  label_map = {}
  if LABELS_PATH.exists():
    try:
      with open(LABELS_PATH, "rb") as f:
        loaded_data = pickle.load(f)
      for k, v in loaded_data.items():
        if isinstance(v, str):
          label_map[k] = {"name": v, "code": ""}
        else:
          label_map[k] = v
    except Exception:
      label_map = {}
  return label_map


def load_face_model():
  """載入已訓練完成的 LBPH 模型與標籤對應表"""
  recognizer = None
  label_map = {}
  has_custom_model = False

  if MODEL_PATH.exists() and LABELS_PATH.exists():
    try:
      recognizer = create_lbph_recognizer()
      recognizer.read(str(MODEL_PATH))
      label_map = read_label_map()
      if len(label_map) > 0:
        has_custom_model = True
    except Exception:
      pass

  return recognizer, label_map, has_custom_model


def rebuild_model_files(current_label_map: dict):
  """依 dataset 目錄現況重新訓練 LBPH 模型（含水平翻轉資料增強）"""
  all_faces = []
  all_ids = []
  new_label_map = {}

  if DATASET_DIR.exists():
    name_list = sorted([
        d
        for d in os.listdir(DATASET_DIR)
        if (DATASET_DIR / d).is_dir()
    ])
    for current_id, name in enumerate(name_list):
      existing_code = ""
      for _, v in current_label_map.items():
        if v.get("name") == name:
          existing_code = v.get("code", "")
          break
      new_label_map[current_id] = {"name": name, "code": existing_code}

      person_dir = DATASET_DIR / name
      for img_name in os.listdir(person_dir):
        if img_name.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
          img_path = person_dir / img_name
          try:
            pil_img = Image.open(img_path).convert("L")
            face_arr = np.array(pil_img)
            face_arr = preprocess_face_for_lbph(
                cv2.resize(face_arr, (200, 200))
            )

            all_faces.append(face_arr)
            all_ids.append(current_id)

            # 水平翻轉資料增強
            all_faces.append(cv2.flip(face_arr, 1))
            all_ids.append(current_id)
          except Exception:
            pass

  if len(all_faces) > 0:
    recognizer = create_lbph_recognizer()
    recognizer.train(all_faces, np.array(all_ids))
    recognizer.save(str(MODEL_PATH))
    with open(LABELS_PATH, "wb") as f:
      pickle.dump(new_label_map, f)
  else:
    for path in (MODEL_PATH, LABELS_PATH):
      if path.exists():
        path.unlink()


def register_person_and_train(
    person_name: str, person_code: str, uploaded_files, face_cascade
) -> tuple[bool, int]:
  """儲存新人物訓練影像並重建 LBPH 模型，回傳 (是否成功, 成功儲存張數)"""
  from detectors import extract_face_roi

  label_map = read_label_map()
  person_folder = DATASET_DIR / person_name
  person_folder.mkdir(parents=True, exist_ok=True)

  saved_count = 0
  for uploaded_file in uploaded_files:
    try:
      pil_gray = Image.open(uploaded_file).convert("L")
      gray_np = np.array(pil_gray)
      face_roi = extract_face_roi(gray_np, face_cascade)
      if face_roi is not None:
        file_name = f"face_{os.urandom(4).hex()}.jpg"
        cv2.imwrite(str(person_folder / file_name), face_roi)
        saved_count += 1
    except Exception:
      pass

  temp_map = dict(label_map)
  updated_existing = False
  for k, v in temp_map.items():
    if v.get("name") == person_name:
      temp_map[k] = {"name": person_name, "code": person_code}
      updated_existing = True
      break
  if not updated_existing:
    next_id = (max(temp_map.keys()) + 1) if temp_map else 0
    temp_map[next_id] = {"name": person_name, "code": person_code}

  rebuild_model_files(temp_map)
  success = saved_count > 0 and MODEL_PATH.exists() and LABELS_PATH.exists()
  return success, saved_count


def update_person_info(
    label_map: dict, selected_id, old_name: str, new_name: str, new_code: str
):
  """更新人物姓名與編號、重新命名資料夾並重建模型"""
  old_folder = DATASET_DIR / old_name
  new_folder = DATASET_DIR / new_name

  if old_folder.exists() and old_folder != new_folder:
    if new_folder.exists():
      shutil.rmtree(new_folder)
    old_folder.rename(new_folder)

  label_map[selected_id] = {"name": new_name, "code": new_code}
  rebuild_model_files(label_map)


def delete_person_model(label_map: dict, target_name: str):
  """刪除指定人物資料夾與標籤並重建模型"""
  target_folder = DATASET_DIR / target_name
  if target_folder.exists():
    shutil.rmtree(target_folder)

  updated_label_map = {
      k: v for k, v in label_map.items() if v.get("name") != target_name
  }
  rebuild_model_files(updated_label_map)
