import cv2
import numpy as np
import streamlit as st
import torch
import torchvision.transforms as trns
from PIL import Image

from config import (
    COCO_INSTANCE_CATEGORY_NAMES,
    COCO_ZH_NAMES,
    LABELS_PATH,
    LBPH_CONFIDENCE_THRESHOLD,
    MODEL_PATH,
)
from detectors import (
    extract_face_roi,
    filter_valid_indices,
    load_detection_model,
    load_face_cascade,
)
from face_manager import (
    delete_person_model,
    load_face_model,
    read_label_map,
    register_person_and_train,
    update_person_info,
)
from visualizer import draw_boxes_with_chinese_labels

# ------------------ Streamlit 介面佈局與 CSS 樣式優化 ------------------
st.set_page_config(page_title="AI 綜合智慧辨識與人臉學習系統", layout="centered")

st.markdown(
    """
    <style>
    div.row-widget.stRadio > div {
        flex-direction: column;
        gap: 8px;
    }
    div.row-widget.stRadio label {
        background-color: #f8f9fa;
        padding: 10px 15px;
        border-radius: 8px;
        border: 1px solid #e0e0e0;
        cursor: pointer;
        width: 100%;
        font-weight: 500;
    }
    div.row-widget.stRadio label:hover {
        background-color: #e9ecef;
        border-color: #2e6930;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🧠 AI 綜合智慧辨識與人臉學習系統")

st.sidebar.markdown("### 導航選單")
menu = st.sidebar.radio(
    "選擇功能模式",
    [
        "1. 註冊與訓練新人物",
        "2. 機器學習人臉識別",
        "3. COCO 物件識別",
        "4. 管理與修改已儲存模型",
    ],
    label_visibility="collapsed",
)

# ------------------ 功能一：註冊與訓練新人物 ------------------
if menu == "1. 註冊與訓練新人物":
  st.header("👤 步驟一：新增人物與上傳照片訓練")
  st.write(
      "輸入人物姓名與編號，並上傳照片（建議每人上傳 3~5 張不同光線或角度的照片以提升準確度）。"
  )

  raw_input_name = st.text_input(
      "請輸入目標姓名與編號",
      placeholder="輸入格式請為: 目標姓名 編號 (若無編號則無需填寫)",
  )
  uploaded_files = st.file_uploader(
      "上傳該人物的臉部照片（可接受單張或多張）",
      type=["jpg", "jpeg", "png", "webp"],
      accept_multiple_files=True,
  )

  if st.button("🚀 開始訓練並儲存模型", type="primary"):
    if not raw_input_name.strip():
      st.error("請先輸入目標姓名！")
    elif not uploaded_files:
      st.error("請至少上傳一張照片！")
    else:
      parts = raw_input_name.strip().split()
      person_name = parts[0]
      person_code = parts[1] if len(parts) > 1 else ""

      with st.spinner("正在偵測人臉、執行光照正規化並訓練模型中..."):
        face_cascade = load_face_cascade()
        success, saved_count = register_person_and_train(
            person_name, person_code, uploaded_files, face_cascade
        )

        if success:
          st.success(
              f"🎉 成功為「{person_name}」擷取 {saved_count} 張人臉特徵並完成模型更新！"
          )
          st.balloons()
        else:
          st.error("訓練資料不足！請確認上傳的圖片檔案格式正確且包含清晰人臉。")

# ------------------ 功能二：機器學習人臉識別 ------------------
elif menu == "2. 機器學習人臉識別":
  st.header("🧑‍💼 機器學習人臉識別")
  st.write(
      "上傳照片比對已訓練的人物模型；只有匹配到自定義模型的人物才會在下方輸出點名文字。"
  )

  ml_file = st.file_uploader(
      "上傳要進行人臉識別的照片",
      type=["jpg", "jpeg", "png", "webp"],
      key="ml_uploader",
  )

  show_debug_conf = st.checkbox("顯示 LBPH 原始誤差值 (conf) 供調校參考")

  if st.button("🚀 開始機器學習人臉識別", type="primary", key="btn_ml"):
    if ml_file is None:
      st.error("請先上傳圖片！")
    else:
      recognizer, label_map, has_custom_model = load_face_model()
      if not has_custom_model or recognizer is None:
        st.warning("目前尚無已儲存的人物模型，請先前往「1. 註冊與訓練新人物」。")
      else:
        with st.spinner("AI 正在定位人物並進行人臉特徵比對中..."):
          det_model = load_detection_model()
          face_cascade = load_face_cascade()

          image = Image.open(ml_file).convert("RGB")
          image_tensor = trns.ToTensor()(image)

          with torch.no_grad():
            predictions = det_model([image_tensor])[0]

          display_image = np.array(image).astype(np.uint8)
          gray = cv2.cvtColor(display_image, cv2.COLOR_RGB2GRAY)

          boxes = predictions["boxes"].cpu().numpy()
          labels = predictions["labels"].cpu().numpy()
          scores = predictions["scores"].cpu().numpy()

          person_indices = [
              i
              for i in filter_valid_indices(boxes, labels, scores)
              if COCO_INSTANCE_CATEGORY_NAMES[labels[i]] == "person"
          ]

          detections = []
          detection_records = []

          for i in person_indices:
            x0, y0, x1, y1 = map(int, boxes[i])
            person_gray = gray[max(0, y0) : max(0, y1), max(0, x0) : max(0, x1)]

            label_text = "未知人物"
            box_color = (120, 120, 120)

            face_roi = extract_face_roi(person_gray, face_cascade)
            if face_roi is not None:
              try:
                p_id, conf = recognizer.predict(face_roi)
                if p_id in label_map and conf < LBPH_CONFIDENCE_THRESHOLD:
                  person_info = label_map[p_id]
                  custom_name = person_info["name"]
                  custom_code = person_info.get("code", "")
                  sim_score = max(0, min(100, int(100 - conf)))

                  if show_debug_conf:
                    label_text = (
                        f"{custom_name} ({sim_score}% | conf:{conf:.1f})"
                    )
                  else:
                    label_text = f"{custom_name} ({sim_score}%)"

                  box_color = (18, 127, 15)
                  detection_records.append(
                      {"name": custom_name, "code": custom_code}
                  )
                elif show_debug_conf:
                  label_text = f"未知人物 (conf:{conf:.1f})"
              except Exception:
                pass

            detections.append({
                "box": (x0, y0, x1, y1),
                "label": label_text,
                "color": box_color,
            })

          result_image = draw_boxes_with_chinese_labels(
              display_image, detections
          )
          st.image(
              result_image,
              caption="機器學習人臉識別結果",
              use_container_width=True,
          )

          if len(detection_records) > 0:
            total_count = len(detection_records)
            fen_bie_str = "分別" if total_count > 1 else ""

            result_lines = [
                f"成功偵測並分析 {total_count} 個臉部目標！",
                f"目標{fen_bie_str}為：",
            ]

            for rec in detection_records:
              p_name = rec["name"]
              p_code = rec.get("code", "")
              if p_code and p_code.strip():
                result_lines.append(f"{p_name} 編號:{p_code}")
              else:
                result_lines.append(f"{p_name}")

            st.success("\n\n".join(result_lines))

# ------------------ 功能三：COCO 物件識別 ------------------
elif menu == "3. COCO 物件識別":
  st.header("📦 COCO 物件識別")
  st.write("上傳照片進行通用物件檢測，顯示中文類別標籤與信心分數。")

  coco_file = st.file_uploader(
      "上傳要進行物件識別的照片",
      type=["jpg", "jpeg", "png", "webp"],
      key="coco_uploader",
  )

  if st.button("🚀 開始 COCO 物件識別", type="primary", key="btn_coco"):
    if coco_file is None:
      st.error("請先上傳圖片！")
    else:
      with st.spinner("AI 正在辨識 COCO 物件中..."):
        det_model = load_detection_model()
        image = Image.open(coco_file).convert("RGB")
        image_tensor = trns.ToTensor()(image)

        with torch.no_grad():
          predictions = det_model([image_tensor])[0]

        display_image = np.array(image).astype(np.uint8)
        boxes = predictions["boxes"].cpu().numpy()
        labels = predictions["labels"].cpu().numpy()
        scores = predictions["scores"].cpu().numpy()

        valid_indices = filter_valid_indices(boxes, labels, scores)
        detections = []

        for i in valid_indices:
          x0, y0, x1, y1 = map(int, boxes[i])
          eng_name = COCO_INSTANCE_CATEGORY_NAMES[labels[i]]
          zh_name = COCO_ZH_NAMES.get(eng_name, eng_name)
          label_text = f"{zh_name} ({int(scores[i] * 100)}%)"
          detections.append({
              "box": (x0, y0, x1, y1),
              "label": label_text,
              "color": (18, 127, 15),
          })

        if len(detections) == 0:
          h_img, w_img, _ = display_image.shape
          detections.append({
              "box": (10, 10, w_img - 10, h_img - 10),
              "label": "未偵測到特定目標",
              "color": (255, 140, 0),
          })

        result_image = draw_boxes_with_chinese_labels(display_image, detections)
        st.image(
            result_image, caption="COCO 物件識別結果", use_container_width=True
        )

# ------------------ 功能四：管理與修改已儲存模型 ------------------
elif menu == "4. 管理與修改已儲存模型":
  st.header("⚙️ 管理與修改已儲存的模型資料")

  if not LABELS_PATH.exists() or not MODEL_PATH.exists():
    st.warning("目前尚無任何已儲存的模型與標籤資料！")
  else:
    label_map = read_label_map()

    st.write(f"目前共儲存了 **{len(label_map)}** 位人物模型：")

    for idx, (_, p_info) in enumerate(label_map.items()):
      p_name = p_info["name"]
      p_code = p_info.get("code", "")
      code_str = p_code if p_code else "無"
      st.markdown(f"- **模型 {idx + 1}**：{p_name}，編號：`{code_str}`")

    st.markdown("---")
    st.subheader("✏️ 修改或刪除特定人物模型")

    selected_name = st.selectbox(
        "選擇要修改或刪除的人物", [v["name"] for v in label_map.values()]
    )

    selected_id = [
        k for k, v in label_map.items() if v["name"] == selected_name
    ][0]
    current_info = label_map[selected_id]

    new_input_val = st.text_input(
        "修改後的姓名與編號 (格式：姓名 編號)",
        value=f"{current_info['name']} {current_info.get('code', '')}".strip(),
    )

    col1, col2 = st.columns(2)

    with col1:
      if st.button("💾 儲存修改名稱", type="primary"):
        if not new_input_val.strip():
          st.error("輸入不能為空！")
        else:
          parts = new_input_val.strip().split()
          new_name = parts[0]
          new_code = parts[1] if len(parts) > 1 else ""

          update_person_info(
              label_map, selected_id, selected_name, new_name, new_code
          )
          st.success(f"已成功更新「{selected_name}」的模型資料！")
          st.rerun()

    with col2:
      if st.button("🗑️ 刪除此人物模型", type="secondary"):
        delete_person_model(label_map, selected_name)
        st.success(f"已成功刪除「{selected_name}」並更新模型！")
        st.rerun()
