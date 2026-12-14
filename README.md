# 🧠 AI 綜合智慧辨識與人臉學習系統

基於 **Streamlit**、**PyTorch（Faster R-CNN）** 與 **OpenCV（LBPH）** 建構的整合式智慧辨識網頁應用，支援自訂人物註冊與增量訓練、COCO 通用物件偵測、人臉比對點名，以及已儲存人物模型的管理。

## ✨ 功能特色

1. **註冊與訓練新人物**
   - 支援輸入「姓名」與選填「編號」，並一次上傳單張或多張人臉照片。
   - 自動進行人臉區域偵測擷取（Haar Cascade，找不到正面人臉時退回上方比例裁切備案）、`200x200` 灰階縮放與 **CLAHE 光照正規化**。
   - 重建模型時加入水平翻轉資料增強，提升不同角度的容錯率。
2. **COCO 物件識別**
   - 載入預訓練 `fasterrcnn_resnet50_fpn` 模型進行通用物件偵測。
   - 搭配簡化版重疊框過濾與繁體中文類別對照表，並透過 `PIL` 繪製中文字體標籤。
3. **機器學習人臉識別**
   - 先以 Faster R-CNN 定位畫面中的 `person` 區域，再擷取人臉交由 **LBPH（Local Binary Patterns Histograms）** 比對。
   - 支援勾選顯示原始 `confidence` 誤差值方便調校門檻，並於畫面下方列出匹配到的人物姓名與編號。
4. **管理與修改已儲存模型**
   - 檢視目前已儲存的人物清單與編號。
   - 支援修改人物姓名／編號，或刪除特定人物資料並自動重建模型。

## 🛠️ 技術架構

- **前端介面**：Streamlit
- **物件／人物偵測**：PyTorch + Torchvision (`fasterrcnn_resnet50_fpn`, COCO 權重)
- **人臉偵測與辨識**：OpenCV (`CascadeClassifier` + `cv2.face.LBPHFaceRecognizer_create`)
- **影像處理與繪圖**：NumPy, Pillow

## 📂 專案目錄結構

```text
.
├── app.py                  # Streamlit 入口主檔與四大功能互動介面
├── config.py               # 路徑常數、辨識門檻與 COCO 類別對照表
├── detectors.py            # 偵測模型載入、人臉裁切前處理與重疊框過濾
├── face_manager.py         # LBPH 模型載入、訓練重建與人物資料管理
├── visualizer.py           # 中文字型載入與邊界框繪製工具
├── requirements.txt        # Python 套件相依清單
├── .gitignore              # Git 忽略規則
├── README.md               # 專案說明文件
└── model_data/             # 執行時自動建立的資料與模型目錄
    ├── dataset/            # 各人物訓練人臉影像資料夾
    ├── face_model.yml      # 訓練完成的 LBPH 模型檔
    └── labels.pickle       # 標籤 ID 與姓名、編號對照表
