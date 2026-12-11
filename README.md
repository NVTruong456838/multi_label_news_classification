# Phân loại tin tức đa nhãn bằng NLP

Dự án nghiên cứu và so sánh ba mô hình phân loại **tin tức tiếng Việt với nhiều nhãn đồng thời**:

- **BiLSTM + Attention**
- **BiGRU + Attention**
- **PhoBERT**

Dữ liệu được thu thập từ các trang báo Việt Nam và gán nhãn tự động theo từ khóa/ngữ nghĩa. Mỗi bài viết có thể thuộc một hoặc nhiều nhãn trong: `business`, `education`, `entertainment`, `finance`, `health`, `sports`, `travel`, `world`.

## Kết quả hiện tại

Các kết quả dưới đây được lưu trong `evaluation/comparison/model_comparison.csv`.

| Mô hình | Accuracy | Precision | Recall | Micro F1 | Macro F1 | Hamming Loss |
|---|---:|---:|---:|---:|---:|---:|
| BiLSTM | 0.8352 | 0.9130 | 0.8650 | 0.8883 | 0.8748 | 0.0364 |
| BiGRU | 0.8416 | 0.9122 | 0.8817 | 0.8967 | 0.8752 | 0.0340 |
| PhoBERT | **0.9168** | **0.9467** | **0.9331** | **0.9398** | **0.9359** | **0.0200** |

## Cấu trúc dự án

```text
multi_label_news_classification/
├── crawler/                 # Thu thập và parse bài báo
│   ├── configs/             # Nguồn tin, nhãn và từ khóa
│   ├── labeling/            # Gán nhãn theo quy tắc/ngữ nghĩa
│   ├── parsers/             # Parser cho từng trang báo
│   └── news_crawler.py
├── preprocessing/           # Làm sạch và tạo dữ liệu đa nhãn
├── embeddings/              # Huấn luyện Word2Vec
├── training/                # Tạo tập train/val/test và huấn luyện
├── models/                  # BiLSTM, BiGRU, PhoBERT và loss
├── inference/               # Suy luận với từng mô hình
├── evaluation/              # Đánh giá và trực quan hóa
├── test/                    # Test dự án
├── configs/                 # Tham số huấn luyện
├── data/                    # Raw, processed, final và train/val/test
├── checkpoints/             # Trọng số mô hình đã huấn luyện
└── visualization/           # Biểu đồ huấn luyện, confusion matrix
```

## Yêu cầu môi trường

- Windows 10/11
- Python 3.10
- PyTorch hỗ trợ CPU hoặc CUDA
- Đủ dung lượng lưu trữ cho checkpoint và mô hình `vinai/phobert-base`

## Cài đặt

Tại thư mục gốc của dự án:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Nếu PowerShell chặn script kích hoạt môi trường:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

> Với GPU NVIDIA, cài PyTorch phù hợp với phiên bản driver/CUDA. Có thể huấn luyện bằng CPU nếu không có GPU.

## Chuẩn bị dữ liệu

Dự án có thể chạy từ dữ liệu hiện có hoặc thực hiện lại toàn bộ pipeline.

### 1. Thu thập tin tức

```powershell
python crawler\news_crawler.py
```

Kết quả mặc định được lưu tại `data/raw/news_dataset.csv`.

### 2. Tạo nhãn đa nhãn

```powershell
python preprocessing\build_labels.py
```

Script đọc dữ liệu thô, tạo nhãn ngữ nghĩa và lưu:

- `data/final/multilabel_dataset.csv`
- `data/final/label_classes.csv`
- `data/final/label_matrix.npy`

### 3. Tiền xử lý văn bản

```powershell
python preprocessing\preprocess.py
```

Bước này chuẩn hóa Unicode, loại bỏ HTML/ký tự đặc biệt, chữ hoa và khoảng trắng thừa. Kết quả lưu tại `data/processed/news_cleaned.csv`.

### 4. Tạo tập dữ liệu

Với BiLSTM/BiGRU:

```powershell
python training\build_dataset.py
```

Script tạo vocabulary, `training/vocab.pkl`, `training/mlb.pkl` và các tensor `.npy` trong `data/splits/`.

Với PhoBERT:

```powershell
python training\build_phobert_dataset.py
```

Script tạo `data/phobert/train.csv`, `data/phobert/val.csv` và `data/phobert/test.csv`.

Tùy chọn huấn luyện Word2Vec:

```powershell
python embeddings\train_word2vec.py
```

## Huấn luyện mô hình

BiLSTM:

```powershell
python training\train_bilstm.py
```

BiGRU:

```powershell
python training\train_bigru.py
```

PhoBERT:

```powershell
python training\train_phobert.py
```

Checkpoint được lưu trong `checkpoints/bilstm/`, `checkpoints/bigru/` và `checkpoints/phobert/`.

## Đánh giá mô hình

Đánh giá từng mô hình:

```powershell
python evaluation\bilstm\evaluate_bilstm.py
python evaluation\bigru\evaluate_bigru.py
python evaluation\phobert\evaluate_phobert.py
```

So sánh kết quả:

```powershell
python evaluation\comparison\compare_models.py
python evaluation\comparison\compare_predictions.py
```

Các output chính:

- `evaluation/*/*_test_results.csv`
- `evaluation/comparison/model_comparison.csv`
- `evaluation/comparison/prediction_comparison.csv`
- `visualization/comparison/model_comparison.png`

## Suy luận

Chạy demo cho từng mô hình:

```powershell
python inference\predict_bilstm.py
python inference\predict_bigru.py
python inference\predict_phobert.py
python inference\predict.py
```

Để dùng trong Python:

```python
from inference.predict import predict

text = "Giá vàng trong nước tăng mạnh do ảnh hưởng từ thị trường tài chính quốc tế."
print(predict(text))
```

Hoặc gọi riêng từng mô hình:

```python
from inference.predict_phobert import predict

labels, scores = predict("Đội tuyển Việt Nam giành chiến thắng trong trận đấu quan trọng.")
print(labels)
print(scores)
```

## Chạy test

```powershell
pytest test
```

Test bao gồm kiểm tra parser, tiền xử lý, khởi tạo mô hình, forward pass và đầu ra suy luận.

## Cấu hình

Tham số mô hình có thể thay đổi trong:

- `configs/bilstm.yaml`
- `configs/bigru.yaml`
- `configs/phobert.yaml`
- `configs/crawler.yaml`

Lưu ý: các file YAML là cấu hình tham khảo; một số script hiện đặt tham số trực tiếp trong mã nguồn.

## Ghi chú

- Lần đầu chạy PhoBERT cần kết nối internet để tải `vinai/phobert-base`.
- Dataset, checkpoint và embedding có thể chiếm dung lượng lớn; các thư mục đã được loại trừ khỏi Git trong `.gitignore`.
- Giá trị ngưỡng phân loại mặc định là `0.5`.