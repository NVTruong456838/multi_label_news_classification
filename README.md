
# Vietnamese Multi-Label News Classification System

## 1. Giới thiệu dự án

Dự án xây dựng hệ thống **phân loại đa nhãn tin tức tiếng Việt** sử dụng các mô hình Deep Learning.

Mục tiêu của hệ thống là tự động phân loại một bài báo vào một hoặc nhiều nhóm chủ đề khác nhau.

Ví dụ:

Input:

```
Giá vàng trong nước tăng mạnh do ảnh hưởng từ thị trường thế giới
```

Output:

```
[
    finance,
    business
]
```

Khác với bài toán phân loại đơn nhãn truyền thống, hệ thống này cho phép một bài báo có thể thuộc nhiều nhóm chủ đề cùng lúc.


---

# 2. Mục tiêu nghiên cứu

Dự án tập trung vào các mục tiêu:

- Thu thập dữ liệu tin tức tiếng Việt tự động.
- Xây dựng pipeline xử lý dữ liệu văn bản.
- Xây dựng bộ dữ liệu multi-label.
- Huấn luyện và so sánh các mô hình Deep Learning.
- Đánh giá hiệu quả mô hình.
- Xây dựng hệ thống dự đoán.


Các mô hình được nghiên cứu:

| Model | Encoder | Embedding |
|-|-|-|
| BiLSTM Attention | Bidirectional LSTM | Word2Vec |
| BiGRU Attention | Bidirectional GRU | Word2Vec |
| PhoBERT | Transformer | Pretrained Vietnamese Language Model |


---

# 3. Kiến trúc hệ thống


```
                    News Websites

                          |
                          |
                          v

                    Web Crawler

                          |
                          |
                          v

              Raw News Dataset (.csv)

                          |
                          |
                          v

                 Text Preprocessing

                          |
                          |
                          v

              Multi-label Dataset

                          |
        ---------------------------------

        |               |               |

        v               v               v


     BiLSTM           BiGRU          PhoBERT

        |               |               |

        ---------------------------------

                          |

                          v

                 Evaluation

                          |

                          v

                 Prediction System

```


---

# 4. Dataset


## 4.1 Nguồn dữ liệu

Dữ liệu được thu thập từ các trang báo tiếng Việt:

- VnExpress
- VietnamNet
- Thanh Niên
- Tuổi Trẻ
- Dân Trí


---

## 4.2 Dataset format


Raw dataset:

```
data/raw/news_dataset.csv
```


Cấu trúc:


|Column|Description|
|-|-|
|title|Tiêu đề bài báo|
|content|Nội dung bài báo|
|category|Danh mục gốc|
|url|Đường dẫn bài báo|
|publish_date|Ngày đăng|



Sau preprocessing:


```
data/final/multilabel_dataset.csv
```


Format:


|Column|Description|
|-|-|
|text|Nội dung đã xử lý|
|labels|Danh sách nhãn|



Ví dụ:


```csv
text,labels

"giá vàng tăng mạnh",
"['finance','business']"
```



---

# 5. Các nhãn phân loại


Hệ thống sử dụng 8 nhãn:


```
business

education

entertainment

finance

health

sports

travel

world
```


---

# 6. Cấu trúc thư mục


```
multi_label_news_classification/


├── crawler/

├── preprocessing/

├── data/

├── embeddings/

├── models/

├── training/

├── checkpoints/

├── evaluation/

├── visualization/

├── inference/

├── reports/

└── tests/

```


Chi tiết:


```
crawler/

    Thu thập dữ liệu báo


preprocessing/

    Làm sạch và xây dựng dataset


embeddings/

    Huấn luyện Word2Vec


models/

    Kiến trúc Deep Learning


training/

    Huấn luyện mô hình


checkpoints/

    Lưu model tốt nhất


evaluation/

    Đánh giá mô hình


visualization/

    Biểu đồ kết quả


inference/

    Dự đoán dữ liệu mới


reports/

    Báo cáo luận văn

```


---

# 7. Công nghệ sử dụng


## Programming Language

```
Python 3.10+
```


## Deep Learning Framework

```
PyTorch
```


## NLP Libraries


```
Transformers

Gensim

Scikit-learn

Underthesea

PyVi
```


## Data Processing


```
Pandas

NumPy

BeautifulSoup4

Requests
```


## Visualization


```
Matplotlib

Seaborn
```


---

# 8. Cài đặt môi trường


## Clone project


```bash
git clone https://github.com/username/multi_label_news_classification.git

cd multi_label_news_classification
```


---

## Tạo môi trường ảo


```bash
python -m venv venv
```


Activate:


Windows:


```bash
venv\Scripts\activate
```


Linux:


```bash
source venv/bin/activate
```


---

## Cài đặt thư viện


```bash
pip install -r requirements.txt
```


---

# 9. Pipeline chạy dự án


## Step 1: Crawl dữ liệu


Chạy:


```bash
python crawler/news_crawler.py
```


Output:


```
data/raw/news_dataset.csv
```


---

# Step 2: Preprocessing


Làm sạch dữ liệu:


```bash
python preprocessing/preprocess.py
```


Output:


```
data/processed/news_cleaned.csv
```



---

# Step 3: Build multi-label dataset


```bash
python preprocessing/build_labels.py
```


Output:


```
data/final/multilabel_dataset.csv
```


---

# Step 4: Train Word2Vec


```bash
python embeddings/train_word2vec.py
```


Output:


```
embeddings/

word2vec.model
word_vectors.kv
```



---

# Step 5: Build dataset cho model


## BiLSTM / BiGRU


```bash
python training/build_dataset.py
```


Output:


```
data/splits/

X_train.npy

X_val.npy

X_test.npy

y_train.npy

y_val.npy

y_test.npy
```


---

## PhoBERT


```bash
python training/build_phobert_dataset.py
```


Output:


```
data/phobert/

train.csv

val.csv

test.csv
```


---

# Step 6: Training


## Train BiLSTM


```bash
python training/train_bilstm.py
```


Model:


```
checkpoints/bilstm/bilstm_best.pt
```



---

## Train BiGRU


```bash
python training/train_bigru.py
```


Model:


```
checkpoints/bigru/bigru_best.pt
```



---

## Train PhoBERT


```bash
python training/train_phobert.py
```


Model:


```
checkpoints/phobert/phobert_best.pt
```


---

# 10. Evaluation


## BiLSTM


```bash
python evaluation/bilstm/evaluate_bilstm.py
```


## BiGRU


```bash
python evaluation/bigru/evaluate_bigru.py
```


## PhoBERT


```bash
python evaluation/phobert/evaluate_phobert.py
```


Kết quả:


```
evaluation/

metrics

prediction results

confusion matrix

```


---

# 11. So sánh mô hình


Chạy:


```bash
python evaluation/comparison/compare_models.py
```


Output:


```
model_comparison.csv
prediction_comparison.csv
```


---

# 12. Visualization


Sinh biểu đồ:


```bash
python visualization/visualize_models.py
```


Bao gồm:


- Training curve
- Confusion matrix
- Model comparison
- Threshold optimization



---

# 13. Inference


## BiLSTM


```bash
python inference/predict_bilstm.py
```


## BiGRU


```bash
python inference/predict_bigru.py
```


## PhoBERT


```bash
python inference/predict_phobert.py
```


Ví dụ:


Input:


```
Đội tuyển Việt Nam giành chiến thắng
```


Output:


```
sports: 0.94
```


---

# 14. Loss Function


Bài toán multi-label sử dụng:


```
BCEWithLogitsLoss
```


Công thức:


```
Loss = -1/N Σ(y log(p)+(1-y)log(1-p))
```


Trong đó:


- y: nhãn thật
- p: xác suất dự đoán



---

# 15. Evaluation Metrics


Các metric sử dụng:


## Precision


Độ chính xác dự đoán:


```
TP/(TP+FP)
```


## Recall


Khả năng tìm đúng nhãn:


```
TP/(TP+FN)
```


## F1-score


Cân bằng Precision và Recall:


```
2*(Precision*Recall)/(Precision+Recall)
```



---

# 16. Model Architecture


## BiLSTM Attention


```
Input

↓

Embedding

↓

BiLSTM

↓

Attention

↓

Linear

↓

Sigmoid

↓

Labels
```


---

## BiGRU Attention


```
Input

↓

Embedding

↓

BiGRU

↓

Attention

↓

Linear

↓

Sigmoid

↓

Labels
```


---

## PhoBERT


```
Text

↓

Tokenizer

↓

PhoBERT Encoder

↓

Classification Head

↓

Sigmoid

↓

Labels
```


---

# 17. Testing


Chạy:


```bash
pytest tests/
```


Bao gồm:


```
test_crawler.py

test_preprocessing.py

test_models.py

test_inference.py
```



---

# 18. Kết quả mong đợi


Ví dụ:


|Model|Micro-F1|
|-|-|
|BiLSTM|0.83|
|BiGRU|0.85|
|PhoBERT|0.91|



PhoBERT thường đạt kết quả tốt hơn do khả năng biểu diễn ngữ cảnh mạnh từ kiến trúc Transformer.



---

# 19. Hướng phát triển


Các hướng mở rộng:


- Thu thập thêm dữ liệu.
- Fine-tune PhoBERT lớn hơn.
- Sử dụng XLM-RoBERTa.
- Áp dụng Retrieval Augmented Generation.
- Xây dựng API dự đoán.
- Triển khai Web Application.


---

# 20. Author


Nguyễn Văn Trường


Vietnamese Multi-label News Classification System


2026
```

---

File này có thể đặt trực tiếp tại:

```text
multi_label_news_classification/
│
├── README.md   ← file này
├── requirements.txt
├── models/
├── training/
└── ...
```

Sau khi thêm README này, cấu trúc dự án đã đạt mức khá hoàn chỉnh cho **đồ án tốt nghiệp / nghiên cứu Machine Learning NLP**.# multi_label_news_classification
