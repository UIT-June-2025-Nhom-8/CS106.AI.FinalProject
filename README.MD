# Dự Án Dự Đoán Giá Nhà Tại Việt Nam

Đồ án cuối kỳ môn CS106.AI - Ứng dụng Machine Learning để dự đoán giá bất động sản tại Việt Nam.

## Mô tả

Dự án phân tích và xây dựng mô hình dự đoán giá nhà dựa trên bộ dữ liệu bất động sản Việt Nam với các đặc trưng:
- Diện tích, mặt tiền, đường vào
- Số tầng, phòng ngủ, phòng tắm
- Hướng nhà, hướng ban công
- Tình trạng pháp lý và nội thất

## Cấu trúc dự án

```
Final_Project_Report/
├── Programs/
│   └── code/
│       ├── notebooks/          # Jupyter notebooks phân tích dữ liệu
│       │   ├── phrase_1_dataset_analyzist.ipynb
│       │   ├── phrase_2_data_preprocessing.ipynb
│       │   └── phrase_3_modal_traning.ipynb
│       ├── libs/              # Thư viện xử lý dữ liệu và mô hình
│       └── demo/              # Demo ứng dụng
│           └── backend/       # Backend API
└── Reports/                   # Báo cáo dự án
```

## Công nghệ sử dụng

- Python, Pandas, NumPy, Scikit-learn
- Matplotlib, Seaborn (visualization)
- FastAPI, Uvicorn (backend demo)
- Jupyter Notebook (phân tích dữ liệu)

## Tính năng

- Phân tích và trực quan hóa dữ liệu bất động sản
- Tiền xử lý dữ liệu với missing values và outliers
- Xây dựng và đánh giá các mô hình Machine Learning
- API demo cho dự đoán giá nhà
