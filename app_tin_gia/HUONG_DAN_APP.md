# Cách chạy ứng dụng trên máy của bạn

1. Cài Python 3.10 trở lên.
2. Đặt chung một thư mục 3 tệp: `app.py`, `requirements.txt`, `model_ra_lite.joblib` (tệp mô hình tải về từ Colab).
3. Mở terminal trong thư mục đó, chạy:
   - `pip install -r requirements.txt`
   - Cài **đúng phiên bản scikit-learn đã in ra ở Colab** (Bước 9), ví dụ `pip install scikit-learn==1.6.1`
   - `python app.py`
4. Mở trình duyệt tại http://127.0.0.1:7860, tải ảnh lên, nhập tiêu đề (tiếng Anh) rồi bấm Submit.

Lần chạy đầu sẽ tải mô hình CLIP (khoảng 600 MB) từ Hugging Face nên cần mạng.
