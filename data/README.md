# Dữ liệu MNIST

Chạy `python 00_chuan_bi_du_lieu_MNIST.py` để tải MNIST và tạo `mnist.npz`.

Hàm `load_data()` trong `data_preprocessing.py` đọc dữ liệu và chia pixel cho 255. Dùng `load_data(binary=True)` để chỉ lấy chữ số 0 và 1.

Giữ nguyên 60.000 ảnh train và 10.000 ảnh test. Dữ liệu tải về được bỏ qua trong Git.
