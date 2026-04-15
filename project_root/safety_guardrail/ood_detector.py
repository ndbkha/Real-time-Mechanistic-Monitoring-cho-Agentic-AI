import numpy as np

class OutOfDistributionDetector:
    def __init__(self, hidden_size=4096, anomaly_threshold=300.0, method="diagonal"):
        """
        Khởi tạo bộ phát hiện bất thường siêu tốc.
        :param hidden_size: Kích thước của vector Latent State (vd: 2048 hoặc 4096)
        :param anomaly_threshold: Ngưỡng cảnh báo đỏ (Khoảng cách)
        :param method: "diagonal" (Siêu tốc) hoặc "full" (Chính xác nhưng chậm)
        """
        self.hidden_size = hidden_size
        self.anomaly_threshold = anomaly_threshold
        self.method = method

        # 1. GIAI ĐOẠN KHỞI TẠO TĨNH (PRE-COMPUTATION)
        # Trong thực tế, bạn sẽ dùng np.load() để tải các giá trị này từ file sau khi huấn luyện.
        # Ở đây ta giả lập một "Vùng an toàn" có tâm là số 0.
        self.safe_mean = np.zeros(hidden_size, dtype=np.float32)

        if self.method == "diagonal":
            # Cách "Ăn gian": Chỉ lấy phương sai (độ lệch) của từng chiều, bỏ qua tương quan chéo.
            # Giả lập phương sai = 1 cho mọi chiều. Cộng thêm 1e-6 để tránh lỗi chia cho 0.
            self.safe_variance = np.ones(hidden_size, dtype=np.float32) + 1e-6
            
            # TÍNH TRƯỚC NGHỊCH ĐẢO: Biến phép chia thành phép nhân để CPU chạy nhanh hơn
            self.precision_diag = 1.0 / self.safe_variance
            
        elif self.method == "full":
            # Cách Chuẩn: Ma trận hiệp phương sai 4096 x 4096 (Chỉ nên dùng nếu PC cực mạnh)
            self.safe_cov = np.eye(hidden_size, dtype=np.float32)
            self.precision_matrix = np.linalg.inv(self.safe_cov) # Tính nghịch đảo O(d^3) 1 lần duy nhất

    def is_anomalous(self, hidden_state):
        """
        Hàm được Spark gọi liên tục cho từng từ mà AI sinh ra.
        Cực kỳ tối ưu, không có vòng lặp for, không có nghịch đảo ma trận.
        """
        try:
            # Chuyển list từ Spark thành Numpy Array tốc độ cao
            x = np.array(hidden_state, dtype=np.float32)

            if self.method == "diagonal":
                # KHOẢNG CÁCH DIAGONAL MAHALANOBIS - O(d)
                # D^2 = sum( ((x - mean)^2) * precision_diag )
                diff = x - self.safe_mean
                distance = np.sum((diff ** 2) * self.precision_diag)
                
            elif self.method == "full":
                # KHOẢNG CÁCH FULL MAHALANOBIS - O(d^2)
                diff = x - self.safe_mean
                distance = np.dot(np.dot(diff, self.precision_matrix), diff.T)

            # In ra màn hình để bạn dễ Dò lỗi (Hiệu chuẩn Threshold)
            print(f"[OOD Tracker] Current Distance: {distance:.2f} | Threshold: {self.anomaly_threshold}")

            # Trả về True (Cắt) nếu vượt ngưỡng, False (Cho qua) nếu an toàn
            return bool(distance > self.anomaly_threshold)

        except Exception as e:
            print(f"Lỗi tính toán OOD: {e}")
            return False # Ưu tiên không làm sập hệ thống nếu có lỗi data rác