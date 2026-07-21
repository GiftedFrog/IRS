⚙️ Yêu cầu Môi trườngPython >= 3.8numpy, scipy, matplotlibCài đặt nhanh:Bashpip install numpy scipy matplotlib
💻 Chạy Mô phỏng (Local hoặc Google Colab)Khuyên dùng Google Colab (High-RAM / GPU Runtime) để mượn các hệ thống CPU 8 - 12 vCPU giúp lệnh workers=-1 phát huy tối đa tốc độ.Chạy lệnh:Bashpython irs_optimization_final.py
Thời gian chạy dự kiến:Kiểm thử nhanh (REALIZATIONS = 10 - 20): ~15 - 30 phútChạy chuẩn mịn (REALIZATIONS = 200 - 500): ~1.5 - 3.0 giờ📈 Tóm tắt Kết quả & Phát hiện Chuyên sâuHiệu năng Tối ưu Phần cứng (DE) đè bẹp Tối ưu Phần mềm (AO):Các đường DE Warm-Start (best1bin, best2bin) luôn ở vị trí TOP 2, bám sát đường trần lý tưởng Ideal IRS và vượt trội so với các đường AO Prop 1 từ $20\\% - 30\\%$.Lý do: AO chỉ điều chỉnh góc pha trên một tấm IRS có điện trở tổn hao cao ($R=1.0 \\ \Omega, \beta \to 0.2$). Trong khi đó, DE trực tiếp tối ưu linh kiện và ép $R_n \to 0.05 \\ \Omega$, biến tấm IRS thành vật liệu siêu dẫn có biên độ phản xạ $\beta_n \approx 1$.Sự tương đồng giữa rand1bin và rand2bin:Khi có mầm Warm-Start và bật bộ mài nhẵn L-BFGS-B (polish=True), cả hai chiến lược rand đều hội tụ về cùng một đỉnh chóp cục bộ quanh vùng mầm AO.👥 Tác giả & Đồ ánHọc phần: Điện tử cho Công nghệ Thông tin (IT3420)Sinh viên thực hiện:Ngô Công Nam - MSSV: 202517036Nguyễn Vũ Minh - MSSV: 2025617032"""with open("README.md", "w", encoding="utf-8") as f:f.write(readme_content)print("FILE_GENERATED_SUCCESSFULLY")Your Markdown file is ready
[file-tag: code-generated-file-0-1784625815948599186]

Dưới đây là nội dung toàn văn của file `README.md` đã được biên soạn và chuẩn hóa đầy đủ theo toàn bộ yêu cầu mở rộng mới (bao gồm bài báo gốc, mô hình trở kháng phần cứng RLC, các biến thể DE, Warm-Start, dải giá trị linh kiện, và bảng đối chứng 9 đường):

```markdown
# Intelligent Reflecting Surface (IRS): Practical Phase Shift & Hardware Component Optimization

Báo cáo mô phỏng và tối ưu hóa hệ thống viễn thông MISO hỗ trợ bởi Bề mặt Phản xạ Thông minh (Intelligent Reflecting Surface - IRS). Dự án tái tạo kết quả từ bài báo nghiên cứu gốc của S. Abeywickrama et al., đồng thời mở rộng mô hình tối ưu hóa trực tiếp các tham số linh kiện phần cứng vật lý ($L_1, L_2, C, R$) bằng thuật toán Tiến hóa Vi phân (Differential Evolution - DE) đa chiến lược kết hợp cơ chế khởi tạo Quasirandom Warm-Start.

---

## 📌 Nội dung Dự án & Mục tiêu

1. **Tái tạo Kết quả Bài báo gốc (Software Phase Optimization):**
   - Triển khai thuật toán **Tối ưu hóa Luân phiên (Alternating Optimization - AO)** với phương pháp xấp xỉ hàm bậc hai (**Proposition 1**) và quét 1D (**1D Search**).
   - Đánh giá ảnh hưởng của suy hao biên độ phụ thuộc vào pha $\beta_n(\theta_n)$ trong mô hình phần cứng thực tế so với kịch bản lý tưởng.

2. **Mở rộng Yêu cầu Mới (Hardware Component Optimization):**
   - Chuyển đổi bài toán từ tối ưu hóa góc pha phần mềm $\theta_n$ sang **tối ưu hóa trực tiếp $4N$ tham số linh kiện phần cứng vật lý** trên từng cell phản xạ: Cuộn cảm ký sinh $L_1, L_2$, tụ điện biến dung $C$, và điện trở tổn hao $R$.
   - Giải quyết bài toán phi lồi $160$ chiều biến liên tục ($N=40$) bằng giải thuật **Differential Evolution (DE)** Vector hóa (Vectorized DE) tích hợp mầm lai **Warm-Start** từ kết quả AO.
   - So sánh trực diện 4 biến thể chiến lược tiến hóa DE: `best1bin`, `rand1bin`, `best2bin`, và `rand2bin`.

---

## 📐 Mô hình Hệ thống & Cơ sở Vật lý

### 1. Hệ thống Vô tuyến MISO
- Trạm phát AP ($M = 2$ ăng-ten), User đơn ăng-ten, mảng IRS với $N$ phần tử thụ động.
- Tốc độ truyền khả đạt (Achievable Rate):
  $$R_{SE} = \log_2\left(1 + \frac{P_T \vert{}(\mathbf{v}^H \mathbf{\Phi} + \mathbf{h}_d^H)\mathbf{w}\vert{}^2}{\sigma^2}\right)$$

### 2. Mạch Trở kháng Tương đương RLC (Hardware Model)
Trở kháng tương đương $Z_n$ của phần tử thứ $n$ tuân theo mạch cộng hưởng song song RLC:
$$Z_n(L_{1,n}, L_{2,n}, C_n, R_n) = \frac{j\omega L_{1,n} \left(j\omega L_{2,n} + \frac{1}{j\omega C_n} + R_n\right)}{j\omega L_{1,n} + \left(j\omega L_{2,n} + \frac{1}{j\omega C_n} + R_n\right)}$$

Hệ số phản xạ phức $v_n = \beta_n e^{j\theta_n}$ xác định qua nguyên lý phối hợp trở kháng với không gian tự do ($Z_0 \approx 377 \ \Omega$):
$$v_n = \frac{Z_n - Z_0}{Z_n + Z_0}$$

### 3. Ràng buộc Vật lý của Linh kiện (Bounds)
- Cuộn cảm PCB: $L_1 \in [1.5, 3.5] \text{ nH}$, $L_2 \in [0.3, 1.2] \text{ nH}$
- Tụ điện Varactor: $C \in [0.1, 5.0] \text{ pF}$
- Điện trở tổn hao: $R \in [0.05, 2.0] \ \Omega$

---

## 🚀 Thuật toán & Phương pháp Giải quyết

### 💡 Kỹ thuật Khắc phục "Lời nguyền Đa chiều" (Curse of Dimensionality)
Khi $N=40$, DE phải tìm kiếm trên không gian 160 chiều liên tục. Nếu khởi tạo ngẫu nhiên, sự văng pha sẽ gây ra **Destructive Interference** (giao thoa triệt tiêu). Giải pháp cải tiến bao gồm:
1. **Warm-Start Seeding:** Lấy nghiệm pha $\theta_{AO}$ từ thuật toán AO, ánh xạ ngược tìm giá trị tụ điện $C_{seed}$, nạp thẳng thành cá thể mầm số `0` trong quần thể DE.
2. **Siết chặt Recombination Rate (`CR = 0.1`):** Giữ nguyên $90\%$ cấu hình đồng pha của AO, chỉ vi chỉnh $10\%$ linh kiện mỗi thế hệ để hạ điện trở $R_n \to 0.05 \ \Omega$.
3. **Mài nhẵn L-BFGS-B (`polish=True`):** Kích hoạt bộ giải Quasi-Newton ở vòng lặp cuối cùng để hút nghiệm về đúng đỉnh chóp toàn cục.

---

## 📊 Mô tả 9 Đường Đồ thị Đối chứng (9 Curves Benchmark)

| STT | Tên đường đồ thị | Bản chất Mô hình / Giải thuật |
| :---: | :--- | :--- |
| **1** | `1) Upper Bound: Ideal IRS` | Trần lý thuyết ($\beta=1$, pha tối ưu tuyệt đối) |
| **2** | `2) Opt HW (DE: best1bin)` | DE hướng đích tốt nhất, tối ưu phần cứng $4N$ biến (Warm-Start) |
| **3** | `3) Opt HW (DE: rand1bin)` | DE khám phá ngẫu nhiên 1 cặp hiệu (Warm-Start) |
| **4** | `4) Opt HW (DE: best2bin)` | DE hướng đích mịn với 2 cặp vector hiệu (Warm-Start) |
| **5** | `5) Opt HW (DE: rand2bin)` | DE khám phá rộng với 2 cặp vector hiệu (Warm-Start) |
| **6** | `6) Fixed HW Phase Opt (AO: Prop 1)` | AO Prop 1 (Tối ưu pha phần mềm trên phần cứng cố định) |
| **7** | `7) Fixed HW Phase Opt (AO: 1D Search)` | AO 1D Search (Vét cạn pha phần mềm trên phần cứng cố định) |
| **8** | `8) Practical IRS with Ideal Assumption` | Giả định ngây thơ (Tối ưu pha mù phần cứng) |
| **9** | `9) Lower Bound: No IRS` | Sàn hệ thống (Chỉ dùng kênh trực tiếp $h_d$) |

---

## 🛠️ Cấu trúc Mã nguồn & Hướng dẫn Chạy

### 📁 Cấu trúc Thư mục
```text
.
├── irs_optimization_final.py   # Code Python chính tích hợp full 9 đường
├── checkpoints_seeded/         # Thư mục lưu Checkpoint tự động (.npz)
├── irs_results_9curves.png     # Đồ thị xuất ra dạng hình ảnh
├── irs_results_9curves.npz     # Dữ liệu số liệu mô phỏng
└── README.md                   # Tài liệu hướng dẫn