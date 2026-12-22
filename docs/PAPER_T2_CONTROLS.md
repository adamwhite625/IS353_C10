# Đối chứng T2 và hình cho paper

Chạy từ thư mục gốc repo bằng môi trường CPU trong `requirements-lock.txt`.
Các lệnh dùng dữ liệu và checkpoint cuối kỳ đã công bố.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python scripts/analyze_t2_controls.py --out results/paper_review/t2
python scripts/build_paper_figures.py --t2-summary results/paper_review/t2/summary.csv \
  --out results/paper_review/figures
```

## T2

- Với mỗi nút test BA-Shapes, xóa hai hướng của toàn bộ cặp cạnh motif trong tập ứng viên 2-hop. Đối chứng lấy mẫu 32 tập cạnh nền có cùng số cạnh. Thiết kế thứ hai ghép thêm số cạnh nối trực tiếp với nút đích.
- Mỗi tập đối chứng lấy mẫu không hoàn lại. Các lần lấy mẫu độc lập có thể trùng tập cạnh. Cùng một bộ đối chứng được dùng cho cả 5 checkpoint. Mỗi lần can thiệp chạy trên toàn đồ thị và đo xác suất của lớp gốc mà checkpoint dự đoán.
- `Drop_motif − Drop_đối_chứng` dương nghĩa là trong nhóm nút đủ điều kiện ghép, việc xóa motif làm xác suất giảm nhiều hơn trung bình các lần xóa cạnh nền được ghép. Phân tích chính giữ đặc trưng. Cột `refreshed` tính lại bậc và căn bậc sau xóa.
- Trước khi bootstrap, trung bình các checkpoint còn lại trong cùng nút. CI 95% mô tả các nút được ghép trên đồ thị và các checkpoint đã khảo sát. Mẫu đủ điều kiện ghép có thể khác đáng kể so với toàn bộ tập test. Chia nhóm theo mâu thuẫn đã công bố và xác suất gốc từ 0,99 là phân tích mô tả. Dùng nhóm `eligible_for_both_designs` để đối chiếu hai cách ghép trên cùng tập nút. Bootstrap giữ cố định các lượt lấy mẫu cạnh đã sinh.

`eligibility.csv` có lý do loại cho từng thiết kế. `by_node_checkpoint.csv` lưu kết quả cặp. `summary.csv` có CI, số nút riêng biệt và số cặp nút–checkpoint theo nhóm. `manifest.json` ghi hash của đầu vào và đầu ra.

## Hình

Script xuất PDF, PNG và CSV nguồn cho từng hình. Hình chênh lệch Drop@5 dùng CI bootstrap theo cặp và hỗ trợ đánh giá mô tả. Trong hình theo ngân sách, đường mảnh là từng checkpoint và đường đậm là trung bình. Hình within–between lấy các giá trị A2 công bố. Cột hiệu có CI của `within − between`. Để chỉ sinh ba hình từ dữ liệu công bố, bỏ đối số `--t2-summary`.
