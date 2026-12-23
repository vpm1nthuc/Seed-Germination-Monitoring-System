# Giám sát nảy mầm hạt giống

Hệ thống Deep Learning tìm từng hạt trong ảnh đĩa Petri và phân loại hạt đã nảy mầm hay chưa. Gồm hai mô hình huấn luyện từ đầu (không dùng trọng số có sẵn), API FastAPI và dashboard web.

![Kết quả Faster R-CNN trên ảnh test](outputs/figures/faster_rcnn_scratch/predictions/zm4_3_img047_prediction.jpg)

## Kết quả trên tập test

| Mô hình | Bài toán | Kết quả |
| --- | --- | --- |
| Custom CNN (101.858 tham số) | Phân loại ảnh cắt từng hạt | Accuracy 83,4%, macro F1 83,2% |
| Faster R-CNN ResNet50-FPN | Tìm và phân loại hạt trên ảnh gốc | mAP 0,694, mAP@50 0,897, mAP@75 0,824 |

Hai mô hình giải hai bài toán khác nhau nên không so trực tiếp các con số này với nhau.

Dữ liệu gồm 23.797 ảnh và 235.933 hạt của ba loài (kê ngọc trai, lúa mạch đen, ngô). Ảnh của cùng một đĩa chụp theo thời gian luôn nằm trong một tập duy nhất, để mô hình không gặp lại đĩa đã học khi kiểm tra.

Số liệu đầy đủ: [Custom CNN](outputs/reports/baseline_cnn/README.md), [Faster R-CNN](outputs/reports/faster_rcnn_scratch/README.md).

## Chạy thử

Cần Python 3.10 đến 3.12.

```bash
python -m venv .venv
.venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn src.webapp.api:app
```

Mở `http://127.0.0.1:8000`, chọn một ảnh trong `data/demo/raw_images/` rồi bấm **Analyze**.

### Checkpoint

- **Custom CNN** có sẵn trong repo. Sau khi bấm Analyze, khoanh từng hạt trên ảnh để phân loại.
- **Faster R-CNN** không có trong repo vì vượt giới hạn dung lượng của GitHub. Để dashboard tự tìm mọi hạt và phân tích video, huấn luyện bằng [notebook](notebooks/faster_rcnn_from_scratch_colab.ipynb) rồi đặt tệp vào:

  ```text
  outputs/checkpoints/faster_rcnn_scratch/best_faster_rcnn_resnet50_fpn_scratch.pth
  ```

Trạng thái `transition` trên dashboard không phải lớp thứ ba của mô hình. Đó là các hạt Custom CNN cho xác suất nảy mầm từ 30% đến 70%.

## Tạo lại dữ liệu và huấn luyện

1. Đặt bộ dữ liệu vào `data/raw/GermPredDataset/`, xem [data/raw/README.md](data/raw/README.md).
2. Cắt ảnh từng hạt và chia tập: `python src/data/build_crops.py --overwrite`
3. Huấn luyện và đánh giá trên Google Colab: [Custom CNN](notebooks/custom_cnn_colab.ipynb), [Faster R-CNN](notebooks/faster_rcnn_from_scratch_colab.ipynb).

## Cấu trúc

| Thư mục | Nội dung |
| --- | --- |
| `src/data/`, `src/data_preprocessing/` | Đọc nhãn Pascal VOC, cắt hạt, chia tập, kiểm tra dữ liệu |
| `src/models/` | Kiến trúc hai mô hình |
| `src/inference/` | Dự đoán từ dòng lệnh, xuất ONNX cho Custom CNN |
| `src/webapp/`, `web/` | API và dashboard |
| `notebooks/` | Huấn luyện và đánh giá |
| `outputs/` | Checkpoint, log, số liệu và biểu đồ |

## Kiểm tra

```bash
pip install -r requirements-dev.txt
python -m pytest
```

## Giới hạn

- Chỉ đánh giá trên ảnh cùng bộ dữ liệu; chưa thử với máy ảnh, ánh sáng hoặc loài hạt khác.
- Faster R-CNN yếu hơn với hạt đã nảy mầm (mAP 0,655) so với hạt chưa nảy mầm (0,732).
- Khi phân tích video, dashboard chỉ lấy tối đa 8 khung hình và không theo dõi từng hạt qua các khung.
