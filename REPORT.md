# Dinh Quoc Viet · Lab N20 · VisDrone subset + YOLO26n

## 1. Bài toán và dữ liệu

Bài toán là phát hiện vật thể trên ảnh giao thông đô thị bằng YOLO26n, sử dụng subset VisDrone có nhãn. Tôi lấy cố định 2.000 ảnh từ phần train của VisDrone bằng seed 2026, sau đó chia lại 70% train, 15% val và 15% test bằng `tools/prepare_data.py`; dữ liệu không dùng VisDrone test-dev vì phần đó không có nhãn công khai để tính metric. Metric chính là mAP50-95, metric phụ là recall; precision và mAP50 được lưu thêm trong từng `eval_val.json`. Người dùng giả định là hệ thống giám sát giao thông, vì vậy bỏ sót vật thể nhỏ quan trọng hơn một số báo nhầm. Dataset có 10 lớp xuất hiện trong các kết quả đánh giá.

## 2. Baseline

Baseline là YOLO26n pretrained, train 20 epoch, `imgsz=640`, batch 16, AdamW với LR thật sự `0.002`, `workers=2`, patience 8 trên GPU Tesla T4. Run `base_s0` đạt mAP50-95 `0.1521`, mAP50 `0.2601`, precision `0.4014`, recall `0.2850`; run `base_s1` đạt lần lượt `0.1543`, `0.2646`, `0.3913`, `0.2937`. Thời gian train khoảng 10.35 phút cho seed 0 và 9.87 phút cho seed 1. Lệnh cấu hình tương đương là:

```bash
python tools/train.py --name base_s0 data=data/visdrone-subset/data.yaml model=yolo26n.pt epochs=20 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 workers=2 patience=8 seed=0
python tools/evaluate.py runs/base_s0 --data data/visdrone-subset/data.yaml
```

## 3. Chẩn đoán

![Đường cong baseline](runs/base_s0/n20_curves.png)

Đường cong cho thấy model vẫn đang học trong 20 epoch và mAP validation dao động ở mức thấp, nên kết quả phù hợp với tình trạng chưa hội tụ đầy đủ trên bài toán nhiều vật thể nhỏ. Best mAP50-95 trong `results.csv` của baseline seed 0 xuất hiện ở epoch 18 khoảng `0.1549`, trong khi metric cuối được ghi trong `eval_val.json` là `0.1521`; vì vậy không nên kết luận rằng 20 epoch đã tối ưu. Các giả thuyết kiểm được là: (1) WSD có thể giữ LR cao lâu hơn và giúp hội tụ tốt hơn; (2) thay đổi màu/độ sáng có thể giúp nếu điều kiện ảnh thay đổi; (3) LP-FT có thể làm hỏng hoặc chưa đủ thích nghi đặc trưng pretrained khi chỉ có ít epoch.

Ba ảnh dự đoán dưới đây được trích từ output của ô preview trên validation. Chúng cho thấy các trường hợp cần chú ý về vật thể nhỏ, nhiều vật thể chen lấn và cảnh đông đối tượng; đây là lý do hợp lý để ưu tiên recall và thử lịch LR/độ phân giải trong các bước tiếp theo.

![Validation prediction 1](figures/base_s0_val_pred_1.jpg)
![Validation prediction 2](figures/base_s0_val_pred_2.jpg)
![Validation prediction 3](figures/base_s0_val_pred_3.jpg)

## 4. Thí nghiệm

Mọi run dùng cùng dataset, model, 20 epoch, `imgsz=640`, batch 16, AdamW và `lr0=0.002`; mỗi kỹ thuật chỉ đổi một yếu tố so với baseline.

| Run | Thay đổi so với baseline | Giả thuyết kiểm | mAP50-95 val | Recall val | Phút | Kết luận |
|---|---|---|---:|---:|---:|---|
| base_s0 | — | — | 0.1521 | 0.2850 | 10.35 | Baseline |
| base_s1 | —, seed 1 | Đo độ dao động theo seed | 0.1543 | 0.2937 | 9.87 | Dùng cho paired comparison |
| base_s2 | —, seed 2 | Đo độ dao động theo seed | 0.1505 | 0.2947 | 10.02 | Dùng cho paired comparison |
| wsd_s0 | WSD, decay 0.2 | Giữ LR cao lâu hơn có thể giúp hội tụ | 0.1561 | 0.2920 | 9.81 | Tốt hơn baseline seed 0 |
| wsd_s1 | WSD, decay 0.2, seed 1 | Kiểm tra độ ổn định | 0.1543 | 0.2954 | 9.75 | Tốt hơn rất nhỏ trên cả hai metric |
| wsd_s2 | WSD, decay 0.2, seed 2 | Kiểm tra độ ổn định | 0.1528 | 0.2948 | 10.17 | Tốt hơn baseline seed 2 |
| hsv_s0 | `hsv_v=0.6`, `hsv_s=0.9` | Màu/độ sáng thay đổi giữa ảnh | 0.1491 | 0.2806 | 9.74 | Không cải thiện |
| lpft_s0 | LP-FT: 6 epoch freeze 10 layers | Giữ đặc trưng pretrained ổn định | 0.1214 | 0.2653 | 9.85 | Giảm rõ rệt; giả thuyết không được ủng hộ |

![So sánh các run](runs/val_bars.png)

## 5. So sánh công bằng

Baseline: base

Cấu hình chốt: wsd

WSD được chọn vì là kỹ thuật có kết quả validation cao nhất trong seed 0 và được kiểm tra lại trên hai seed khác. So sánh ghép cặp trên val với 3 seed:

| Metric | Seed 0: WSD - base | Seed 1: WSD - base | Seed 2: WSD - base | Mean | Khoảng min–max |
|---|---:|---:|---:|---:|---:|
| mAP50-95 | +0.00403 | +0.00005 | +0.00230 | +0.00213 | [+0.00005, +0.00403] |
| Recall | +0.00701 | +0.00176 | +0.00011 | +0.00296 | [+0.00011, +0.00701] |

Cả ba seed đều có hiệu dương cho WSD ở cả mAP50-95 và recall. Với 3 cặp, `ci95` vẫn chưa được tính và p-value sign-flip là `0.25`; kết luận phù hợp là WSD có dấu hiệu cải thiện nhỏ và nhất quán trong thí nghiệm này, nhưng chưa đủ bằng chứng để khẳng định một cải thiện tổng quát. Không có sự đánh đổi rõ ràng giữa mAP50-95 và recall.

### Bonus: learning curve và LR sweep

Learning curve dùng cùng validation, seed 0 và 12 epoch cho mỗi mức; vì số epoch khác baseline 20 epoch nên bảng này dùng để quan sát xu hướng theo ngân sách dữ liệu, không thay thế so sánh chính.

| Tỷ lệ train | mAP50-95 val | Recall val |
|---:|---:|---:|
| 25% | 0.0619 | 0.1785 |
| 50% | 0.1092 | 0.2507 |
| 75% | 0.1256 | 0.2560 |
| 100% | 0.1367 | 0.2676 |

Kết quả tăng đều khi thêm dữ liệu, nhưng chưa bão hòa ở 100%; đây là bằng chứng thực nghiệm để ưu tiên thêm dữ liệu nếu có ngân sách gán nhãn.

LR sweep nhanh dùng 8 epoch trên val:

| LR | mAP50-95 val | Recall val |
|---:|---:|---:|
| 0.001 | 0.1124 | 0.2382 |
| 0.002 | 0.1214 | 0.2620 |
| 0.004 | 0.1162 | 0.2585 |

Trong ngân sách ngắn, `lr0=0.002` tốt nhất trong ba mức thử; cấu hình WSD chính vẫn được giữ nguyên vì nó đã được xác nhận bằng 3 seed ở 20 epoch.

## 6. Ngưỡng

Ngưỡng được chọn bằng quy tắc F1 trên validation của `wsd_s0`, cho kết quả `conf=0.1902`. Ngưỡng này được lưu trong `runs/wsd_s0/threshold.json` và dùng cố định cho test; không chọn ngưỡng trên test.

![Ngưỡng trên validation](runs/wsd_s0/threshold.png)

Với bài toán giám sát giao thông, ngưỡng thấp hơn mặc định có thể phù hợp hơn nếu ưu tiên recall và chấp nhận thêm báo nhầm. Tuy nhiên cần kiểm tra thêm đường precision/recall trên các seed khác trước khi triển khai thực tế.

## 7. Test (một lần)

Sau khi chốt WSD và threshold `0.1902`, tôi đo test đúng **1 lần**, được ghi trong `runs/TEST_LOG.txt`. Kết quả của `wsd_s0` trên test là mAP50-95 `0.1384`, mAP50 `0.2456`, precision `0.3930`, recall `0.2568`. Test thấp hơn val, phù hợp với việc val đã được dùng để chọn kỹ thuật và threshold; chênh lệch này cũng cho thấy khả năng tổng quát còn hạn chế.

## 8. Hạn chế và bước tiếp

Thí nghiệm chính dùng 2.000 ảnh subset và 3 seed cho baseline/WSD; 3 seed cho thấy hướng cải thiện nhất quán nhưng vẫn chưa phải bằng chứng thống kê mạnh. HSV và LP-FT mới chạy một seed, nên không có paired comparison đầy đủ cho hai kỹ thuật này. Learning curve và LR sweep đều là các phép đo ngắn hơn thí nghiệm chính. Ba ảnh lỗi đã được lưu ở `figures/`, nhưng chưa có thống kê confusion matrix theo lớp. Nếu có thêm thời gian GPU, ưu tiên thêm seed cho HSV/LP-FT, tăng số epoch và thử export/benchmark ONNX hoặc INT8.

## 9. Cách chạy lại

Môi trường thực nghiệm: Google Colab Tesla T4, Python 3.13.16, PyTorch 2.14.1+cu130, Ultralytics 8.4.226.

```bash
pip install -r requirements.txt

# Chuẩn bị dataset sau khi tạo pool VisDrone trong notebook
python tools/prepare_data.py --source /content/visdrone_pool --name visdrone-subset --split 0.7 0.15 0.15 --seed 2026 --max-side 960

# Baseline
python tools/train.py --name base_s0 data=data/visdrone-subset/data.yaml model=yolo26n.pt epochs=20 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 workers=2 patience=8 seed=0
python tools/evaluate.py runs/base_s0 --data data/visdrone-subset/data.yaml

# Kỹ thuật
python tools/train.py --name wsd_s0 --schedule wsd --decay 0.2 data=data/visdrone-subset/data.yaml model=yolo26n.pt epochs=20 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 workers=2 patience=8 seed=0
python tools/train.py --name hsv_s0 data=data/visdrone-subset/data.yaml model=yolo26n.pt epochs=20 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 workers=2 patience=8 hsv_v=0.6 hsv_s=0.9 seed=0
python tools/train.py --name lpft_s0 --lpft 6 --freeze-layers 10 data=data/visdrone-subset/data.yaml model=yolo26n.pt epochs=20 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 workers=2 patience=8 seed=0

# Paired seed 1: baseline và cấu hình chốt WSD
python tools/train.py --name base_s1 data=data/visdrone-subset/data.yaml model=yolo26n.pt epochs=20 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 workers=2 patience=8 seed=1
python tools/train.py --name wsd_s1 --schedule wsd --decay 0.2 data=data/visdrone-subset/data.yaml model=yolo26n.pt epochs=20 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 workers=2 patience=8 seed=1
python tools/train.py --name base_s2 data=data/visdrone-subset/data.yaml model=yolo26n.pt epochs=20 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 workers=2 patience=8 seed=2
python tools/train.py --name wsd_s2 --schedule wsd --decay 0.2 data=data/visdrone-subset/data.yaml model=yolo26n.pt epochs=20 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 workers=2 patience=8 seed=2

# Paired comparison
python tools/compare.py --a "runs/base_s*" --b "runs/wsd_s*" --metric map50_95
python tools/compare.py --a "runs/base_s*" --b "runs/wsd_s*" --metric recall

# Bonus: các vòng learning curve và LR sweep được đóng gói trong notebook
# n20_visdrone_t4_colab.ipynb; tất cả chỉ đánh giá trên val.

# Chọn threshold trên val, sau đó test một lần
python tools/calibrate.py runs/wsd_s0
python tools/evaluate.py runs/wsd_s0 --data data/visdrone-subset/data.yaml --split test --final --reuse
python verify.py
```
