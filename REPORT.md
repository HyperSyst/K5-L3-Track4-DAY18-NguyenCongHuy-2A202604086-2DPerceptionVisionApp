# Khay 6 xu · Kiểm kê dụng cụ thực hành

**Bài cá nhân · Nguyễn Công Huy · 2A202604086**

## 1. Ý tưởng

Sau buổi thực hành, trợ giảng cần biết khay dụng cụ đã có đủ sáu xu mẫu để trả về tủ hay còn thiếu. App nhận một ảnh khay 2 × 3 chụp từ trên xuống, đếm số xu và chỉ các ô cần kiểm tra. Mục tiêu của nguyên mẫu là **MAE ≤ 0,50 xu/ảnh** trên bộ test tổng hợp. MAE đo trực tiếp mức sai lệch của số xu cần bổ sung. Báo cáo thêm số lần cảnh báo nhầm hoặc bỏ sót khay thiếu vì các lỗi đó ảnh hưởng đến quyết định cất khay.

## 2. Dữ liệu (data card)

Toàn bộ 732 ảnh RGB 300 × 208 được tạo bằng [trình sinh ảnh](src/data.py) cho bài này. Mỗi nguồn mô phỏng một thiết lập chụp riêng với seed, màu khay, góc chiếu sáng và bề mặt cố định. Trong một nguồn, ảnh thay đổi số xu từ 0 đến 6, vị trí, kích cỡ, màu xu, độ sáng, nhiễu và độ mờ. Nguồn `test-03` mô phỏng trường hợp xu gần cùng màu với nền, ánh lóa chéo và mờ mạnh hơn. Bộ ảnh không chứa người, biển số hoặc tài sản hình ảnh tải về. Dữ liệu tổng hợp được cung cấp để xem, tái lập và chấm bài lab.

| Tập | Nguồn | Ảnh | Nhãn ô |
| --- | ---: | ---: | ---: |
| Train | 8 | 576 | 3.456 |
| Validation | 3 | 120 | 720 |
| Test | 3 | 36 | 216 |

Nguồn được gán cho từng tập trước khi sinh ảnh, với 14 seed khác nhau. Cấu hình sinh dùng chung cách vẽ hình học, còn mỗi nguồn chỉ thuộc một tập. Trình sinh ghi `1` khi đã vẽ xu và `0` khi ô trống, theo thứ tự từ trái sang phải, hàng trên trước. Sau khi lưu checkpoint, toàn bộ 36 ảnh test được rà và gán lại bằng mắt từ các bảng ảnh không hiện đáp án, có trợ lý AI hỗ trợ. Cả 216 nhãn gán lại đều khớp với trình sinh. Xem [nhãn đối chiếu](docs/test-labels.csv) và bảng ảnh [nguồn 01](docs/test-audit/test-01.jpg), [nguồn 02](docs/test-audit/test-02.jpg), [nguồn 03](docs/test-audit/test-03.jpg).

## 3. Model và train

Tách mỗi ảnh thành sáu vùng 64 × 64 theo tâm ô cố định, chuyển mức xám, thu nhỏ về 40 × 40 và trừ độ sáng trung bình của từng vùng. Kích thước crop giữ phần mép xu khi xu hơi lệch tâm. CNN hai lớp tích chập có 1.633 tham số và một đầu ra nhị phân dùng chung cho sáu ô. Mạng nhỏ phù hợp với vùng đầu vào đã căn và chạy trên CPU. Mô hình khởi tạo ngẫu nhiên và học từ 3.456 vùng ảnh train, dùng Adam (learning rate 0,003), BCEWithLogitsLoss, batch 96, seed 1842, trong 8 epoch. Biến thể ánh sáng, nhiễu và độ mờ được sinh vào ảnh gốc ngay trong từng nguồn.

Tại mỗi epoch, thử các ngưỡng từ 0,20 đến 0,80, bước 0,05 trên validation. Ưu tiên MAE thấp, sau đó số khay thiếu bị bỏ sót ít hơn, rồi ngưỡng gần 0,50 hơn. Nếu các checkpoint hòa về MAE và số cảnh báo bỏ sót, giữ epoch sớm nhất. Epoch **1**, ngưỡng **0,60**, đạt MAE 0 trên 120 ảnh validation và được chốt trước khi sinh test. Train và chọn mô hình mất khoảng 23 giây trên CPU Windows với Python 3.11 và PyTorch 2.13.0+cpu. Xem [log train](docs/train-log.csv), [tóm tắt validation](docs/val-summary.json), [checkpoint](models/final.pt) và [cấu hình đã chốt](models/config.json).

## 4. Đo trung thực

Kết quả test: MAE = 0.50 xu/ảnh (18 xu sai lệch tuyệt đối trên 36 ảnh, ngưỡng 0,60).

App đếm đúng **26/36 ảnh (72,2%)** và phân loại đúng **190/216 ô (88,0%)**. Trong 30 khay thiếu, app đều phát cảnh báo. Trong 6 khay đủ, app báo thiếu nhầm 2 khay. Hai nguồn đầu đếm đúng 12/12 ảnh mỗi nguồn. Với nguồn lóa và mờ `test-03`, app đếm đúng 2/12 ảnh, MAE 1,50. Hai ảnh đếm đúng tại nguồn này vẫn có ô dự đoán sai vị trí vì số ô báo thừa và bỏ sót triệt tiêu nhau. Xem [log test theo nguồn](docs/test-metrics.txt) và [nhãn, dự đoán, điểm sigmoid từng ô](docs/test-predictions.csv).

Có 10 ảnh đếm sai và 26 lỗi ở cấp ô (17 ô trống bị báo có xu, 9 ô có xu bị bỏ sót). Ba lỗi tiêu biểu dưới đây minh họa hậu quả khác nhau khi kiểm kê.

1. **`test-03-003` · khay trống bị đếm thành 3 xu.** Ô 2, 3 và 6 đều là ô trống có vệt mòn. Vệt cong cùng vùng lóa tạo cạnh giống viền xu, đặc biệt ở ô 6 (điểm 0,85). App đề nghị bổ sung 3 xu trong khi cần 6.

   ![Khay trống nhưng ba ô được đánh dấu có xu](docs/demo/03-khay-bi-loa.png)

2. **`test-03-002` · khay đủ 6 xu bị đếm còn 5.** Xu nhỏ ở ô 3 gần màu nền và phần viền mờ. Điểm 0,54 thấp hơn ngưỡng nên app báo bổ sung 1 xu.

   ![Khay đủ xu nhưng bỏ sót xu nhỏ ở ô 3](docs/errors/test-03-002.png)

3. **`test-03-008` · khay có 5 xu bị đếm còn 3.** App bỏ sót xu ở ô 3 và 4, với điểm 0,55 và 0,57. Xu ở ô 3 có tương phản thấp, còn xu ở ô 4 nằm gần vùng sáng loang. App nhận ra khay thiếu nhưng yêu cầu bổ sung 3 xu trong khi chỉ thiếu 1.

   ![Hai xu mờ bị bỏ sót ở ô 3 và 4](docs/errors/test-03-008.png)

Mức MAE tổng thể đạt mục tiêu trên 36 ảnh tổng hợp. Kết quả từng nguồn cho thấy mức này phụ thuộc đáng kể vào ánh sáng và độ mờ, và tỷ lệ cảnh báo mới được đo trên sáu khay đủ. Chưa có phép đo trên ảnh camera thật.

## 5. App

App desktop cho phép chọn ảnh khay và lưu kết quả PNG. Chế độ dòng lệnh dùng cùng mô hình và cùng cách dựng ảnh. App đánh dấu ô có xu bằng khung xanh và ô trống bằng khung vàng, hiển thị điểm từng ô, rồi tính số xu cần bổ sung bằng `6 − số ô có xu`. Khi dự đoán khay đủ, app xác nhận để trợ giảng chuyển sang kiểm khay tiếp theo.

Ba ảnh demo dưới đây là kết quả xuất trực tiếp từ app với các [ảnh mẫu](docs/samples/).

| Tình huống | Kết quả app | Demo |
| --- | --- | --- |
| Khay đủ 6 xu | Xác nhận đủ | [01 · Khay đủ](docs/demo/01-khay-du.png) |
| Khay 1 xu, nhiều vết mòn | Đếm đúng, đề nghị bổ sung 5 | [02 · Khay có vết mòn](docs/demo/02-khay-co-vet-mon.png) |
| Khay trống bị lóa và mờ | Nhầm thành 3 xu, đề nghị bổ sung 3 thay vì 6 | [03 · Khay bị lóa](docs/demo/03-khay-bi-loa.png) |

## 6. Thử nghiệm thêm (tuỳ chọn)

Trên cùng 120 ảnh validation, so sánh CNN với quy tắc dùng độ lệch chuẩn mức xám của mỗi crop. Với cùng tiêu chí chọn ngưỡng theo MAE, quy tắc có ngưỡng 0,035 và cũng đạt 0 MAE, 120/120 ảnh đếm đúng. Validation hiện tại chưa đủ khó để phân biệt hai cách. Kết quả so sánh chỉ dùng tập validation và có trong [log hiệu chỉnh](docs/val-summary.json).

## 7. Hạn chế và bước tiếp

App giả định khay 2 × 3 đã căn thẳng, mỗi ô chứa tối đa một xu. Ảnh chụp xiên, cắt sai mép, xoay, che khuất hoặc có hai xu chồng nhau có thể làm sai số đếm. Việc kiểm tra tỉ lệ ảnh chỉ loại được vài đầu vào sai rõ ràng. Nếu có thêm một tuần, sẽ chụp khay thật trong nhiều buổi dưới các loại đèn khác nhau, dùng nguồn lóa riêng trong validation và giữ một buổi chụp mới làm test sau khi chốt mô hình. Có thể thử căn khay bằng bốn góc và yêu cầu chụp lại khi ảnh quá mờ.

## 8. Cách chạy lại

Chạy từ thư mục gốc repo bằng Python 3.11. Trên Windows có thể dùng venv đường dẫn ngắn theo [README](README.md#môi-trường-python-trên-windows). Nếu chỉ chạy app, cài thư viện rồi dùng checkpoint và cấu hình đã có trong `models/`. Giao diện desktop dùng Tkinter. Có thể dùng chế độ dòng lệnh trên máy không có giao diện đồ họa.

```sh
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m src.app
python -m src.app docs/samples/test-01-007.png --output runs/tray-result.png
```

Để tái lập từ đầu, sinh train và validation, train rồi mới sinh test. File ảnh và nhãn của từng tập được đặt trong `runs/dataset/<tập>/`. Lệnh train ghi đè `models/final.pt` và `models/config.json`. Lệnh đánh giá đối chiếu với `docs/test-labels.csv` rồi tái tạo log test và CSV dự đoán.

```sh
python -m src.data train val
python -m src.train
python -m src.data test
python -m src.evaluate
python -X utf8 verify.py
```
