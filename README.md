# Suy luận Llama 2 song song trên CPU và GPU

**Bài tập môn Lập trình song song.** Cùng một mô hình và một câu mở đầu, việc chia công việc cho nhiều luồng có giúp sinh văn bản nhanh hơn mà vẫn giữ nguyên chuỗi token không? Dự án so sánh bốn bản suy luận C trên Windows: CPU tuần tự, OpenMP, Pthreads và CUDA. Các checkpoint TinyStories 15M/42M/110M dùng **kiến trúc Llama 2**, không phải checkpoint Llama 2 7B.

## Đường đi ngắn nhất cho nhóm thuyết trình

1. Mở [PowerPoint 19 slide có Speaker Notes](presentation/Llama2-HUST-Bai-thuyet-trinh.pptx). Slide 3 phóng to phép nhân ma trận–vectơ, với ví dụ 8×8. Bốn cách chia việc nằm ở slide 4, 4A, 4B và 5; slide 6 chỉ phần thời gian được đo. Hãy dùng Speaker Notes trong PowerPoint để tập theo bản hiện tại. [Kịch bản Word](presentation/Llama2-HUST-Kich-ban-thuyet-trinh.docx) là bản tham khảo cũ.
2. Chỉ cần hiểu kết quả? Xem [số liệu đã chốt](#kết-quả-đã-chốt). Không cần cài đặt để thuyết trình hoặc chạy lại benchmark để kiểm con số.
3. Muốn demo tại chỗ? Làm mục 1–3 dưới đây trước buổi bảo vệ. Một lệnh chỉ chạy **một prompt**. Bốn lệnh khác nhau ở cách thực hiện phép tính trong mô hình, không phải xử lý bốn prompt song song.

## 1. Chuẩn bị môi trường Windows 64-bit

```powershell
git clone https://github.com/Hiupu/llama2-parallel-inference.git
cd llama2-parallel-inference
```

- PowerShell, Git, `curl.exe`. Dùng bản clone đầy đủ; mở PowerShell tại thư mục có `build.ps1` và `src/`.
- Cài [MSYS2](https://www.msys2.org/) và bộ công cụ **UCRT64**. Trong terminal UCRT64 cài `mingw-w64-ucrt-x86_64-gcc` và `mingw-w64-ucrt-x86_64-libgomp` bằng `pacman -S --needed mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-libgomp`. Bản Pthreads còn dùng thư viện đồng bộ của Windows trong toolchain MinGW-w64.
- CUDA cần GPU NVIDIA và driver tương thích. Dự án dùng **Driver API** và kernel PTX có sẵn; không dùng `nvcc` để build. Không có GPU NVIDIA thì vẫn có thể chạy ba bản CPU. Không coi việc biên dịch được tệp EXE là đã chạy thành công trên GPU.

## 2. Tải tài nguyên và build

Các trọng số và tokenizer không được commit vào Git. Script tokenizer tải đúng bản từ upstream và kiểm SHA-256 trước khi lưu; script mô hình có sẵn lấy checkpoint từ [karpathy/tinyllamas](https://huggingface.co/karpathy/tinyllamas). Đọc điều khoản đi kèm từ nguồn trước khi sử dụng hoặc phân phối lại.

```powershell
# Chỉ cần stories42M cho demo bên dưới
.\download_tokenizer.ps1
.\download_models.ps1 -Models stories42M

# Thay đường dẫn nếu MSYS2 được cài ở ổ khác
$gcc = 'C:\msys64\ucrt64\bin\gcc.exe'
.\build.ps1 -Gcc $gcc                # CPU: seq, omp, pthread
# Hoặc build cả bốn phiên bản:
.\build.ps1 -Gcc $gcc -Cuda
```

Nếu máy đã cài ở đúng đường dẫn mặc định của dự án (`D:\msys64\ucrt64\bin\gcc.exe`), có thể bỏ `-Gcc $gcc`. Nếu muốn dùng cả ba checkpoint, chạy `.\download_models.ps1` không kèm `-Models`. Script bỏ qua file đã có. Tự build trên máy thuyết trình vì trình biên dịch dùng `-march=native`. Sau khi build, tệp thực thi nằm ở `bin/`.

## 3. Chạy thử bốn cấu hình với cùng đầu vào

```powershell
$model = '.\models\stories42M.bin'
$tok = '.\third_party\llama2.c\tokenizer.bin'
$prompt = 'Once upon a time'
$env:OMP_SCHEDULE = 'static'
$env:OMP_DYNAMIC = 'FALSE'

# Nhóm 1: CPU, 1 luồng
.\bin\llama_seq.exe $model -z $tok -i $prompt -t 0 -n 128

# Nhóm 2a: CPU đa luồng, OpenMP
.\bin\llama_omp.exe $model -z $tok -i $prompt -t 0 -n 128 -T 8

# Nhóm 2b: CPU đa luồng, Pthreads
.\bin\llama_pthread.exe $model -z $tok -i $prompt -t 0 -n 128 -T 8

# Nhóm 3: CUDA trên GPU NVIDIA
.\bin\llama_cuda.exe $model -z $tok -i $prompt -t 0 -n 128
```

| Thành phần | Ý nghĩa |
|---|---|
| `$model`, `-z`, `-i` | Trọng số, đường dẫn tokenizer, và một prompt duy nhất. Giữ nguyên khi so sánh. |
| `-t 0` | Giải mã greedy: ở mỗi bước chọn token có điểm cao nhất; không lấy mẫu ngẫu nhiên. |
| `-n 128` | Giới hạn số bước của vòng suy luận, tính cả phần xử lý prompt; không yêu cầu 128 token **mới**. |
| `-T 8` | Tám luồng ở hai backend CPU đa luồng. Không phải kích thước warp hay số luồng trên GPU. |
| `OMP_SCHEDULE`, `OMP_DYNAMIC` | Dùng phân lịch cố định, tắt tự co giãn nhóm luồng OpenMP trong phép đối chiếu. |
| `-q 1`, `-o <file.csv>` | Tùy chọn: chỉ in số đo thay vì văn bản; ghi nối một dòng CSV vào đường dẫn chỉ định. |

Đầu ra có văn bản sinh và dòng tóm tắt. **Prefill** là xử lý phần prompt ban đầu; **decode** là sinh token tiếp theo. Đọc đơn vị ngay ở tên chỉ số: ms = mili giây, tok/s = token mỗi giây. So cùng model, prompt, cấu hình giải mã; không so hai lần chạy tùy ý rồi xem đó là số liệu của báo cáo.

## 4. Giải thích cách chia việc

Chuỗi token vẫn sinh lần lượt vì token tiếp phụ thuộc token trước. Cơ hội song song nằm **trong từng bước**: với phép nhân ma trận–vectơ `y = Wx`, mỗi hàng tính một tích vô hướng và ghi vào một phần tử khác của `y`.

| Phiên bản | Ai làm việc gì? |
|---|---|
| Tuần tự | Tính các hàng lần lượt; dùng làm mốc cho đầu ra. |
| OpenMP | `parallel for` phân chia hàng giữa các luồng; lịch tĩnh trong phép so. |
| Pthreads | Tạo sẵn một nhóm luồng, chia dải hàng liên tục và gộp một số phép chiếu Q/K/V, W1/W3. Đợi kết quả trước khi bước sau dùng chúng. |
| CUDA | Trọng số ở bộ nhớ GPU; CPU gửi vectơ đầu vào, GPU dùng một warp 32 lane cho một hàng rồi cộng gộp kết quả, CPU nhận vectơ đầu ra. Attention vẫn ở CPU. |

Mã nguồn kế thừa [llama2.c](https://github.com/karpathy/llama2.c) của Andrej Karpathy. **Upstream đã có OpenMP**. Phần đáng trình bày của bài là đối chiếu các cách tổ chức công việc, triển khai hiện diện trong repo và thiết kế phép đo trên cùng máy; không tuyên bố nhóm là tác giả của toàn bộ mã nền.

## Kết quả đã chốt

### A. Tính nhất quán đầu ra, không phải chất lượng kể chuyện

Đã chốt ở **183/250 prompt theo kế hoạch**; không dùng 67 prompt chưa chạy khi kết luận. Mỗi prompt chạy trên 3 mô hình. Với mỗi mô hình: một kết quả CPU tuần tự làm chuẩn, so với 3 bản song song. Tổng cộng **549 bản chuẩn** và **1.647 phép so**, trong đó **1.646 khớp toàn chuỗi** theo tiêu chí số token vào, số token sinh và mã kiểm tra chuỗi token. Lô này dùng để kiểm đầu ra, **không đo speedup**.

| Cấu hình | Lượt khớp / lượt so (lượt) |
|---|---:|
| OpenMP, 8 luồng | 549 / 549 |
| Pthreads, 8 luồng | 549 / 549 |
| CUDA | 548 / 549 |
| **Tổng** | **1.646 / 1.647 (99,94%)** |

Trường hợp lệch: prompt **s000168**, checkpoint 42M, **38 token đầu vào, 91 token sinh ra** ở cả hai bản. CPU viết “The animal was **very** happy”; CUDA viết “The animal was **so** happy”. Lượt đối chứng lưu trước đó lặp lại chính sai khác này; phần văn bản còn lại giống nhau. Đây là sai khác dưới tiêu chí **khớp từng token**, không phải bằng chứng CUDA kể chuyện kém hơn. Không kết luận nguyên nhân là làm tròn dấu phẩy động nếu chưa truy dấu giá trị trung gian.

Prompt tham khảo nếu nhóm muốn minh họa lại trên máy tương thích:

> At a flower shop, Milo left a small drum under the shelf when the rain stopped. A small animal moved it. Pia noticed fresh paw prints there and followed them.

Thay `$prompt` ở mục 3, giữ model 42M, greedy và 128 bước. Phần số liệu trên là kết quả đã lưu, không bảo đảm phần cứng/driver khác sẽ tái hiện cùng chữ.

#### Dữ liệu của 183 prompt đã chạy

- [183 prompt đầu vào](evidence/prompts-183.csv): nội dung chính xác, ID, nhóm và thứ tự chạy.
- [Kết quả từng cấu hình](evidence/prompt-results-183.csv): 2.196 dòng, gồm 549 lượt CPU tuần tự làm mốc và 1.647 lượt đối chiếu. Có model, backend, số luồng CPU (nếu áp dụng), số token vào/sinh và trạng thái khớp. OpenMP và Pthreads khớp 549/549 lượt mỗi loại; CUDA khớp 548/549 lượt.
- [Văn bản mẫu thực sự được lưu](evidence/prompt-output-samples.jsonl): 17 đầu ra, gồm 15 mẫu CPU tham chiếu và hai đầu ra của ca lệch s000168 (very → so). Bộ chạy không lưu toàn văn mọi đầu ra, nên tệp này không phải 2.196 văn bản đầy đủ.

Đây là lô kiểm độ khớp token dừng ở 183/250 prompt, không phải lô benchmark tốc độ. Không suy ra chất lượng mô hình từ tỷ lệ khớp này.

### B. Hiệu năng: phép đo lịch sử độc lập

Máy tham chiếu: Intel Core i5-9300H (4 nhân, 8 luồng logic), NVIDIA GeForce GTX 1050, Windows. Ở model **110M**, prompt p01, lấy trung vị của 5 lần đo trong tập timing-control (không tính thời gian tải model vào thời gian suy luận):

| Cấu hình | Thời gian suy luận trung vị (s) | Mốc so CUDA |
|---|---:|---|
| CPU tuần tự | 15,544 | CUDA nhanh 7,35× |
| CPU Pthreads 8 luồng | 3,187 | CUDA nhanh 1,51× |
| CUDA | 2,115 | Mốc thời gian CUDA |

Hai số đều đúng vì mẫu số so sánh khác nhau: `speedup = T_mốc / T_phương_án`. Các CSV sạch [timing-control](evidence/timing-control.csv), [CPU scaling](evidence/cpu-scaling.csv), [hard sample](evidence/hard-sample.csv) giữ tên cột và đơn vị của phép đo gốc (các cột thời gian đặt tên `*_ms` là mili giây). Đây là số liệu của máy tham chiếu và prompt nêu rõ, không phải cam kết về máy khác. Các prompt được tạo theo mẫu; không ngoại suy kết quả sang mọi ứng dụng.

## 5. Bố cục repo và phân vai

| Nơi cần xem | Nội dung |
|---|---|
| `src/core.c` | Đọc checkpoint/tokenizer, vòng suy luận, giải mã và ghi số liệu. |
| `src/backend.h`, `src/backend_*.c` | Giao diện và bốn cách thực thi. |
| `src/cuda_matvec.ptx` | Kernel CUDA nhân ma trận–vectơ, kết hợp kết quả trong warp. |
| `build.ps1`, `download_*.ps1` | Chuẩn bị máy chạy thử. |
| `bench.ps1`, `bench_matmul.ps1`, `src/bench_matmul.c` | Công cụ đo tùy chọn; không cần chạy để đọc kết quả đã chốt. Phép đo riêng matmul không đại diện toàn bộ suy luận. |
| `evidence/` | 183 prompt, 2.196 dòng kết quả theo lần chạy, mẫu văn bản đã lưu và các bảng đo cũ. Không kèm log máy hoặc dữ liệu cá nhân. |
| `presentation/` | PowerPoint 19 slide mới nhất có Speaker Notes. Word là kịch bản tham khảo của bản trước. |
| `third_party/llama2.c/LICENSE` | Thông báo MIT và bản quyền của upstream. |

**Gợi ý cho buổi tập:** người 1 trình bày câu hỏi và bài toán trong một bước sinh (slide 1–3); người 2 giải thích CPU tuần tự, OpenMP, Pthreads và CUDA (slide 4, 4A, 4B, 5), rồi chuyển sang cách đo (slide 6); người 3 trình bày độ khớp đầu ra, trường hợp very/so và kết quả tốc độ (slide 7–12). Slide 13–14 dùng cho demo; slide 15–17 là phụ lục.

## Lỗi thường gặp

- **Không tìm thấy `gcc` / `libgomp`:** kiểm tra thư mục `ucrt64/bin` và truyền `-Gcc` đúng đường dẫn. Không trộn GCC UCRT64 với toolchain MSYS khác.
- **Không mở được model/tokenizer:** chạy từ thư mục gốc repo, kiểm tra `Test-Path $model` và `Test-Path $tok`. Chỉ dùng trọng số đúng định dạng `*.bin` của dự án, không thay bằng GGUF/`safetensors`.
- **CUDA báo không tìm thấy driver hoặc không có thiết bị:** kiểm tra GPU và driver NVIDIA; trên máy chỉ có CPU, demo hai backend đa luồng CPU thay thế.
- **Điều kiện công bố:** Giữ nguyên thông báo MIT của upstream. Kho nguồn ban đầu không có tệp giấy phép riêng cho phần dự án bổ sung; không suy rộng MIT sang checkpoint, tokenizer, slide hay tài sản nhận diện HUST. Giao diện slide dùng [bộ mẫu PowerPoint của Đại học Bách khoa Hà Nội](https://hust.edu.vn/vi/he-thong-nhan-dien-thuong-hieu/He-thong-NDTH/hust-powerpoint-template.html) phục vụ trình bày học phần, không hàm ý được trường chứng nhận.
