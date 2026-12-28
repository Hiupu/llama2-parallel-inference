# Llama 2 – Lời thuyết trình và vấn đáp (41 slide)

Slide 1–36: trình bày chính. Slide 37–41: phụ lục, chỉ mở khi được hỏi. Mỗi slide có lời nói ngắn và giải thích kỹ; chỉ đọc lời nói khi trình bày.

## 1. Song song hóa Llama 2

### LỜI NÓI NGẮN

Hôm nay nhóm chúng em nghiên cứu song song hóa suy luận trên mô hình Llama 2, trên CPU và GPU. Vấn đề đặt ra là nếu cùng nhập bốn từ “Once upon a time”, liệu ta có thể cho mô hình kể tiếp đúng câu chuyện ấy nhưng mất ít thời gian hơn hay không? Để trả lời câu hỏi đó, nhóm em tiến hành như sau.

### GIẢI THÍCH KHI THẦY HỎI

Nếu thầy hỏi mục tiêu: nhóm em tối ưu cách thực thi suy luận, tức dùng trọng số của mô hình đã huấn luyện để dự đoán token tiếp theo. Không huấn luyện lại, không đổi kiến trúc hay làm nhỏ mô hình. Giữ câu đầu vào, tokenizer, cách chọn token và cấu hình tương ứng.

Hai tiêu chí độc lập: (1) thời gian suy luận đo trong cùng phạm vi, (2) chuỗi token/văn bản của bản song song có khớp bản tuần tự cùng mô hình không. “Đúng câu chuyện” ở câu mở đầu là khớp đầu ra tham chiếu của từng mô hình, không phải chấm điểm nội dung truyện đúng hay hay. CPU là bộ xử lý trung tâm; GPU dùng nhiều luồng để thực hiện phép nhân và cộng đồng thời. Nguồn: báo cáo, mục 1 và 7.

## 2. Dự án sinh tiếp truyện từ một câu mở đầu

### LỜI NÓI NGẮN

Dự án lấy ví dụ câu mở đầu “Once upon a time”, nghĩa là ngày xửa ngày xưa, rồi cho mô hình sinh tiếp truyện. Nhóm xét ba mô hình 15, 42 và 110 triệu tham số đã huấn luyện sẵn. Sau đó đo thời gian suy luận và đối chiếu đầu ra với bản suy luận tuần tự.

### GIẢI THÍCH KHI THẦY HỎI

TinyStories là các mô hình sinh truyện nhỏ theo kiến trúc Llama 2, đã có file trọng số 15M, 42M, 110M (M: triệu tham số). Tăng số tham số thường tăng số phép nhân và lượng dữ liệu trọng số cần đọc; không mặc định tốc độ tỉ lệ đúng với số tham số.

Trên slide, “Once upon a time” là prompt, phần về Lily do stories15M sinh tiếp. Khi đối chiếu, mỗi mô hình có một bản C tuần tự riêng; không yêu cầu ba mô hình khác nhau sinh truyện giống nhau. Câu mẫu dùng để đo thời gian; bộ nhiều câu dùng để kiểm đầu ra là phép thử riêng.

Nguồn: mô hình trong models/; báo cáo mục 1 và 7.

## 3. Suy luận tuần tự trên một luồng CPU

### LỜI NÓI NGẮN

Trước khi song song hóa, chúng ta phải hiểu cách mô hình hoạt động tuần tự trên một luồng CPU. Đầu tiên tokenizer chuyển câu mở đầu thành dãy token. Mỗi lượt forward xử lý một token qua các lớp, tính điểm cho các token có thể đi tiếp. Sau khi đọc hết prompt, greedy chọn token có điểm cao nhất làm đầu vào lượt sau. Nhìn vào đây, quá trình chọn và sinh token diễn ra tuần tự. Vậy bên trong một lượt forward có những phép tính nào? Nhóm em phóng to chu trình này trước, rồi mới xét phần nào có thể song song hóa.

### GIẢI THÍCH KHI THẦY HỎI

Tokenizer ánh xạ đơn vị văn bản thành ID; một token có thể là phần của từ. Forward lấy biểu diễn vector của token, tính lần lượt qua các lớp, rồi trả logits (một điểm cho mỗi token trong từ vựng). Ví dụ logits [0,2; 1,8; 0,7], greedy chọn phần tử thứ hai vì lớn nhất.

Trong generate, khi còn token thuộc prompt thì dùng token có sẵn; sau khi đọc hết prompt, dùng token vừa chọn làm đầu vào lượt kế tiếp. KV cache lưu K/V của các vị trí trước để dùng attention sau. Vì đầu vào sinh của bước sau chưa biết trước, không thể tính độc lập hai bước greedy liên tiếp. Song song hóa được các phép tính bên trong forward, ví dụ từng hàng ma trận và các head độc lập. Mã: src/core.c, generate(), forward().

## 4. Một lượt forward tuần tự tính gì?

### LỜI NÓI NGẮN

Để thấy bên trong ô forward vừa rồi, ta theo một token cụ thể. Từ ID, mô hình lấy biểu diễn x. Mỗi lớp chuẩn hóa, tính lần lượt Q, K, V, thực hiện attention, chiếu kết quả rồi đến hai nhánh truyền thẳng, SwiGLU và W2. Sau khi đi hết các lớp, mô hình chuẩn hóa lần cuối và tính điểm từ vựng. Greedy nằm ngoài forward, chỉ chọn token sau khi prompt đã được xử lý.

### GIẢI THÍCH KHI THẦY HỎI

Xét bản C tuần tự. Embedding chuyển token ID thành vector x theo trọng số đã huấn luyện. RMSNorm tạo vector đã chuẩn hóa x̂. Các phép chiếu Q=W_Qx̂, K=W_Kx̂, V=W_Vx̂ được tính riêng, lần lượt trong mốc baseline; bản core mới gọi batch nhưng backend tuần tự vẫn tính các phép chiếu theo thứ tự. Q là truy vấn, K dùng so độ phù hợp, V là dữ liệu cần tổng hợp. RoPE áp dụng cho Q/K; K và V được lưu KV cache, attention dùng Q hiện tại và K/V các vị trí trước, rồi Wₒ chiếu kết quả attention. Cộng residual với x, RMSNorm tiếp, W1/W3 tính từ cùng vector mới, SwiGLU kết hợp hai nhánh, W2 chiếu lại rồi cộng residual. Các lớp phụ thuộc lớp trước. RMSNorm cuối và classifier Wcls tạo logits. Trong generate, greedy argmax ngoài forward chỉ dùng để chọn token sinh mới sau khi đọc prompt; trước đó token tiếp theo lấy từ chuỗi prompt.

Ký hiệu x̂ là vector đã chuẩn hóa của từng khối, không nhất thiết giống nhau giữa QKV và W1W3; a là vector attention, h là kết quả kết hợp hai nhánh qua SwiGLU. Số 7/lớp gồm Q,K,V,Wo,W1,W3,W2; +1 cuối toàn forward. Nguồn: src/core.c, forward() và generate(), báo cáo mục 2.

## 5. Một lượt forward: phần nào có thể chia?

### LỜI NÓI NGẮN

Bây giờ vẫn đúng sơ đồ ấy, nhóm em chỉ tô vào phần có thể chia độc lập. Tất cả các ô xanh là phép nhân ma trận với vector: mỗi hàng có thể tự tính một phần tử kết quả. Attention cũng có các head riêng, nhóm có thể chia head trên CPU khi đủ việc. Còn các bước nối nhau và các lớp vẫn phải chờ kết quả trước. Ta lấy một ví dụ hai hàng để thấy vì sao chia như vậy vẫn đúng.

### GIẢI THÍCH KHI THẦY HỎI

Ô xanh gồm bảy phép chiếu trong mỗi lớp và Wcls sau lớp cuối. Với y[i]=Σj W[i,j]×x[j], hàng i chỉ đọc x và hàng tương ứng W, mỗi luồng ghi phần y riêng; không cần giá trị của hàng khác. Trên CPU chia theo hàng; CUDA giao một warp cho một hàng, các lane chia các cột rồi reduction. Việc Q/K/V hoặc W1/W3 chia sẻ đầu vào sẽ được tận dụng ở phần tối ưu sau, nhưng không coi toàn bộ forward hoặc các lớp là song song đồng thời.

Attention là một cơ chế riêng: OpenMP chia theo head; Pthreads có điều kiện/ngưỡng để tránh chia khi quá ít công việc; CUDA của dự án vẫn tính attention ở host tuần tự. Vàng thể hiện phần được xem xét song song trên CPU, không tuyên bố là matmul đã gộp hoặc mọi backend đều song song. Các bước xám không phải đều bất khả song song trong mọi thuật toán; đó là những bước không phải trọng tâm song song hóa được triển khai ở đây. Nguồn: src/core.c, src/backend_omp.c, src/backend_pthread.c, src/backend_cuda.cu; báo cáo.

## 6. Nhân ma trận hai hàng với vector cột

### LỜI NÓI NGẮN

Cụ thể cách song song hóa phép nhân ma trận thực hiện như thế nào? Trên slide, y bằng ma trận trọng số W nhân vector đầu vào x. W là trọng số mô hình đã học, còn x là vector trung gian trong forward. Kết quả hàng 1 là 14 và hàng 2 là 16. Hai hàng được tính riêng biệt, từ đó làm cơ sở chia luồng cho các hàng.

### GIẢI THÍCH KHI THẦY HỎI

Matmul tên trong mã cho phép nhân ma trận–vector. W có d hàng, n cột, x có n phần tử; y có d phần tử. Công thức y[i] = Σ(j=0…n−1) W[i,j] × x[j]. W là trọng số đã học và không đổi khi suy luận; x là vector trung gian, y cũng là vector trung gian chứ không phải chuỗi văn bản/token kế tiếp.

Với x = (2,3), hàng (1,4) cho 14; hàng (5,2) cho 16. Nếu x đổi thành (3,2) thì y = (11,19). Hai hàng đọc W,x và không cần kết quả của nhau. Chia hàng không đổi thứ tự cộng trong từng dot_row trên CPU. Mã: src/backend.h, dot_row(), matmul_rows(); báo cáo mục 2.

## 7. Ba câu hỏi khi song song hóa

### LỜI NÓI NGẮN

Từ ví dụ hai hàng ma trận có thể tính độc lập vừa rồi, nhóm em đặt ra ba câu hỏi. Thứ nhất, những phần việc nào có thể song song hóa mà vẫn đảm bảo kết quả đúng? Thứ hai, sau khi song song hóa hiệu năng thực tế cải thiện bao nhiêu so với bản tuần tự? Thứ ba, những chi phí nào phát sinh khi chạy song song và nhóm em có thể tối ưu chúng như thế nào?

### GIẢI THÍCH KHI THẦY HỎI

Câu hỏi 1 thuộc phân rã và phụ thuộc dữ liệu: chỉ chia phần có đầu vào đã sẵn sàng và đầu ra riêng, hoặc dùng cộng gộp nếu cùng một tổng.

Câu hỏi 2 thuộc thực nghiệm: lấy Tₛ của C tuần tự và Tₚ của cấu hình cùng mô hình, cùng bài toán. Speedup S = Tₛ/Tₚ; tỷ số thời gian R = Tₚ/Tₛ; phần trăm giảm thời gian = 1−R; hiệu suất E = S/p khi p là số bộ xử lý. Các đại lượng này khác mức sử dụng CPU.

Câu hỏi 3: xét chi phí giao việc, chờ, bộ nhớ, chia sẻ tài nguyên và truyền CPU–GPU. Cần đo trước/sau tối ưu cùng điều kiện, không quy toàn bộ thay đổi tốc độ cho một nguyên nhân chưa tách.

## 8. Ba cách khai thác tính song song

### LỜI NÓI NGẮN

Để trả lời câu hỏi thứ nhất, nhóm em xét ba cách khai thác tính song song trong bài giảng: chia miền dữ liệu, chia tác vụ, và đường ống. Vì nhóm em song song hóa phép nhân ma trận với vector trong một lượt forward, nên cách chính là phân rã theo miền dữ liệu, chia các hàng độc lập. Khi tối ưu, nhóm nhận diện thêm các phép chiếu độc lập có chung đầu vào để gộp lần giao việc, nhưng vẫn chia các hàng cho các luồng.

### GIẢI THÍCH KHI THẦY HỎI

Bám bài giảng Introduction to Parallel Programming, Part 1: slide 17 liệt kê ba cách. Slide 18 mô tả domain decomposition là chia các phần tử dữ liệu cho bộ xử lý trước, rồi xác định những tác vụ mỗi bộ xử lý làm. Slide 31 mô tả task (functional) decomposition là chia tác vụ trước, rồi xác định phần dữ liệu từng bộ xử lý đọc/ghi. Slide 38 gọi pipelining là một dạng đặc biệt của task decomposition, theo kiểu dây chuyền. Vì vậy chúng không phải ba nhóm loại trừ tuyệt đối; Part 5, slide 41–45 còn minh họa các hoạt động song song lồng nhau.

Với Llama 2, phân rã miền dữ liệu phù hợp nhất cho matmul: y[i] = tổng W[i,j]×x[j]. Các hàng đọc chung W và x, biến tổng riêng, ghi y[i] riêng; x=(2,3), hàng (1,4) cho 14, hàng (5,2) cho 16. Chỉ khi phép tính sau cần đủ y mới đồng bộ.

Nếu hỏi phân rã tác vụ: Q=W_Qx, K=W_Kx, V=W_Vx từ cùng vector đã chuẩn hóa có thể tính độc lập. Q là truy vấn, K dùng tính độ phù hợp, V chứa thông tin tổng hợp; attention tính điểm Q·Kᵀ/√d_h, softmax và tổng có trọng số của V. Pthreads/CUDA gộp các phép chiếu rồi chia theo hàng, không dành cố định ba luồng cho Q/K/V. Nếu hỏi đường ống: mã hóa câu B trong lúc forward câu A được khi nhiều yêu cầu độc lập có bộ đệm/KV riêng; các token greedy liên tiếp của một chuỗi phải chờ nhau. Bài hiện xử lý một prompt mỗi lần nên chưa triển khai pipeline yêu cầu.

Cách diễn đạt chính xác: nhóm kết hợp việc nhận diện và gộp các tác vụ độc lập với song song hóa theo miền dữ liệu nhằm giảm chi phí giao việc và đồng bộ. Đây không phải hai chiến lược triển khai ngang nhau; không cố định một luồng cho Q, một luồng cho K, một luồng cho V. Xem minh họa slide 28–30.

## 9. Chia công việc trong cùng một bước forward

### LỜI NÓI NGẮN

Trong một lượt forward, nhóm em chọn chia theo dữ liệu. Với ví dụ hai hàng, mỗi luồng tính một hàng. Cả hai cùng đọc x nhưng ghi vào hai ô khác nhau của y. Tổng quát, ta chia các hàng W cho nhiều luồng vì mỗi hàng tạo một phần tử đầu ra độc lập; chỉ đồng bộ khi bước sau cần cả vector y.

### GIẢI THÍCH KHI THẦY HỎI

Hàng W độc lập như ví dụ ở slide 6, nên luồng 0 có thể kết thúc trước/sau luồng 1 mà không đổi y. Hai luồng đọc cùng x; chỉ bước sau cần toàn bộ y mới phải đồng bộ.

Nếu thầy hỏi hình head bên phải: mỗi head xử lý một lát dữ liệu riêng. stories15M có vector 288 phần tử và 6 head, mỗi head 48 phần tử. Trong câu “Lily đặt táo vào giỏ rồi lấy nó ra”, head 1 và head 2 có thể chú ý các từ khác nhau. Q biểu diễn truy vấn hiện tại; K để tính độ phù hợp, V chứa thông tin cần tổng hợp; softmax đổi các điểm sang trọng số. Ví dụ 0,7×10 + 0,3×20 = 13, trong thực tế V là vector. Các tỷ lệ táo/giỏ trên slide chỉ là minh họa, không phải đo attention của mô hình. Tham khảo attention_head trong src/backend.h.

## 10. Vì sao có thể chia hàng mà vẫn giữ kết quả?

### LỜI NÓI NGẮN

Muốn chia vòng lặp đúng, nhóm em kiểm tra mỗi lượt đọc gì và ghi vào đâu. Các hàng của W độc lập nên có thể chia trực tiếp; nếu chia các cột cùng một hàng thì cần cộng gộp tổng riêng. Các head cũng có thể chia khi dữ liệu đã sẵn sàng, nhưng token tiếp theo vẫn phải đợi token trước.

### GIẢI THÍCH KHI THẦY HỎI

Quan hệ phụ thuộc: hai lượt độc lập khi không đọc đầu ra chưa được tính, không cùng ghi một ô và không làm thay đổi điều kiện chạy của nhau. Hàng i đọc W và x, dùng biến val riêng rồi ghi y[i]; hàng k không đụng y[i].

Cộng cột có phụ thuộc vào tổng trước. Ví dụ nếu hai luồng đều đọc tổng 0 rồi lần lượt ghi 2 và 12, kết quả có thể chỉ còn 12 thay vì 14. Đó là data race; khắc phục bằng tổng riêng và reduction. CUDA làm reduction trong warp; CPU trong bài thường giữ vòng cột tuần tự.

Sau khi đã có Q/K/V và RoPE, mỗi head ghi lát riêng của att, xb. Lớp sau và token sau cần dữ liệu từ bước trước nên giữ thứ tự. Báo cáo mục 2; src/backend.h.

## 11. Công cụ triển khai trên CPU và GPU

### LỜI NÓI NGẮN

Nhóm em giữ bản CPU tuần tự làm mốc và triển khai ba cách. OpenMP giao vòng lặp cho thư viện, Pthreads tự chia dải hàng trên CPU, còn CUDA giao một warp 32 luồng GPU cho mỗi hàng. Ta lần lượt xem mỗi cách chia và đồng bộ như thế nào.

### GIẢI THÍCH KHI THẦY HỎI

Bản C tuần tự là mốc một luồng xử lý mọi hàng. OpenMP và Pthreads cùng chạy trên CPU nhưng điều phối khác nhau: OpenMP dùng chỉ thị vòng lặp và runtime, Pthreads lập nhóm luồng tự quản. CUDA chia trên GPU NVIDIA; một warp 32 lane tính một hàng.

Điều kiện dùng kết quả: tuần tự kết thúc vòng lặp; OpenMP qua barrier ngầm; Pthreads luồng chính xong việc và g_pending=0; CUDA chép y về và đồng bộ stream. Mọi bản giữ cùng bài toán, không đổi tokenizer hoặc cách chọn greedy.

Nhân vật lý là phần cứng thực thi, thread là dòng thực thi có thể được hệ điều hành xếp lịch; GPU warp là nhóm luồng của kiến trúc NVIDIA, không tương đương 32 nhân CPU. Báo cáo mục 2–3.

## 12. OpenMP chia vòng lặp theo hàng

### LỜI NÓI NGẮN

Ở OpenMP, mỗi lượt lặp tính một hàng. Ví dụ 288 hàng với bốn luồng dùng lịch static thì mỗi luồng nhận 72 hàng liên tiếp. Cuối vòng lặp, các luồng phải hoàn thành trước khi mô hình dùng vector kết quả.

### GIẢI THÍCH KHI THẦY HỎI

#pragma omp parallel for schedule(runtime) chia các lượt i=0…d−1. Mỗi i trỏ W+i×n rồi dot_row() tính tích vô hướng và chỉ ghi xout[i]. omp_set_num_threads(p) yêu cầu số luồng. Khi biến môi trường OMP_SCHEDULE không đặt, dự án chọn static; attention dùng schedule(static).

Với 288 hàng, 4 luồng static không chia chunk riêng: 0–71, 72–143, 144–215, 216–287. Các hàng cùng độ dài nên static hợp lý. Dynamic cấp thêm nhóm lượt khi luồng xong, hữu ích khi công việc không đều nhưng tăng chi phí điều phối. Barrier cuối vòng bảo đảm y đầy đủ. Hai luồng cùng đọc x không cần khóa nếu x giữ nguyên. Mã src/backend_omp.c.

## 13. Pthreads tự chia hàng và đồng bộ

### LỜI NÓI NGẮN

Ở Pthreads, bốn luồng gồm luồng chính và ba luồng phụ tạo sẵn. Chẳng hạn luồng số 2 nhận hàng 144 đến 215. Luồng chính giao việc, tự tính phần của mình rồi đợi bộ đếm luồng phụ về không. Cả nhóm được tái sử dụng cho lượt sau.

### GIẢI THÍCH KHI THẦY HỎI

Với N hàng, T luồng, id = 0…T−1: first=floor(N×id/T), last=floor(N×(id+1)/T). Khoảng [first,last) gồm first, loại last. 288 hàng, T=4, id=2: [144,216), thực tính hàng 144–215. Nếu N=10: [0,2), [2,5), [5,7), [7,10); không trùng, không sót.

Chương trình tạo p−1 luồng phụ bằng pthread_create, luồng chính id=0 cũng tính. Ghi mô tả việc, g_pending=p−1 rồi publish_job thay đổi g_generation; luồng phụ nhận ra job mới. Mỗi luồng phụ hoàn thành giảm g_pending nguyên tử, tránh mất lượt giảm. Luồng chính chạy do_job(0) rồi chờ g_pending=0. Chỉ lúc thoát mới phát JOB_QUIT và pthread_join. Mã src/backend_pthread.c.

## 14. Hai cách điều phối luồng trên CPU

### LỜI NÓI NGẮN

OpenMP để thư viện quản lý vòng lặp và điểm chờ. Pthreads tự quản lý nên nhóm có thể bỏ qua việc chia những tác vụ quá nhỏ. Với attention ở mô hình 15 triệu và bốn luồng, chỉ 15 vị trí cuối trong 128 vị trí đủ lớn để chia.

### GIẢI THÍCH KHI THẦY HỎI

OpenMP dùng thư viện để quản lý fork/join, lịch vòng lặp và barrier. Với Pthreads, nhóm tự tạo luồng, công thức chia dải, phát việc, chờ bộ đếm, nên có thể kiểm lượng việc trước khi điều phối.

Attention stories15M: dim=288, với p=4, ước lượng việc mỗi luồng = 2×288×(pos+1)/4=144×(pos+1). Ngưỡng 16.384; pos=112 cho 16.272 (chưa đạt), pos=113 cho 16.416 (đạt). Từ 113 đến 127 có 15 vị trí, đánh số từ 0. Ở 8 luồng cả 128 vị trí dưới ngưỡng. Đây là chỉ số ước lượng, không phải thời gian tính đo được; matmul vẫn được chia. OpenMP chia head ở mọi vị trí. Mã backend_attention của hai backend.

## 15. CUDA giao một hàng cho một warp

### LỜI NÓI NGẮN

Sang CUDA, một warp gồm 32 luồng cùng tính một hàng. Với ví dụ hai cột, hai luồng tính ra 2 và 12 rồi cộng gộp thành 14. Với 288 cột, mỗi luồng xử lý chín cột cách nhau 32 vị trí trước khi cộng các tổng riêng.

### GIẢI THÍCH KHI THẦY HỎI

Trong src/cuda_matvec.ptx, matvec gán một warp (32 lane, id 0…31) cho một hàng. Lane ℓ xử lý các cột ℓ, ℓ+32,… cho đến n. Với 2 cột, lane0 tính 2, lane1 tính 12, các lane2–31 góp 0; reduction qua shfl.sync.bfly ở khoảng 16,8,4,2,1 rồi chỉ lane0 ghi 14.

Với 288 cột, mỗi lane tính 288/32=9 tích riêng (lane1: 1,33,65,…,257), tích lũy FP32. Không phải GPU phát 288 luồng cho từng hàng. Thứ tự cộng có thể khác CPU, vì số thực hữu hạn nên không nhất thiết từng giá trị trung gian giống nhau. Kiểm tra cuối là chuỗi token/văn bản. Báo cáo mục 3.

## 16. CPU gửi lệnh cho GPU qua CUDA stream

### LỜI NÓI NGẮN

Trên GPU, trọng số được nạp một lần. CPU gửi vector x, gọi kernel, nhận y rồi chờ kết quả mới dùng tiếp. Mỗi block có bốn warp, nên ma trận 288 hàng cần 72 block. Đây vẫn là một lượt tính trong forward.

### GIẢI THÍCH KHI THẦY HỎI

Một block có 128 luồng = 4 warp, tối đa 4 hàng. Tổng số block=ceil(d/4); 288 hàng cần 72 block, 289 hàng cần 73 block; các warp vượt chỉ số hàng phải thoát trước khi đọc.

CPU nạp PTX qua CUDA Driver API, cấp phát VRAM và trọng số, tạo stream. Mỗi nhóm matmul: cuMemcpyHtoDAsync x từ bộ nhớ ghim; cuLaunchKernel matvec; cuMemcpyDtoHAsync y; cuStreamSynchronize rồi đọc y. Các lệnh cùng stream thực hiện theo thứ tự. Async chỉ cho CPU gửi yêu cầu mà chưa đợi ngay ở lời gọi; trong bài CPU vẫn chờ từng nhóm, không phải pipeline token. Mã src/backend_cuda.c, backend_matmul_batch().

## 17. Cách đo hiệu năng và đối chiếu đầu ra

### LỜI NÓI NGẮN

Để so công bằng, nhóm giữ nguyên mô hình, câu mở đầu và cách chọn greedy. Đồng hồ đo 128 lượt forward, trong đó mô hình chọn 124 token mới, không tính nạp mô hình và mã hóa câu. Mỗi cấu hình có lượt làm nóng, sau đó lấy trung vị của các lượt ghi theo từng đợt. Đầu ra được kiểm riêng.

### GIẢI THÍCH KHI THẦY HỎI

Điều kiện: prompt “Once upon a time”, nhiệt độ 0/greedy, tokenizer và mô hình giữ nguyên, seed 1 trong phép đo 27/12. Prompt có 5 token kể cả BOS. Token đầu đã là biến đầu vào; 4 lượt đầu dùng tiếp token có sẵn, từ lượt 5 mới chọn token mới: 128−(5−1)=124 token mới.

Đồng hồ QueryPerformanceCounter: total_ms bắt đầu sau mã hóa prompt và nạp mô hình; prefill đến token mới đầu tiên, decode cho 123 token mới còn lại; tắt in với -q 1. Lượt làm nóng riêng, trung vị là số đứng giữa. Ngày 27/12 theo 1–4 nhân vật lý: 5 lượt ghi/cấu hình. Ngày 19/12 theo 1,2,4,8 luồng CPU: 3 lượt. Hai đợt so CPU–CUDA ngày 01/12 và 19/12: 5 lượt mỗi cấu hình. S=Tₛ/Tₚ cao tốt, R=Tₚ/Tₛ thấp tốt. Kiểm hash token/văn bản riêng, không phải phép đo độ chính xác ngôn ngữ. Nguồn: report()/generate(), protocol.json.

## 18. Matmul chiếm 98,30% thời gian tuần tự

### LỜI NÓI NGẮN

Nhóm em đo bản tuần tự 15 triệu tham số ngày 27/12. Trong khoảng 1.951 mili giây, nhân ma trận đã chiếm gần 1.918 mili giây, tức 98,30%. Đây là lý do nhóm ưu tiên tăng tốc matmul trước.

### GIẢI THÍCH KHI THẦY HỎI

Lấy cùng lượt tuần tự số 2 ngày 27/12, là lượt có total_ms trung vị trong 5 lượt. Tổng 1.951,127 ms = matmul 1.917,948 ms (98,30%) + attention 19,108 ms (0,98%) + còn lại 14,071 ms (0,72%). Không chọn trung vị riêng của từng thành phần rồi cộng vì có thể không cùng lượt.

Phần còn lại là tổng trừ hai vùng đã đo, có các thao tác ngoài hai vùng và chi phí đo. Nếu tính cả attention thì tỷ lệ có thể chia theo giả định lạc quan là 99,28%, song thực tế Pthreads chỉ chia khi đủ ngưỡng. 9 cấu hình CPU × 5 lượt = 45 lượt có 124 token mới và cùng hash với bản tuần tự. Nguồn results/kiem_tra_20261227/20261227_124230, raw.csv.

## 19. Giới hạn Amdahl khi chỉ chia matmul

### LỜI NÓI NGẮN

Vậy dù chỉ còn 1,70% thời gian tuần tự, bốn nhân có đạt đúng bốn lần không? Theo Amdahl, nếu chỉ chia matmul và bỏ qua chi phí phụ, tổng thời gian lý tưởng vẫn gần 513 mili giây. Trần tăng tốc là 3,81 lần, để đối chiếu với kết quả thực.

### GIẢI THÍCH KHI THẦY HỎI

Amdahl giả sử giữ khối lượng công việc cố định, phần song song chia đều trên p bộ xử lý tương đương, bỏ qua chi phí phụ κ. Tₛ=σ+φ, f=σ/Tₛ, T_lý_tưởng=σ+φ/p, S≤1/[f+(1−f)/p].

Chỉ chia matmul: σ=19,108+14,071=33,179 ms, φ=1.917,948 ms, f≈1,70%. p=4: 33,179+1.917,948/4=512,666 ms; S≈3,81×. p→∞, còn nguyên 33,179 ms, S∞≈58,81× (không phải tốc độ thực tế). Nếu giả định toàn attention cũng chia được, σ=14,071 ms, trần 4 nhân 3,92× và S∞≈138,66×. Đây là kịch bản giả định vì số head hữu hạn và ngưỡng attention. Nguồn báo cáo mục 4, bảng 5.

## 20. Pthreads đạt 3,14× trên 4 nhân vật lý

### LỜI NÓI NGẮN

Trên bốn nhân vật lý, Pthreads giảm thời gian 15 triệu tham số từ khoảng 1.951 xuống 621 mili giây, tức nhanh gấp 3,14 lần. OpenMP đạt 1,97 lần. Hiệu suất Pthreads so với mức bốn nhân lý tưởng là 78,6%, không phải phần trăm CPU đang chạy.

### GIẢI THÍCH KHI THẦY HỎI

Đợt theo nhân ngày 27/12 trên i5-9300H: 4 nhân vật lý/8 CPU logic, giới hạn process affinity {0}, {0,2}, {0,2,4}, {0,2,4,6}; yêu cầu số luồng bằng số nhân. Windows vẫn quyết định luồng nào chạy trên nhân nào; không khẳng định ghim riêng từng worker. Mỗi cấu hình 5 lượt ghi sau warm-up.

Mốc tuần tự 1.951,127 ms. Pthreads4: 620,795 ms, S=3,14×, R=31,82%, giảm 68,18%, E=S/4=78,6%. OpenMP4: 992,013 ms, S=1,97×, R=50,84%, E=49,2%. OpenMP 1 luồng vẫn chịu điều phối (0,93×). Năm lượt Pthreads4 từ 586,343 đến 1.129,559 ms; trung vị giảm ảnh hưởng một mẫu chậm. Karp–Flatt e=(1/S−1/p)/(1−1/p) gộp các chi phí, không thay tỷ lệ tuần tự f. Báo cáo mục 5.

## 21. Tám luồng dùng chung bốn nhân vật lý

### LỜI NÓI NGẮN

Core i5 này có bốn nhân vật lý và tám CPU logic. Trong đợt CPU ngày 19/12, Pthreads tám luồng trên 110 triệu tham số nhanh gấp 4,79 lần bản tuần tự, nhưng chỉ nhanh thêm 1,28 lần so với bốn luồng. Hai luồng logic chung nhân vẫn chia sẻ tài nguyên.

### GIẢI THÍCH KHI THẦY HỎI

i5-9300H có bốn nhân vật lý, tám CPU logic (Hyper-Threading). Hai luồng logic chung nhân có thể tận dụng tài nguyên rảnh nhưng chia sẻ tài nguyên thực thi; 8 luồng không phải 8 nhân vật lý.

Đợt 19/12 chế độ High performance, Windows tự xếp lịch, ba lượt ghi/cấu hình. 110M: Tₛ=15.504,870 ms; Pthreads4=4.128,622; Pthreads8=3.234,301. S8=15.504,870/3.234,301≈4,79×; riêng 8 so 4 = 4.128,622/3.234,301≈1,28×. 15M OpenMP lại từ 990,059 ms (4) lên 1.035,714 ms (8). S8 4,79× không mâu thuẫn trần 3,81× của slide 19: khác mô hình, số bộ xử lý giả định và đợt đo. Nguồn report mục 6.

## 22. Mốc 4× và cách kiểm tra

### LỜI NÓI NGẮN

Nhóm em tách riêng một phép nhân để xem mốc lý tưởng. Với 400 hàng và bốn nhân, mỗi nhân nhận 100 hàng thì thời gian lý tưởng bằng một phần tư. Trong phép thử thật, nhóm giữ 288 cột và thay số hàng, số luồng; mỗi cấu hình đo bảy lượt.

### GIẢI THÍCH KHI THẦY HỎI

Ví dụ lý tưởng: 400 hàng × 1 µs/hàng = 400 µs. Bốn nhân chia 100 hàng/người, thời gian 100 µs nếu tính đồng thời, chia đều, không chi phí điều phối. S=4× chỉ là giả định.

Phép thử matmul riêng: giữ 288 cột; số hàng 32, 128, 288, 1.152, 4.608, 18.432; số luồng 1,2,4,8; 7 lượt mỗi ô → 6×4×7=168 lượt. Đối chiếu với đầu ra 1 luồng cho 168/168 khớp. Đơn vị ở đây là micro giây, không phải giây/mili giây của suy luận. Nguồn results/summary_matmul_20261201_043843.csv.

## 23. Cùng 8 luồng, lợi ích đổi theo số hàng

### LỜI NÓI NGẮN

Ở 32 hàng, tám luồng lại chậm hơn một luồng. Nhưng khi tăng lên 4.608 hàng, tám luồng nhanh gấp 4,75 lần một luồng và 1,41 lần bốn luồng. Như vậy, tăng số luồng chỉ hữu ích khi có đủ việc để bù chi phí giao việc và chờ.

### GIẢI THÍCH KHI THẦY HỎI

32 hàng: Pthreads1=8,164 µs, Pthreads4=3,486 µs, Pthreads8=16,574 µs. S8=8,164/16,574≈0,49×, chậm khoảng gấp đôi một luồng. Một luồng trong nhóm 8 chỉ có 4 hàng; chi phí giao việc/chờ có thể lấn át tính toán.

4.608 hàng: một luồng 1.391,699 µs, bốn luồng 411,890 µs, tám luồng 293,107 µs. S8 so 1=4,75×; riêng tăng từ 4 lên 8 là 1,41×, tiết kiệm khoảng 28,8% thời gian. Đến 18.432 hàng S8 so 1 giảm còn 3,49×. Không suy ra chính xác do cache/băng thông/chờ khi chưa tách đo. Chọn số luồng theo kích thước và thực nghiệm.

## 24. CUDA giảm thời gian suy luận trên cả ba mô hình

### LỜI NÓI NGẮN

Đợt 1/12, với 110 triệu tham số, CPU tuần tự mất 15,432 giây, Pthreads tám luồng còn 3,564 giây và CUDA còn 1,982 giây. GPU nhanh gấp 7,79 lần bản tuần tự, nhưng chỉ nhanh thêm 1,80 lần so với CPU tốt nhất. Hai con số khác nhau vì khác mốc so sánh.

### GIẢI THÍCH KHI THẦY HỎI

Đợt 01/12 trên i5-9300H + GTX 1050, HP Recommended, 128 lượt forward, trung vị 5 lượt. Đơn vị giây. CPU tốt nhất trong các cấu hình đã thử là Pthreads8.

15M: tuần tự 1,986; Pthreads8 0,575; CUDA 0,473 → so tuần tự 4,20×; so CPU 1,22×. 42M: 5,926; 1,444; 0,882 → 6,72× và 1,64×. 110M: 15,432; 3,564; 1,982 → 7,79× và 1,80×. Hai tỷ lệ khác vì tử số khác, không phải CUDA đổi tốc độ. 90/90 lượt khớp hash của đợt này; bộ 216 ở slide 34 là phép kiểm khác. Nguồn summary_cuda_20261201_012833.csv.

## 25. Tăng từ 4 lên 8 luồng cho kết quả khác nhau

### LỜI NÓI NGẮN

Cùng bản Pthreads cũ và mô hình 15 triệu, tăng từ bốn lên tám luồng trên Core i3 làm thời gian giảm, nhưng trên Core i5 lại tăng từ 1,491 lên 3,584 giây. Cả hai máy có bốn nhân vật lý và tám luồng logic, nên phải xem sâu hơn thay vì kết luận chỉ từ số luồng.

### GIẢI THÍCH KHI THẦY HỎI

Hai máy cùng 4 nhân vật lý/8 luồng logic. Bản Pthreads cũ, stories15M: i3-10105 ngày 23/11 bốn luồng 0,513 s → tám 0,402 s (tăng tốc thêm 1,28×). i5-9300H ngày 27/11 bốn luồng 1,491 s → tám 3,584 s (chậm hơn).

Kết quả hai máy/hai đợt chỉ chỉ ra thêm luồng không luôn tăng tốc. Không kết luận Core i5 yếu hơn Core i3 trong mọi trường hợp; khác phần cứng, tải, lịch hệ điều hành và điều kiện đo. Để khoanh phần tăng, slide sau chỉ dùng số i5 cùng đợt và so hai với tám luồng. Nguồn raw_20261123_151839.csv và raw_20261127_194412.csv.

## 26. 8 luồng chậm hơn: phần tăng nằm ở đâu?

### LỜI NÓI NGẮN

Ở slide trước, nhóm em so bốn với tám luồng trên hai máy. Bây giờ chỉ nhìn máy i5 và so hai với tám luồng. Tổng thời gian tăng từ 1,349 lên 3,584 giây, tức thêm 2,235 giây. Riêng matmul tăng 1,895 giây, chiếm khoảng 85% phần tăng. Vậy nhóm cần tập trung xem vùng matmul.

### GIẢI THÍCH KHI THẦY HỎI

Đợt 27/11, Core i5-9300H, Pthreads cũ, stories15M, 128 forward. Đọc đúng hai cột 2 và 8 luồng, cùng mô hình và đợt. Số liệu từ các lượt có total_ms trung vị: tổng 1,349 → 3,584 s, chênh 2,235 s. Matmul 1,307 → 3,202 s, chênh 1,895 s. 1,895/2,235≈84,8% (làm tròn 85%). Đây là tỷ trọng trong phần tăng thêm, không phải tỷ trọng matmul trên tổng 3,584 s. Tỷ trọng sau là 3,202/3,584≈89,3%.

Bảng gốc còn có attention 0,022→0,354 s và phần còn lại 0,020→0,027 s; các giá trị làm tròn tới 0,001 s nên tổng chênh có thể lệch 0,001 s. Phần ngoài matmul tăng khoảng 2,235−1,895=0,340 s. Vùng matmul gồm việc tính và chờ; chưa đo riêng chi phí đồng bộ. Mốc bốn luồng 1,491 s ở slide 25 chỉ dùng so 4→8, không dùng cho phép tính +2,235. Nguồn: results/raw_20261127_194412.csv, bảng Core i5 ở phụ lục.

## 27. Vì sao thêm luồng có thể làm chậm?

### LỜI NÓI NGẮN

Vì sao thêm luồng có thể chậm? Với phép chiếu Q gồm 288 hàng, hai luồng nhận 144 hàng mỗi luồng, còn tám luồng chỉ nhận 36. Dù việc ít hơn, chương trình vẫn phải phát việc và chờ đủ kết quả. Bên cạnh đó, sáu head chia tám luồng và tám luồng logic dùng chung bốn nhân vật lý. Đây là các khả năng, chưa phải nguyên nhân đã được đo riêng.

### GIẢI THÍCH KHI THẦY HỎI

Phép chiếu Q của stories15M có d=288 hàng; n=288 cột. Chia dải [floor(d·id/T),floor(d·(id+1)/T)). Với T=2: mỗi luồng 144 hàng. T=8: mỗi luồng 36 hàng; phân phối vẫn đúng, nhưng việc trên mỗi luồng giảm 4 lần. Các thao tác phát việc, đánh thức, kiểm bộ đếm và đồng bộ vẫn phát sinh; luồng xong trước có thể đợi các luồng khác.

Bản Pthreads cũ chia attention theo 6 head, nên khi có 8 luồng thì tối đa 6 luồng thực sự có head để tính; 2 luồng không có head vẫn nằm trong nhóm. CPU i5 có 4 nhân vật lý, 8 CPU logic; hai luồng logic trên cùng nhân chia sẻ tài nguyên thực thi và bộ nhớ đệm. Đây là cơ chế khả dĩ, không chứng minh cơ chế nào đóng góp bao nhiêu vào mức tăng. Để xác định nguyên nhân riêng cần bấm giờ phần tính, chờ hoặc thay từng yếu tố trong cùng điều kiện. Không nói 85% thời gian tăng do đồng bộ. Nguồn: stories15M.bin, Pthreads cũ và số đo theo thành phần.

## 28. Gộp tác vụ độc lập, rồi chia theo hàng

### LỜI NÓI NGẮN

Cụ thể, nhóm em nhận diện được Q, K và V đều đọc cùng vector đầu vào. Giả sử mỗi phép có hai hàng. Bản cũ giao từng phép rồi chờ, tổng ba lần. Bản tối ưu giao cả sáu hàng một lần: luồng 0 tính Q1, Q2, K1; luồng 1 tính K2, V1, V2. Chia như thế vẫn cho ba kết quả riêng, rồi mới chờ một lần. W1 và W3 cũng gộp theo cách này.

### GIẢI THÍCH KHI THẦY HỎI

Trong core.c dòng 340–346, QKV gọi backend_matmul_batch từ cùng x̂, đầu ra q và vùng K/V riêng. Dòng 389–393 gộp W1/W3 từ cùng vector đã chuẩn hóa của khối truyền thẳng. QKV và W1W3 ở hai khối có đầu vào khác nhau, không gộp cả năm phép cùng lúc. Gộp ở mức tổ chức tác vụ, không cộng trọng số, không thay số phép nhân/cộng, và không gán cố định một luồng cho từng phép.

Pthreads backend_matmul_batch (170–188) cộng số hàng của các phép trong batch, một run_job; các dải hàng của worker có thể cắt qua biên Q/K/V. Ví dụ 2 hàng mỗi phép, 2 worker, tổng 6: [0,3) gồm Q1,Q2,K1, [3,6) gồm K2,V1,V2. Đầu ra từng phép vẫn ghi riêng. Nếu chỉ dùng 1 luồng hoặc quá ít hàng, backend dùng đường tuần tự. CUDA backend_matmul_batch (160–203) truyền chung x một lần, kernel xử lý tổng số hàng và ghi các vùng y riêng. Ngược lại OpenMP (61–66) vẫn lặp qua từng phép chiếu và chia hàng ở từng phép. Vì vậy 3→1 lần giao/chờ là minh họa cụ thể cho Pthreads nhiều luồng chạy batch; không áp dụng máy móc cho mọi backend. Kết quả bit FP32 trên CPU tính cùng thứ tự tích lũy theo hàng; GPU có thứ tự reduction khác, phải đối chiếu đầu ra thực nghiệm.

## 29. Trong mỗi lớp: 7 → 4 lần giao việc

### LỜI NÓI NGẮN

Quay lại một lớp forward đã trình bày, nhóm em thấy có bốn nhóm matmul theo thứ tự. QKV từ ba lần giảm còn một, W1 và W3 từ hai còn một. Riêng Wo phải chờ attention, W2 phải chờ SwiGLU nên không gộp với nhóm trước. Tổng số lần giao việc matmul của mỗi lớp giảm từ bảy xuống bốn.

### GIẢI THÍCH KHI THẦY HỎI

src/core.c: QKV gọi batch ở 340–346, Wₒ gọi riêng ở 377, W1/W3 gọi batch ở 389–393, W2 gọi riêng ở 406, classifier ở 418 sau vòng lặp. QKV độc lập cùng input thứ nhất, W1/W3 độc lập cùng input của FFN sau attention và residual/chuẩn hóa. Wₒ nhận vector attention; W2 nhận h sau SwiGLU. Chúng không cùng sẵn input nên phải tuân thủ thứ tự.

Cũ Q,K,V (3) + Wo(1) + W1,W3(2) + W2(1)=7. Mới QKV(1)+Wo(1)+W1W3(1)+W2(1)=4. Đây là số lần điều phối matmul Pthreads khi đủ hàng và có nhiều luồng, và không tính các job attention. OpenMP batch vẫn lặp riêng từng phép; CUDA gộp kernel và truyền chung x một lần, cơ chế khác. Số phép nhân toán học không giảm.

## 30. Một lượt forward: 43 → 25 lần giao việc

### LỜI NÓI NGẮN

Mô hình 15 triệu tham số có sáu lớp. Mỗi lượt forward còn một phép chiếu từ vựng ở cuối. Vậy với Pthreads, số lần điều phối matmul giảm từ 43 còn 25, bớt 18 lần, chứ không giảm khối lượng phép nhân. Bản mới còn tối ưu cách chờ của luồng và attention nhỏ, nên tiếp theo ta đo tác động chung bằng thí nghiệm A/B.

### GIẢI THÍCH KHI THẦY HỎI

stories15M.bin có 6 lớp; 7×6+1=43 trước và 4×6+1=25 sau. +1 là classifier Wcls sau RMSNorm cuối (core.c 418). Bớt 18/43≈41,9% số lần điều phối matmul, không phải giảm 41,9% thời gian suy luận hay phép toán. Con số này là khi đường Pthreads nhiều luồng dispatch đủ hàng; attention không nằm trong phép đếm. Với một luồng hoặc quá ít hàng có đường tuần tự.

A/B ở slide 31 đo cả gộp batch, quay chờ ngắn rồi ngủ, và attention nhỏ chạy tuần tự. Không quy toàn bộ cải thiện cho riêng gộp tác vụ; muốn biết tác động riêng phải giữ các yếu tố khác cố định và đo đối chứng. Nguồn: core.c và backend_pthread.c.

## 31. Bản mới có lợi ở những cấu hình nào?

### LỜI NÓI NGẮN

Đây là bảng so Pthreads mới với Pthreads cũ, cùng một mô hình, số luồng và đợt A/B ngày 27/11, không phải so với tuần tự. Ví dụ với mô hình 15 triệu và 8 luồng, bản cũ mất 1,288 giây, bản mới 0,968 giây. Lấy phần thời gian tiết kiệm chia thời gian cũ thì giảm khoảng 24,8%. Dấu cộng nghĩa là giảm thời gian, dấu trừ là tăng. Mức giảm lớn nhất trong bảng là 58,4% ở 42 triệu và tám luồng; nhưng một số cấu hình lại chậm hơn. Đây là tác động chung của gói tối ưu.

### GIẢI THÍCH KHI THẦY HỎI

A/B ngày 27/11 trên Core i5, mỗi phiên bản và cấu hình có 3 lượt với 128 forward, cùng mô hình và số luồng. Trung vị là số giữa khi sắp xếp 3 total_ms. % giảm thời gian=(T_cũ−T_mới)/T_cũ×100%; dương là tiết kiệm thời gian, âm là tăng thời gian, không phải speedup hay % so bản tuần tự. Thời gian trên slide làm tròn 3 chữ số thập phân giây, còn % tính từ ms chưa làm tròn.

Các trung vị ms (cũ → mới, phần trăm giảm; tính từ số gốc chưa làm tròn):

stories15M · 2 luồng: 1169,924 → 1169,255 ms; +0,1%.

stories15M · 4 luồng: 732,989 → 787,316 ms; −7,4%.

stories15M · 8 luồng: 1288,135 → 968,457 ms; +24,8%.

stories42M · 2 luồng: 3031,981 → 3288,255 ms; −8,5%.

stories42M · 4 luồng: 1641,041 → 1614,297 ms; +1,6%.

stories42M · 8 luồng: 3347,100 → 1393,005 ms; +58,4%.

stories110M · 2 luồng: 7432,273 → 7511,594 ms; −1,1%.

stories110M · 4 luồng: 3978,246 → 4087,819 ms; −2,8%.

stories110M · 8 luồng: 3019,145 → 2822,263 ms; +6,5%.

15M/8: (1288,135−968,457)/1288,135×100% = 24,8171%, làm tròn 24,8%. 15M/2 chỉ giảm 0,669 ms (0,0572%); nên coi gần như không đổi trong điều kiện này, không khẳng định cải thiện chắc chắn qua 3 lượt. Giá trị 3,584 s ở slide 26 thuộc đợt đo khác, không được so trực tiếp với 0,968 s ở đợt A/B này.

Bản mới đồng thời gộp job, đổi cơ chế chờ, attention theo ngưỡng; A/B đo tác động chung, không chứng minh mức đóng góp của từng tối ưu. Muốn đo riêng phải giữ các yếu tố còn lại cố định (ablation). Nguồn results/pthread_ab_raw_20261127_201736.csv và pthread_ab_summary_20261127_201736.csv; đã đối chiếu trung vị từng 9 cấu hình với summary, mở phụ lục slide 41 để xem 3 lượt.

## 32. CUDA giữ trọng số trong bộ nhớ GPU

### LỜI NÓI NGẮN

Sang GPU, trọng số được giữ trong VRAM để không phải chuyển lại mỗi vòng. GPU tính nhân ma trận bằng FP32, CPU vẫn làm chuẩn hóa, mã hóa vị trí, attention, hàm kích hoạt và chọn token. Vì thế phải tính cả thời gian chuyển vector và đợi kết quả.

### GIẢI THÍCH KHI THẦY HỎI

GPU giữ W trong VRAM một lần cho mỗi tiến trình, dùng lại cho mọi bước. Một nhóm Q/K/V dùng chung x nên gửi x một lần, vẫn trả ba đầu ra đúng chỗ. GPU xử lý matvec FP32, CPU giữ điều phối.

CPU làm RMSNorm (chuẩn hóa độ lớn), RoPE (gắn vị trí cho Q/K), attention (kết hợp ngữ cảnh), SwiGLU (kích hoạt có cổng), greedy chọn token. CPU phải nhận y trước bước phụ thuộc; việc chép vector và đồng bộ vẫn tốn thời gian. Hướng thử tiếp: giữ nhiều dữ liệu trung gian hơn trên GPU và đo riêng truyền/kernel/chờ, không coi là tối ưu đã triển khai. Nguồn báo cáo mục 3, 7.

## 33. Chi phí còn lại của bản CUDA

### LỜI NÓI NGẮN

Với 110 triệu tham số ngày 1/12, thời gian vùng matmul giảm từ 3,397 xuống 1,793 giây, đã tính cả chuyển vector và chờ. Nhưng mỗi forward vẫn gọi 49 kernel, và chi phí nạp mô hình tăng từ 177 lên 330 mili giây. Nếu sinh rất ít token, lợi ích GPU có thể nhỏ hơn.

### GIẢI THÍCH KHI THẦY HỎI

110M, ngày 01/12, Pthreads8/CUDA: tổng suy luận 3,564→1,982 s; vùng matmul 3,397→1,793 s bao gồm gửi x, kernel, nhận y và đồng bộ GPU. Không gọi 1,793 s là kernel thuần.

Nạp mô hình/tokenizer 177→330 ms, phần CUDA chép W vào VRAM; mốc nạp bắt đầu sau khởi tạo driver/JIT PTX, không phải cold start hoàn chỉnh. Với 12 lớp: 4×12+1=49 kernel mỗi forward; 128×49=6.272 lần gọi. Tốc độ decode trên CUDA 15M/42M/110M lần lượt 271,1/145,3/64,4 token/s; đây chỉ là giai đoạn sinh tiếp, không lấy làm tốc độ toàn quy trình. Khi sinh ít token, cần tính cả chi phí nạp. Nguồn benchmark_cuda_20261201_012833.md.

## 34. CUDA và Pthreads trong lần đo lại ngày 19/12

### LỜI NÓI NGẮN

Trong lần đo lại 19/12, CUDA và Pthreads gần ngang nhau ở 15 triệu tham số, còn CUDA nhanh thêm 1,31 lần ở 42 triệu và 1,51 lần ở 110 triệu. Nhóm kiểm riêng 24 câu, ba mô hình và ba bản song song: cả 216 lượt khớp đầu ra tuần tự. Điều này xác nhận bộ mẫu đã chạy.

### GIẢI THÍCH KHI THẦY HỎI

Đợt 19/12 GPU dùng High performance, 5 lượt/cấu hình; đợt 01/12 dùng HP Recommended. Không trộn số giữa các đợt. Pthreads8 so CUDA: 15M 511,443→507,925 ms, S=1,007× (chỉ 3,518 ms chênh trung vị; khoảng 492,718–575,462 và 497,626–517,546 ms chồng lấn). 42M 1.210,739→922,161 ms, S≈1,31×; 110M 3.186,671→2.115,394 ms, S≈1,51×. 110M so tuần tự 15.544,5 ms là 7,35×.

Bộ kiểm riêng 24 prompt×3 mô hình×3 backend song song OpenMP8/Pthreads8/CUDA=216 đối chiếu với 72 mốc tuần tự; 216/216 khớp số token, hash chuỗi token và văn bản từng byte. Không phải bộ 183 prompt cũ. FP32 cộng khác thứ tự vẫn có thể chọn cùng argmax; không chứng minh mọi trường hợp tương lai đều giống. Nguồn báo cáo mục 7 và results/retest_20261219.

## 35. Kết luận theo ba câu hỏi

### LỜI NÓI NGẮN

Nhóm em trả lời ba câu hỏi như sau. Cách chính là chia theo miền dữ liệu vì các hàng ma trận độc lập. Về hiệu năng, Pthreads trên bốn nhân đạt 3,14 lần với mô hình 15 triệu; CUDA trên mô hình 110 triệu nhanh hơn CPU tốt nhất từ 1,51 đến 1,80 lần trong hai đợt đo. Cuối cùng, nhóm kết hợp việc nhận diện và gộp các tác vụ độc lập với song song hóa theo miền dữ liệu nhằm giảm chi phí giao việc và đồng bộ. Điều cuối cùng nhóm em rút ra là không có phương pháp song song nào luôn tốt nhất; chỉ có phương pháp phù hợp với bài toán. Ta phải xét quy mô phần việc độc lập, chi phí đồng bộ và phần cứng trước khi chọn cách chạy. Ví dụ, tám luồng không phải lúc nào cũng nhanh hơn bốn luồng, và với mô hình 15 triệu, CUDA ở lần đo 19/12 gần ngang Pthreads.

### GIẢI THÍCH KHI THẦY HỎI

Trả lời ba câu: (1) phân rã theo miền dữ liệu là cách triển khai chính: chia hàng, attention chia theo head CPU khi phù hợp; không chia liên tiếp các token greedy. Gộp các phép chiếu độc lập có chung input là bước tổ chức tác vụ, vẫn chia các hàng cho worker (Pthreads có thể cắt qua biên Q/K/V), không cố định 3 luồng. OpenMP vẫn chạy lần lượt các phép chiếu; CUDA gộp row kernel và truyền input một lần. (2) 15M ngày 27/12: 98,30% thời gian tuần tự nằm ở matmul, Pthreads4=3,14×, OpenMP4=1,97×. 110M CUDA so CPU tốt nhất Pthreads8 = 1,80× ngày 01/12 và 1,51× ngày 19/12. (3) giảm lần điều phối matmul bằng gộp phép chiếu; giảm truyền trọng số khi giữ W trên GPU. A/B đo cả gói tối ưu Pthreads, không chứng minh riêng một yếu tố.

Nếu thầy yêu cầu chọn GPU: mô hình 15M ở lần đo 19/12 gần ngang CPU; không kết luận GPU luôn nhanh hơn. Nên đo đúng tải, cùng mốc, warm-up, trung vị, đối chiếu đầu ra, và tính cả nạp nếu chỉ sinh ít token.

Kết luận chung dựa trên hai phản ví dụ: 8 luồng có thể tạo overhead quá lớn trên mô hình nhỏ và 4 nhân vật lý/8 logic; 15M lần đo 19/12 Pthreads8 511,443 ms và CUDA 507,925 ms, gần ngang nhau ở trung vị (khoảng dao động còn chồng lấn). Không có một kỹ thuật luôn nhanh nhất: chọn theo số phần việc độc lập, kích thước dữ liệu, chi phí giao việc/đồng bộ/truyền và tài nguyên vật lý, rồi đo cùng điều kiện.

## 36. Cảm ơn!

### LỜI NÓI NGẮN

Phần trình bày của nhóm em xin dừng tại đây. Em cảm ơn thầy cô đã lắng nghe và xin mời thầy cô đặt câu hỏi.

### GIẢI THÍCH KHI THẦY HỎI

Gợi ý vấn đáp: Nhóm dựa trên llama2.c của Andrej Karpathy, tự hiện thực/điều chỉnh song song hóa và đo/kiểm đầu ra. Không tự nhận huấn luyện mô hình mới. Pthreads nhanh hơn OpenMP trong số đo này có thể liên quan gộp phép chiếu, tránh attention nhỏ và cách điều phối khác, nhưng cần ablation mới tách ảnh hưởng thư viện.

Một luồng OpenMP có thể chậm hơn C tuần tự vì runtime. Hash khớp không chứng minh mọi giá trị FP32 bằng nhau, ví dụ logits (2,0;1,0) và (2,1;0,9) đều chọn phần tử đầu. Muốn giảm GPU overhead tiếp, thử giữ nhiều dữ liệu trung gian và bấm giờ từng thành phần. Nếu hỏi số trái chiều, nêu máy, mô hình, phiên bản, số luồng, đợt đo rồi mở đúng phụ lục 37–41. Phần chính kết thúc ở đây; chỉ mở phụ lục khi thầy hỏi.

## 37. Chọn số luồng theo mô hình

### LỜI NÓI NGẮN

Nếu được hỏi chọn số luồng, nhóm mở đúng đợt A/B ngày 27/11. Bản Pthreads mới ở 15 triệu nhanh nhất với bốn luồng; 42 và 110 triệu nhanh nhất với tám luồng trong các cấu hình đã thử.

### GIẢI THÍCH KHI THẦY HỎI

Bảng chọn số luồng cho Pthreads mới trong A/B Core i5 ngày 27/11, đơn vị giây: 15M (2/4/8) = 1,169/0,787/0,968, chọn 4; 42M = 3,288/1,614/1,393, chọn 8; 110M = 7,512/4,088/2,822, chọn 8.

Chỉ chọn thấp nhất trong 3 cấu hình có ở bảng. Không lấy mốc 4 luồng 15M ở ngày 27/11 để tính GPU 01/12: đợt 01/12 đo lại và Pthreads8 tốt nhất cả ba mô hình. Bảng là phụ lục kiểm chứng cách chọn, không tạo luật chung. Nguồn pthread_ab_summary_20261127_201736.csv.

## 38. Ba lượt A/B dao động thế nào?

### LỜI NÓI NGẮN

Với 42 triệu ở tám luồng, trung vị bản cũ là 3,347 giây, bản mới 1,393 giây. Mức giảm là 58,4%, nhưng ba lượt đo còn dao động; không phải mọi lượt mới đều nhanh hơn mọi lượt cũ.

### GIẢI THÍCH KHI THẦY HỎI

42M, Pthreads8, A/B cùng máy i5: ba lượt bản cũ sắp tăng dần 1,314; 3,347; 4,884 s. Bản mới 1,236; 1,393; 1,688 s. Trung vị là số giữa. (3,347−1,393)/3,347≈0,584 → giảm 58,4% thời gian.

Lượt cũ 1,314 s nhanh hơn trung vị mới 1,393 s; do vậy không thể nói tất cả lượt bản mới thắng từng lượt cũ. Chỉ ba lượt/bản, cần thêm lượt và kiểm điều kiện nền nếu muốn ước lượng biến thiên chắc hơn. Nguồn pthread_ab_raw_20261127_201736.csv.

## 39. Phụ lục 1 · Core i3, ngày 23/11

### LỜI NÓI NGẮN

Ở bảng gốc Core i3 ngày 23/11, trung vị Pthreads tám luồng ở 15 triệu là 0,402 giây. So với trung vị bốn luồng 0,513 giây, tăng tốc thêm khoảng 1,28 lần.

### GIẢI THÍCH KHI THẦY HỎI

Bảng gốc Core i3-10105 ngày 23/11, mỗi ô ba lượt theo thứ tự chạy, đơn vị giây. Với stories15M Pthreads cũ: 8 luồng = 0,465; 0,402; 0,314. Sau sắp xếp trung vị 0,402. 4 luồng trung vị 0,513. Mức tăng từ 4→8 = 0,513/0,402 ≈1,28×; tỷ lệ giảm thời gian ≈21,6%.

Để chứng minh số ở slide 25, mở đúng hàng/cột; không dùng ô của OpenMP hoặc mô hình khác. Nguồn results/raw_20261123_151839.csv.

## 40. Phụ lục 2 · Core i5, ngày 27/11

### LỜI NÓI NGẮN

Ở bảng gốc Core i5 ngày 27/11, Pthreads cũ tám luồng ở 15 triệu có trung vị 3,584 giây từ lượt thứ ba. Khi phân tích vùng matmul, phải lấy thành phần từ đúng lượt đó.

### GIẢI THÍCH KHI THẦY HỎI

Bảng gốc Core i5-9300H ngày 27/11, Pthreads cũ stories15M tám luồng có 6,076; 3,294; 3,584 s. Sắp thứ tự 3,294; 3,584; 6,076 → trung vị chính là lượt 3. Khi tính matmul 3,202 s dùng phần đo cùng lượt 3; không tính trung vị độc lập các thành phần rồi giả định chúng cùng lượt.

Mốc 4 luồng là 1,491 s; bảng phân tích phần tăng ở slide 26 dùng 2 luồng 1,349 s. Bảng này khác A/B ở sau dù cùng ngày, không ghép 3,584 s với 0,968 s làm mức tối ưu. Nguồn results/raw_20261127_194412.csv.

## 41. Phụ lục 3 · A/B trên Core i5

### LỜI NÓI NGẮN

Bảng cuối là đợt A/B trên Core i5. Cùng 15 triệu và tám luồng, trung vị bản cũ là 1,288 giây, bản mới là 0,968 giây, giảm khoảng 24,8%. Không được lấy mốc cũ của một đợt khác.

### GIẢI THÍCH KHI THẦY HỎI

Bảng A/B trên i5 cùng đợt, mỗi ô 3 lượt. 15M8 cũ: 1,945; 1,191; 1,288 s → trung vị 1,288 s. Mới: 0,968; 1,026; 0,812 s → trung vị 0,968 s. Giảm (1,288−0,968)/1,288≈24,8%; theo số gốc ms: 1.288,135→968,457.

Đây là cách tính có cùng máy/cấu hình/mô hình/đợt, không so với trung vị 3,584 s từ bảng i5 trước. Mở hàng 42M8 để kiểm mức 58,4% tại slide 38. Nguồn results/pthread_ab_raw_20261127_201736.csv và bảng summary tương ứng.
