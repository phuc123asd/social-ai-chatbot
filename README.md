# Social AI Planner

Ứng dụng local để lập kế hoạch nội dung Facebook/Instagram bằng model mã nguồn mở qua Ollama.

## Chức năng

- Nhập sản phẩm, thương hiệu, khách hàng mục tiêu.
- Upload ảnh thật từ máy.
- AI phân tích ảnh đã upload.
- AI tự search nội dung công khai để lấy insight chung.
- Lọc kết quả search rác như code đồ án, bán buôn, rao vặt tổng hợp; ưu tiên nguồn có tín hiệu bán hàng thật như inbox, feedback, size, outfit.
- Đọc nội dung trang công khai khi truy cập được để lấy mẫu cách viết, thay vì chỉ dùng tiêu đề/snippet.
- Viết bài đăng/caption hoàn chỉnh bằng cách kết hợp search nội dung công khai và ngữ cảnh ảnh đã upload.
- AI đề xuất thêm từ khóa search theo sản phẩm, khách hàng mục tiêu và nền tảng.
- Chọn nguồn search: DuckDuckGo mặc định hoặc Google Programmable Search API.
- Tạo kế hoạch đăng bài 7 ngày.
- Xem kế hoạch dưới dạng bảng content calendar: slot trong tuần, trụ cột nội dung, mục tiêu, định dạng và KPI.
- Duyệt và lưu bài vào lịch nội dung.
- Chỉnh lại bài đã duyệt.
- Xem trước bài đăng theo giao diện mô phỏng feed Facebook với avatar, caption, ảnh, reaction, bình luận và chia sẻ.
- Xuất lịch dạng CSV, JSON hoặc Markdown.

Ứng dụng không tạo ảnh, không tạo video và không tự đăng bài.

## Chạy app

```bash
cd /Users/cps/Documents/social-ai-chatbot
source .venv/bin/activate
streamlit run app.py --server.port 8501
```

Mở:

```text
http://localhost:8501
```

## Model cần có trong Ollama

```bash
ollama pull qwen2.5:3b
ollama pull qwen2.5vl:3b
```

`qwen2.5:3b` dùng để viết caption/kế hoạch.  
`qwen2.5vl:3b` dùng để phân tích ảnh upload.

## Google Search chính thức

App hỗ trợ Google Programmable Search API nếu bạn có:

- Google API key
- Search Engine ID (`cx`)

Khi chưa có hai thông tin này, dùng DuckDuckGo trước. Không nên dùng thư viện scrape Google trực tiếp vì dễ bị chặn captcha và không ổn định.

## Dữ liệu local

- `uploads/`: ảnh người dùng upload được lưu local.
- `data/saved_posts.json`: lịch nội dung đã duyệt.
