# Individual Report: Lab 3 - Chatbot vs ReAct Agent

- **Student Name**: Le Cong Thanh
- **Student ID**: 2A202600091
- **Date**: 2026-04-06

---

## I. Technical Contribution (15 Points)

_Describe your specific contribution to the codebase (e.g., implemented a specific tool, fixed the parser, etc.)._

- **Modules Implementated**: `src/tools/formatter.py`
- **Code Highlights**: Thiết kế và triển khai hàm `validate_alpha_json(json_string)`. Đoạn logic này sử dụng `json.loads` để parse dữ liệu và kiểm tra chặt chẽ sự tồn tại của đúng 5 trường bắt buộc: `["category", "input_variable", "economic_rationale", "trading_logic", "direction"]`.
- **Documentation**: Module này đóng vai trò như một bộ lọc (Guardrail) trong vòng lặp ReAct. Thay vì để hệ thống crash khi LLM trả về format sai, hàm sẽ kiểm tra và trả về biến boolean `is_valid`. Nếu `False`, ReAct Agent sẽ nhận được thông báo lỗi qua Observation và tự động kích hoạt quá trình tự sửa lỗi (Self-correction) ở bước Thought tiếp theo.

---

## II. Debugging Case Study (10 Points)

_Analyze a specific failure event you encountered during the lab using the logging system._

- **Problem Description**: LLM sinh ra đúng thông tin nội dung nhưng lại bọc chuỗi JSON trong cặp thẻ markdown (ví dụ: `json ... `), khiến hàm `json.loads(json_string)` trong tool formatter quăng lỗi ngoại lệ (Exception). Agent bị rơi vào vòng lặp lặp lại hành động sinh JSON sai định dạng.
- **Log Source**: Trích xuất từ terminal, Agent trả về lỗi tại bước Action: `JSONDecodeError: Expecting value: line 1 column 1 (char 0)`.
- **Diagnosis**: Mặc dù System Prompt đã yêu cầu trả về cấu trúc JSON, bản chất của các LLM tạo sinh vẫn thường tự động thêm ký tự định dạng markdown để hiển thị đẹp hơn trên giao diện chat. Bộ parser hiện tại quá cứng nhắc, nhận toàn bộ chuỗi thô nên không thể bóc tách được.
- **Solution**: Tôi đã bắt block `try...except` để đảm bảo chương trình không bị dừng đột ngột, đồng thời xử lý chuỗi đầu vào (dùng regex hoặc `.strip()`) để loại bỏ các ký tự markdown trước khi đưa vào `json.loads()`.

---

## III. Personal Insights: Chatbot vs ReAct (10 Points)

_Reflect on the reasoning capability difference._

1.  **Reasoning**: Qua bài test thực tế, khi yêu cầu Chatbot tìm bài báo xuất bản vào "tháng 3 năm 2026", nó đã rơi vào ảo giác (Hallucination) hoàn toàn. Chatbot tự lấy dữ liệu cũ từ năm 2012 ("Time Series Momentum") và 2019 ("Empirical Asset Pricing via Machine Learning") để đắp vào câu trả lời. Ngược lại, khối `Thought` của ReAct Agent giúp nó nhận thức được điểm mù kiến thức của mình và chủ động gọi Tool `search_arxiv` để lấy dữ liệu thời gian thực.
2.  **Reliability**: Chatbot thể hiện ưu thế hơn Agent ở mặt tốc độ và độ trễ. Trong log kiểm thử, Chatbot chỉ mất khoảng 10 giây (10009 ms) cho truy vấn ngắn, trong khi một chuỗi ReAct phức tạp có thể đội thời gian lên nhiều lần do phải chờ các API tools phản hồi. Agent hoạt động kém hơn Chatbot nếu bài toán chỉ yêu cầu tóm tắt văn bản thông thường không cần tra cứu.
3.  **Observation**: Môi trường phản hồi rất quan trọng. Khi tool `formatter.py` của tôi trả về `Observation: Thiếu trường 'direction'`, Agent lập tức đọc thông tin này ở bước tiếp theo và nhận ra lỗi thiếu sót để đắp thêm dữ liệu vào thay vì bị crash.

---

## IV. Future Improvements (5 Points)

_How would you scale this for a production-level AI agent system?_

- **Scalability**: Thay vì đợi Agent đọc tuần tự từng bài báo, có thể chuyển đổi kiến trúc gọi Tool sang dạng bất đồng bộ (Asynchronous Tool Calling) để lấy Abstract từ nhiều Paper ID cùng một lúc, giúp tối ưu hóa thời gian chạy.
- **Safety**: Bắt buộc phải có chốt chặn Human-in-the-loop (HITL). Agent chỉ được phép đề xuất JSON, sau đó hiển thị lên UI để Researcher con người phê duyệt tính hợp lý của phần `economic_rationale` trước khi đưa biểu thức Alpha vào hệ thống backtest.
- **Performance**: Xây dựng một cơ sở dữ liệu Vector (Vector DB) lưu trữ các biểu thức Alpha đã từng được parse thành công. Trước khi gọi LLM API để tạo JSON mới, hệ thống sẽ check cache xem bài báo này đã từng được bóc tách chưa để tiết kiệm token và giảm thiểu Rate Limit.

---
