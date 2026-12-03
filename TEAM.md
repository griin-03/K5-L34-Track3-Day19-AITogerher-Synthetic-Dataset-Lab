# Team

LAB 19 · Dataset từ environment của bạn. Nhóm `AITogerher`.

## Thông tin nhóm

- **Tên nhóm:** `AITogerher`
- **Lớp:** `L3B`
- **Nơi nộp:** `https://github.com/griin-03/K5-L34-Track3-Day19-AITogerher-Synthetic-Dataset-Lab`
- **Task nhóm chọn:** 3-Jug Water Pouring Environment (`WaterJugEnv` + replay-based verifier + BFS reference solver)

## Thành viên

| STT | Họ và tên | MSSV | Vai |
| --: | --------- | ---- | --- |
|   1 | Lê Thanh Tùng | 2A202603819 | Environment, Verifier, Red-team & Dataset Pipeline |
|   2 |           |      |     |
|   3 |           |      |     |

## LeThanhTung-2A202603819

### Phần việc phụ trách

- **Phần 1 (Environment & Verifier):** `env/water_jug.py`, `scripts/red_team.py`, `tests/test_env_and_verifier.py`
- **Phần 2 (Sinh, chấm, lọc & kiểm chứng):** `scripts/generate_dataset.py`, `scripts/verify_stats.py`, `data/*.jsonl`, `data/stats.json`, `README.md`

### Đóng góp cụ thể

- Thiết kế `WaterJugEnv` với `reset(seed)`, `step(action)` (`fill <i>`, `empty <i>`, `pour <i> <j>`), `verify()` và `replay_and_verify(seed, actions)` phát lại toàn bộ chuỗi hành động từ trạng thái sạch `[0, 0, 0]`, kết hợp `bfs_solve()` đảm bảo mọi task sinh ra đều giải được trong `2..4` bước tối ưu (`max_steps = optimal_steps + 2`).
- **Thử lừa verifier (red-team):** Thử 4 ca lừa (trả lời rỗng, chỉ số bình ngoài biên `fill 9`, tự đổ `pour 0 0`, và đệm bước thừa vượt `max_steps`). Cả 4/4 đều bị chặn bởi replay từ `reset(seed)` + regex chặt + kiểm tra ngân sách bước.
- **Dataset:** Chạy thử 2 vòng với `gemini-flash-lite-latest`: vòng pilot (`optimal_steps` 3–7, không có `"plan"`) chỉ đạt `1/30` (3.3%); sau khi chỉnh về độ khó trung bình (`2..4` bước + trường `"plan"`), thu được **30 lượt** (`10` task × `3` lượt): giữ **6 PASS** (`pass_rate = 0.20`), loại **24 FAIL** (12 sai target, 7 vượt `max_steps`, 5 lỗi/thiếu JSON), tạo được **3 cặp DPO** (3 task có cả PASS và FAIL).
- **AI coding assistant:** Có sử dụng trợ lý lập trình AI hỗ trợ cấu trúc code environment, script sinh/lọc dữ liệu và test; toàn bộ số liệu và kết quả kiểm chứng đều chạy trực tiếp từ môi trường cục bộ và `gemini-flash-lite-latest`.

### Bằng chứng

- File: `env/water_jug.py`, `scripts/generate_dataset.py`, `scripts/red_team.py`, `scripts/verify_stats.py`, `data/accepted.jsonl`, `data/rejected.jsonl`, `data/dpo_pairs.jsonl`, `data/stats.json`.
- Lệnh tái kiểm tra không cần API key:
  ```bash
  python -m pytest -q
  python scripts/red_team.py
  python scripts/verify_stats.py
  ```
