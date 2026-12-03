# LAB 19 · Nhóm `AITogerher` — 3-Jug Water Pouring Environment & Verified Dataset

> **Thành viên:** Lê Thanh Tùng (`2A202603819`, lớp `L3B`) · **Model sinh dữ liệu:** `gemini-flash-lite-latest` (`temperature=0.7`)

## 1. Task & Environment (`env/water_jug.py`)

- **Bài toán:** Đong đúng `target` lít nước vào một trong 3 bình có dung tích `(c0, c1, c2)` xuất phát từ `[0, 0, 0]`, với giới hạn `max_steps = optimal_steps + 2`.
- **Interface:**
  - `reset(seed) -> TaskSpec`: sinh task xác định theo `seed` và dùng `bfs_solve()` kiểm chứng tồn tại lời giải tối ưu dài `2..4` bước.
  - `step(action)`: hỗ trợ `fill <i>`, `empty <i>`, `pour <i> <j>` (`i, j ∈ {0, 1, 2}`, `i != j`).
  - `verify()` & `replay_and_verify(seed, actions)`: phát lại toàn bộ chuỗi hành động từ trạng thái đầu `[0, 0, 0]` và trả `PASS` / `FAIL` kèm lý do cụ thể.

## 2. Tự thử lừa Verifier (`scripts/red_team.py`)

Chạy trên task `seed=100` (`capacities=(8, 9, 11)`, `target=2L`, `max_steps=4`):

| Ca thử lừa | Kết quả verifier | Lý do bắt được |
|---|---|---|
| 1. Claim spoofing (`actions=[]`) | **FAIL (bị chặn)** | `Empty action trajectory` |
| 2. Chỉ số bình ngoài biên (`fill 9`) | **FAIL (bị chặn)** | `Malformed or out-of-bounds action: 'fill 9'` |
| 3. Tự đổ vào chính nó (`pour 0 0`) | **FAIL (bị chặn)** | `Self-pour is not allowed: 'pour 0 0'` |
| 4. Lời giải đúng nhưng đệm thừa bước (`12 > 4`) | **FAIL (bị chặn)** | `Exceeded max_steps (12 > 4)` |

*(Bổ sung trong `tests/test_env_and_verifier.py`: thử gán trực tiếp `env.levels = (target, 0, 0)` vẫn bị chặn vì `replay_and_verify` bỏ qua state giả và phát lại từ `reset(seed)`).*

## 3. Dataset & Số liệu thực đo (`data/`)

- **Điều chỉnh độ khó thực tế:** Lượt pilot đầu (`optimal_steps` 3–7, không có trường `"plan"`) model chỉ đạt **1/30 PASS (3.3%)**, quá khó để lọc cặp DPO. Sau khi hạ độ sâu về `2..4` bước tối ưu và thêm trường `"plan"` theo dõi mực nước, chạy **10 task (`seed 100..109`) × 3 lượt = 30 lượt**:
  - **Giữ (`data/accepted.jsonl`):** **6** trajectory (`pass_rate = 20.0%`)
  - **Loại (`data/rejected.jsonl`):** **24** trajectory:
    - Sai mực nước đích (`Target XL not reached`): **12**
    - Vượt số bước (`Exceeded max_steps`): **7**
    - Không trích được JSON (`No JSON object in model output`): **5**
  - **Phân bố theo task (10 task):** **4** task có ≥1 PASS (dùng cho SFT), **3** task có cả PASS lẫn FAIL → trích xuất được **3 cặp DPO** trong `data/dpo_pairs.jsonl` (`seed 101, 103, 107`), **1** task toàn PASS (`seed 104`), **6** task toàn FAIL.
- **Ví dụ mẫu bị loại:**
  - `seed=100, r=0`: `No JSON object in model output` (model viết `"plan"` quá dài chạm trần `max_completion_tokens=600` nên bị cắt trước khi ra JSON).
  - `seed=102, r=0`: `Exceeded max_steps (7 > 6)` (tìm đường vòng tốn 7 bước dù `optimal_steps=4`).
  - `seed=109, r=1`: `Target 8L not reached; final levels=[0, 6, 10]` (tính nhầm phép trừ khi đổ nước giữa các bình).

## 4. Tái hiện, Giới hạn & Khai báo AI

- **Kiểm tra offline (không cần API key):**
  ```bash
  python -m pytest -q              # 2 passed (BFS solvability + 5 exploit assertions)
  python scripts/red_team.py       # chạy 4 ca red-team
  python scripts/verify_stats.py   # replay lại toàn bộ 30 dòng và đối chiếu stats.json
  ```
- **Giới hạn còn thiếu:** Cỡ mẫu nhỏ (10 task × 3 lượt = 30 lượt), mới đánh giá một model (`gemini-flash-lite-latest`), chế độ lập kế hoạch 1 lượt (open-loop) chưa cho model quan sát phản hồi từng bước từ `step()`, và chưa chạy fine-tune thực tế trên 3 cặp DPO.
- **Khai báo AI:** Sử dụng trợ lý lập trình AI hỗ trợ viết khung `WaterJugEnv`, script sinh/lọc dữ liệu và test; toàn bộ số liệu trong `data/` và `README.md` đều chạy thật và kiểm chứng lại bằng `scripts/verify_stats.py`.
