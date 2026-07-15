# GateKV — Tổng kết triển khai và định hướng

Tài liệu này ghi lại: (1) đã triển khai gì, quyết định kỹ thuật nào và vì sao, (2) kết quả hiện
tại và đánh giá trung thực về mức độ tin cậy, (3) định hướng tiếp theo. Xem `README.md` cho
hướng dẫn cài đặt/chạy cụ thể — tài liệu này tập trung vào bối cảnh và quyết định.

## 1. Câu hỏi nghiên cứu

LFM2 (Liquid AI) là kiến trúc hybrid: xen kẽ nhiều block ShortConv (gated short convolution,
kernel size K=3, chỉ mixing cục bộ) với một số ít block GQA attention (retrieval tầm xa) — ví dụ
LFM2-350M/1.2B có 16 block, 6 trong số đó là attention. KV cache của attention là bộ nhớ **duy
nhất có thể truy cập ngẫu nhiên, tường minh** trong kiến trúc này; ShortConv chỉ lan truyền thông
tin cục bộ qua residual stream. Điều đó khiến một số token trong KV cache dư thừa (thông tin có
thể suy ra từ ngữ cảnh cục bộ) và một số token thiết yếu (chỉ có thể truy cập được từ đó).

**Câu hỏi cụ thể:** sau khi kiểm soát attention mass, vị trí, và chuẩn K/V, tín hiệu dẫn xuất từ
gate ShortConv (B, C) và độ mới/khả năng tái tạo cục bộ của nó có **giá trị dự đoán gia tăng** cho
việc token KV nào có thể bị loại bỏ (evict) mà không gây hại? Đây là bản rút gọn tối thiểu ("Giai
đoạn A") của chương trình nghiên cứu đầy đủ RQ1-RQ5 mà user đã thiết kế ban đầu.

## 2. Quyết định nền tảng: HF transformers, không phải vLLM (cho giai đoạn này)

Quyết định này được xác nhận rõ ràng với user trước khi code, vì mâu thuẫn với ý định ban đầu
("base trên vllm"):

- vLLM dùng paged KV cache + fused attention kernel (FlashAttention/FlashInfer/Triton/
  FlexAttention) — không expose ma trận attention probability đầy đủ theo từng token, và không hỗ
  trợ per-token KV masking tùy ý mà không viết custom FlexAttention `mask_mod`/`score_mod` (effort
  cao, không có prior-art tương tự).
- Mọi prior-art liên quan (KVCache-Factory, Ada-KV, RocketKV) đều làm characterization trên HF
  `transformers` với `attn_implementation="eager"` + forward hooks + `attention_mask` tùy chỉnh.
- vLLM được để dành cho **giai đoạn sau** (serving-throughput validation), chỉ khi có policy đã
  được kiểm chứng — dùng `vllm/model_executor/models/lfm2.py` (đã có sẵn, tái dùng pattern hybrid
  layer wiring của Jamba/Bamba/Mamba2) làm template tích hợp.

## 3. Những gì đã triển khai (M1-M6)

Toàn bộ dựa trên `uv` + Python, package `gatekv` (src-layout), verify từng milestone trên model
thật (`LiquidAI/LFM2-350M`, sau đó `LiquidAI/LFM2-1.2B`).

### M1 — Instrumentation (`hooks.py`, `features.py`, `attention_stats.py`)

Phát hiện quan trọng lúc code (không có trong tài liệu HF chính thức, phải đọc source +
verify thực nghiệm):

- `Lfm2ShortConv.forward` có nhánh CUDA fast-path (`causal_conv1d_fn`, qua package `causal-conv1d`
  optional) — khi có, `self.conv` (nn.Conv1d thật) **không bao giờ được gọi**, hook trên nó sẽ
  không bao giờ fire. Phải ép chạy `slow_forward` bằng monkeypatch (`force_shortconv_slow_path`),
  không dựa vào việc package đó "tình cờ" không được cài.
- `Lfm2Attention.forward` luôn trả về `attn_weights` (không phụ thuộc `output_attentions=True`) —
  nên **không** truyền `output_attentions=True` ở cấp model (sẽ giữ toàn bộ ma trận `[B,H,T,T]`
  của cả 6 layer cùng lúc, đúng kiểu bùng nổ bộ nhớ O(T²) cần tránh). Thay vào đó hook trực tiếp
  từng `self_attn`, rút gọn ngay thành accumulator O(T) (tổng/max/đếm top-k theo horizon), chạy
  dưới `torch.inference_mode()`.
- Kiểm chứng thực nghiệm tap causal-conv: tap cuối cùng của kernel (`weight[:,0,-1]`) tương ứng
  với đóng góp của chính token hiện tại — cho phép tách chính xác `past_self_contribution_ratio`
  bằng phép trừ (`conv_out - self_contribution`) thay vì phải chạy lại convolution.

Verify: `scripts/m1_verify.py` — assert shape đúng, giá trị hợp lệ (≥0, bị chặn trên bởi lý
thuyết), test guard fast-path.

### M2 — Dữ liệu (`data/ruler.py`, `data/synthetic.py`)

- RULER: dùng bản mirror có sẵn `simonjegou/ruler` (không cần chạy generator gốc), retokenize
  dưới tokenizer LFM2 (bucket "4096" được đo cho tokenizer khác), lọc theo băng token thực tế.
  Phát hiện lỗi: dataset gộp theo task type tuần tự — nếu không shuffle trước khi cắt theo
  `limit`, chỉ lấy được 1 loại task; đã fix bằng `ds.shuffle(seed=...)`.
- 3 điều kiện tổng hợp tự viết (RULER không có): `repeated_needle`, `novel_irrelevant`,
  `smooth_important` — thiết kế để tách bạch "độ mới cục bộ" khỏi "mức độ liên quan toàn cục", vì
  đây chính là phép thử giả thuyết rỗng cốt lõi.
- **Lỗi phát hiện khi verify M3** (không phải lúc code M2): các generator ban đầu không hề chèn
  câu hỏi vào `prompt` — nghĩa là không có token nào ở downstream thực sự phụ thuộc vào needle, nên
  "regret" đo được chỉ là nhiễu continuation, không phải regret thật. Đã thêm `build_eval_text()`
  để nối câu hỏi + đáp án vào cuối, và tham số `query_start/query_end` trong ablation để đo regret
  đúng trên đoạn trả lời thay vì trung bình loãng trên toàn bộ phần còn lại của chuỗi.

Verify: `scripts/m2_verify.py`.

### M3 — Causal ablation (`ablation.py`, `sampling.py`)

- Xác nhận thực nghiệm: `attention_mask` là **cùng một tensor object** dùng chung cho cả 6
  attention layer (do `Lfm2Model.forward` build `causal_mask_mapping` một lần, khóa theo *loại*
  layer chứ không theo *chỉ số* layer). Vì vậy che một token ở một layer cụ thể bắt buộc phải
  dùng `register_forward_pre_hook(..., with_kwargs=True)` khoanh vùng đúng module `self_attn` đó,
  clone mask trước khi sửa (không đụng vào tensor gốc mà layer khác vẫn đọc).
- Quy ước masking: đặt `torch.finfo(dtype).min` cho các vị trí query **sau** token bị che, không
  đụng vào token đó trong chuỗi (không dịch RoPE position) — khớp với convention nội bộ của
  `masking_utils.py`.
- Sanity check bắt buộc trước khi tin bất kỳ con số regret nào: model phải thực sự trả lời đúng
  needle ở baseline (`scripts/m3_verify.py` in ra greedy continuation, so với đáp án thật) — nếu
  không, việc che token không có ý nghĩa gì để đo.

### M4 — Layer sensitivity sweep (`layer_sweep.py`)

Baseline nén kiểu H2O/SnapKV (giữ top-k theo attention nhận được), quét qua 5 tỉ lệ giữ lại
`{1.0, 0.75, 0.5, 0.25, 0.125}` × 6 layer. Kết quả tái lập nhất quán trên cả 350M và 1.2B: **layer
attention đầu tiên (layer 2/16) nhạy cảm hơn 6-10 lần** so với layer cuối (layer 14) khi nén cùng
tỉ lệ — bằng chứng khá thuyết phục rằng layer-uniform budget là bất hợp lý.

### M5 — So sánh predictor + 6 hình (`predict.py`, `plots.py`, `scripts/run_characterization.py`)

Bảng feature mức (token, layer): join feature ShortConv (từ conv layer gần nhất phía trước, quy
ước đã ghi rõ trong code vì conv/attention xen kẽ không trùng vị trí) với thống kê attention nhận
được và nhãn regret từ M3. 3 predictor logistic regression (attention-only / shortconv-only /
combined), held-out theo `example_id` (không theo token, vì token trong cùng 1 ví dụ tương quan).

### M6 — Validate trên LFM2-1.2B

Chạy lại toàn bộ pipeline trên checkpoint lớn hơn (32 attention head, 4 kv-group thay vì 16/2) mà
**không sửa code** — mọi thứ đọc động từ `config.layer_types`/`num_key_value_groups`. Pattern
layer-sensitivity tái lập gần như y hệt 350M.

### Tối ưu hiệu năng (sau khi có pipeline chạy được)

Phát hiện quan trọng nhất: bottleneck thật sự **không phải** compute của forward pass, mà là một
bug đồng bộ host-device trong `sampling.assign_quadrants` — so sánh Python float với tensor CUDA
0-chiều chưa gọi `.item()` bên trong vòng lặp per-token, buộc sync mỗi lần so sánh. Sửa bằng một
dòng `.item()`: giai đoạn sampling từ 15.9s xuống 0.34s/ví dụ (~47 lần). Cộng thêm batching các
forward pass độc lập (chỉ khác `attention_mask`) thành 1 pass batch=N
(`measure_causal_regret_batch`, `sweep_layer_sensitivity` batch theo ratio), và hỗ trợ chia
shard chạy song song nhiều GPU (`--num-shards`/`--device` + `scripts/merge_shards.py`). Tổng cộng:
**3 phút 44 giây → 32 giây** cho một lần chạy validation 6 ví dụ trên 1 GPU H200.

### Kiểm tra khả thi tích hợp vLLM (cập nhật đánh giá ban đầu)

Sau khi hoàn thành M1-M6, đã làm một kiểm tra khả thi riêng (venv độc lập tại
`experiments/vllm_check/`, không đụng vào venv nghiên cứu chính) để xác nhận lại — bằng thực
nghiệm, không chỉ dựa vào nghiên cứu gián tiếp trước đó — khả năng tích hợp vLLM. Kết quả
(`experiments/vllm_check/README.md` có chi tiết đầy đủ):

- **LFM2 chạy đúng trong vLLM 0.25.1**, cả backend `FLASH_ATTN` mặc định lẫn `FLEX_ATTENTION`.
- **Phát hiện mới, tích cực hơn đánh giá ban đầu:** `FlexAttentionImpl.forward()` đọc thuộc tính
  `logical_mask_mod` **trực tiếp trên module Attention của từng layer** mỗi lần gọi — đây là một
  điểm mở rộng chính thức (không phải hack) để implement custom per-token KV masking (phần "ghi"
  của eviction policy) mà **không cần viết kernel attention mới**. Điều này khác với đánh giá ban
  đầu ("custom FlexAttention mask_mod = effort cao, không có prior-art") — quyết định nền tảng
  dùng HF transformers cho giai đoạn characterization vẫn đúng, nhưng bức tranh cho giai đoạn
  serving sau này lạc quan hơn.
- **Vẫn không giải quyết được phần "đọc"** — FlexAttention là fused kernel, không bao giờ trả về
  ma trận attention sau softmax, nên vẫn cần HF eager mode (hoặc quyết định tính trước offline) để
  tính điểm attention-received.
- **Ràng buộc:** dùng full CUDA graph capture thì mọi layer phải chung 1 `logical_mask_mod` —
  muốn mask khác nhau theo layer phải tắt full-graph capture, đánh đổi throughput.

**Ý nghĩa cho định hướng:** không phải "làm lại characterization study trong vLLM" — hạn chế phần
đọc vẫn còn, và kết quả characterization study chưa được validate đủ quy mô (mục 4-5). Nhưng mở
ra một thí nghiệm "phase 2" khả thi: dùng pipeline scoring HF đã có để quyết định offline nên giữ
token KV nào cho một prompt cụ thể, rồi serve prompt đó qua vLLM với `logical_mask_mod` áp quyết
định đó — đo throughput/memory thật, mà không cần vLLM tự tính điểm gì cả. Xem mục 6.3.

## 4. Kết quả hiện tại (quy mô pipeline-validation, KHÔNG phải kết luận cuối cùng)

| Predictor | AUC (350M, 6 ví dụ) | AUC (1.2B, 3 ví dụ) |
|---|---|---|
| attention_only | 0.795-0.818 | 0.883 |
| shortconv_only | 0.698 | 0.701 |
| **combined** | **0.819-0.829** | **0.901** |

(khoảng giá trị do nhiễu số học bf16 giữa các lần chạy batch khác nhau, không phải thay đổi thật)

- **Layer heterogeneity (RQ1): đạt**, tín hiệu mạnh và nhất quán qua 2 checkpoint.
- **Giá trị dự đoán gia tăng của ShortConv (RQ2-RQ4): có xu hướng đúng nhưng chưa đủ mẫu** để kết
  luận — combined thắng attention-only ở cả 2 lần chạy, nhưng n quá nhỏ (6 và 3 ví dụ) để loại trừ
  nhiễu thống kê.
- **Pareto quality-vs-memory (RQ5): cải thiện nhỏ, cùng chiều**, nhưng mới đo trên 1 layer/1 ví dụ.

**Đánh giá trung thực: chưa đủ để thành paper.** Xem chi tiết khoảng trống ở mục 5.

## 5. Khoảng trống cần lấp trước khi công bố kết quả

1. **Cỡ mẫu quá nhỏ** — cần chạy full-scale (300-500 ví dụ) như kế hoạch gốc, không phải 3-6 ví
   dụ validation hiện tại.
2. **Chưa có hồi quy kiểm soát confound** — kế hoạch gốc (RQ4) yêu cầu
   `R = β₀ + β₁·attention + β₂·novelty + β₃·coverage + β₄·position + β₅·‖K‖ + β₆·‖V‖ + layer effects`
   để tách bạch đóng góp của ShortConv khỏi các yếu tố gây nhiễu khác. Hiện mới so sánh 3 tập
   feature thô, chưa hồi quy có kiểm soát.
3. **Held-out mới theo `example_id`, chưa theo loại task** — rủi ro overfit vào đặc điểm riêng của
   3 kịch bản tổng hợp tự thiết kế.
4. **Chưa dùng RULER thật trong pipeline** — `data/ruler.py` đã sẵn sàng nhưng
   `run_characterization.py` mới chỉ chạy trên 3 điều kiện tổng hợp.
5. **Chưa so sánh với baseline đã công bố** (H2O, SnapKV, PyramidKV, Ada-KV) — mới chỉ có baseline
   "attention-only top-k" tự viết.
6. **Chỉ một họ kiến trúc (LFM2)** — claim tổng quát cho "hybrid models" cần thêm ít nhất 1 kiến
   trúc khác (Jamba/Zamba/Bamba) nếu muốn khái quát hóa.
7. **Chưa có ridge-regression cho local KV reconstructability** (feature "stretch goal" trong kế
   hoạch gốc, `e^K, e^V` — dự đoán K/V từ ShortConv state cục bộ) — có thể là feature mạnh hơn gate
   magnitude, chưa thử.

## 6. Định hướng tiếp theo

### 6.1. Ngắn hạn — hoàn thiện characterization study (mục tiêu: trả lời RQ1-RQ4 một cách đáng tin cậy)

- Chạy full-scale: 300-500 ví dụ, trộn RULER (đã có loader) + 3 điều kiện tổng hợp, budget 64
  token/layer/ví dụ, cả 6 layer. Với tốc độ đã tối ưu (~7x + multi-GPU sharding), khả thi trong
  vài giờ thay vì cả ngày.
- Thêm hồi quy kiểm soát confound (mục 5.2) — dùng `statsmodels` hoặc `sklearn` với feature vị trí,
  chuẩn K/V, layer one-hot.
- Held-out theo loại task (`condition`/`task`), không chỉ theo `example_id`.
- Implement baseline H2O/SnapKV/PyramidKV thật (không chỉ "attention-only top-k" tự viết) để so
  sánh công bằng — `KVCache-Factory` là template tham khảo tốt nhất.
- Thử feature "local KV reconstructability" (ridge regression K/V từ ShortConv state) như một
  ứng viên mạnh hơn gate magnitude.

### 6.2. Trung hạn — nếu kết quả full-scale xác nhận tín hiệu dương

- Mở rộng RQ5: thiết kế thuật toán phân bổ ngân sách cache theo layer/kv-group dựa trên
  sensitivity curve đo được (bài toán tối ưu ràng buộc đã có công thức trong thiết kế gốc).
- Test tổng quát hóa: ít nhất 1 kiến trúc hybrid khác ngoài LFM2 (Jamba/Zamba/Bamba) để claim
  không chỉ đúng cho riêng LFM2.
- Benchmark thật: RULER đầy đủ, LongBench, SCBench (đặc biệt phần multi-turn/shared-prefix —
  RocketKV và SCBench đều chỉ ra token bị đánh giá không quan trọng ở turn trước có thể quan
  trọng ở turn sau).

### 6.3. Dài hạn — nếu kết quả trung hạn vẫn tích cực

- Port policy đã kiểm chứng sang vLLM. Đã xác nhận khả thi (mục 3, `experiments/vllm_check/`):
  dùng `logical_mask_mod` trên module Attention (`FlexAttentionImpl`, cần backend
  `FLEX_ATTENTION`, tắt full CUDA graph nếu muốn mask khác nhau theo layer) để áp policy đã quyết
  định offline — đo throughput/latency thật so với full-KV. Vẫn cần cẩn thận với đúng loại bug
  đồng bộ host-device đã gặp ở mục 3 khi viết code Python xung quanh (worse: vLLM phục vụ nhiều
  request đồng thời, chi phí sync nhân theo số request).
- Nếu RQ2-RQ4 cho kết quả âm (ShortConv không có giá trị gia tăng sau kiểm soát), chuyển hướng
  sang: (a) local KV reconstructability thay gate magnitude, (b) dùng thống kê ShortConv tổng hợp
  chỉ để phân bổ ngân sách theo layer (không chọn từng token), (c) kết hợp key/value geometry
  (leverage score, kiểu Compactor) với local coverage.

### 6.4. Tiêu chí quyết định tiếp tục ở mỗi giai đoạn

Giữ nguyên tiêu chí gốc: (1) layer heterogeneity rõ rệt — **đã đạt**; (2) giá trị dự đoán gia tăng
sau kiểm soát confound, tái lập trên ≥2 checkpoint/dataset — **chưa đủ bằng chứng, cần full-scale
run**; (3) cải thiện Pareto quality-vs-memory so với attention-only ở cùng ngân sách — **có xu
hướng đúng, cần đo ở quy mô lớn hơn**. Kết quả âm ở bất kỳ tiêu chí nào vẫn là kết quả có giá trị
khoa học (loại trừ giả thuyết "gate magnitude ≈ semantic salience"), không phải thất bại.

## 7. Tham chiếu nhanh mã nguồn

| Câu hỏi | File |
|---|---|
| Hook ShortConv/attention hoạt động thế nào? | `src/gatekv/hooks.py` |
| Feature ShortConv tính ra sao? | `src/gatekv/features.py` |
| Cơ chế che 1 token ở 1 layer? | `src/gatekv/ablation.py` |
| Layer nào nhạy cảm nhất với nén? | `src/gatekv/layer_sweep.py`, hình `fig1_layer_heatmap.png` |
| Dữ liệu tổng hợp/RULER sinh thế nào? | `src/gatekv/data/synthetic.py`, `src/gatekv/data/ruler.py` |
| Predictor so sánh ra sao? | `src/gatekv/predict.py` |
| Chạy toàn bộ pipeline? | `scripts/run_characterization.py`, xem `README.md` |
| Vì sao nhanh hơn 7x? | `README.md` mục "Performance", `scripts/profile_one_example.py` |
