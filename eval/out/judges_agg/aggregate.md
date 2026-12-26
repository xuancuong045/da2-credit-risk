## Điểm chính (trung vị của 4 giám khảo)

| Bài | C1 | C2 | C3 | C4 | C5 | C6 | C7 | C8 | Tổng |
|---|---|---|---|---|---|---|---|---|---|
| H | 1.5 | 4 | 4 | 4 | 4 | 3 | 4 | 4 | 28.5 |
| A0_1 | 4 | 3.5 | 4 | 4 | 4 | 4 | 4 | 4 | 31.5 |
| A0_2 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 32 |
| A1_1 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 32 |
| A1_2 | 3.5 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 31.5 |

## judge_v2 (nvidia/nemotron-3-ultra-550b-a55b:free)

| Bài | C1 | C2 | C3 | C4 | C5 | C6 | C7 | C8 | Tổng |
|---|---|---|---|---|---|---|---|---|---|
| H | 1 | 4 | 4 | 4 | 4 | 3 | 4 | 4 | 28 |
| A0_1 | 4 | 3 | 4 | 4 | 4 | 4 | 4 | 4 | 31 |
| A0_2 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 32 |
| A1_1 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 32 |
| A1_2 | 2 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 30 |

## judge_v3b (gemini-3.6-flash)

| Bài | C1 | C2 | C3 | C4 | C5 | C6 | C7 | C8 | Tổng |
|---|---|---|---|---|---|---|---|---|---|
| H | 2 | 4 | 4 | 4 | 4 | 3 | 4 | 4 | 29 |
| A0_1 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 32 |
| A0_2 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 32 |
| A1_1 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 32 |
| A1_2 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 32 |

## judge_v4 (gemini-helium)

| Bài | C1 | C2 | C3 | C4 | C5 | C6 | C7 | C8 | Tổng |
|---|---|---|---|---|---|---|---|---|---|
| H | 1 | 2 | 3 | 3 | 2 | 2 | 3 | 3 | 19 |
| A0_1 | 3 | 1 | 2 | 2 | 3 | 2 | 3 | 3 | 19 |
| A0_2 | 4 | 2 | 3 | 3 | 4 | 3 | 3 | 3 | 25 |
| A1_1 | 3 | 3 | 2 | 3 | 3 | 3 | 3 | 3 | 23 |
| A1_2 | 3 | 3 | 3 | 4 | 4 | 3 | 3 | 3 | 26 |

## judge_v8 (command-a-plus-05-2026)

| Bài | C1 | C2 | C3 | C4 | C5 | C6 | C7 | C8 | Tổng |
|---|---|---|---|---|---|---|---|---|---|
| H | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 32 |
| A0_1 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 32 |
| A0_2 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 32 |
| A1_1 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 32 |
| A1_2 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 4 | 32 |

## Lệch ≥ 2 điểm giữa giám khảo: 11 ô
- H C1: judge_v2 1, judge_v3b 2, judge_v4 1, judge_v8 4
- H C2: judge_v2 4, judge_v3b 4, judge_v4 2, judge_v8 4
- H C5: judge_v2 4, judge_v3b 4, judge_v4 2, judge_v8 4
- H C6: judge_v2 3, judge_v3b 3, judge_v4 2, judge_v8 4
- A0_1 C2: judge_v2 3, judge_v3b 4, judge_v4 1, judge_v8 4
- A0_1 C3: judge_v2 4, judge_v3b 4, judge_v4 2, judge_v8 4
- A0_1 C4: judge_v2 4, judge_v3b 4, judge_v4 2, judge_v8 4
- A0_1 C6: judge_v2 4, judge_v3b 4, judge_v4 2, judge_v8 4
- A0_2 C2: judge_v2 4, judge_v3b 4, judge_v4 2, judge_v8 4
- A1_1 C3: judge_v2 4, judge_v3b 4, judge_v4 2, judge_v8 4
- A1_2 C1: judge_v2 2, judge_v3b 4, judge_v4 3, judge_v8 4

## Lần chấm không hợp lệ (ngoài thang 0–4): 1
- judge_v3b A0_2 C8 resp_U_r3.json: 8
