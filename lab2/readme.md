# LAB 2：建立評估系統 - 測試集與指標設計

## 📌 學習目標
建立可量化的評估系統：格式合法率、工具名稱正確率、工具與參數完全相符率。

學完本 Lab 後，你將能夠：
- 設計 Function Calling 的測試案例
- 實作自動化評估指標
- 理解 Train/Test 分離的重要性
- 建立回歸測試的概念

---

## 📂 檔案結構

```
lab2/
├── readme.md          # 本說明文件
├── eval_cases.json    # 測試案例集（JSON 陣列格式）
└── eval.py            # 讀取測試案例、執行推論、計算指標、輸出報告

common/                # 共用模組
└── ...
```

---

## 🔧 環境準備

確保 vLLM 服務已啟動：
```bash
docker-compose up -d
```

---

## 📖 核心概念

### 為什麼需要評估系統？

在 Lab1 中，我們用「手動測試」驗證系統行為。但這有問題：
- 難以重複：每次改 prompt 都要手動測一遍
- 不客觀：人的判斷可能有偏差
- 無法量化：「感覺比較好」不是好的指標

**評估系統的價值**：
1. 自動化：每次改動都能快速驗證
2. 量化：用數字說話（準確率、成功率）
3. 回歸測試：確保改動沒有「破壞」原有功能

---

### 測試案例格式

`eval_cases.json`（標準 JSON 陣列，整個檔案是一個 list）：

```json
[
  {
    "id": "c1",
    "messages": [{"role": "user", "content": "幫我查訂單 A123456789 目前狀態"}],
    "expect": {"tool": "get_order_status", "arguments": {"order_id": "A123456789"}}
  },
  {
    "id": "c2",
    "messages": [{"role": "user", "content": "我要查物流 TWD12345678 到哪了"}],
    "expect": {"tool": "track_shipment", "arguments": {"tracking_no": "TWD12345678"}}
  },
  {
    "id": "c3",
    "messages": [{"role": "user", "content": "我要退款"}],
    "expect": {"should_ask_clarification": true}
  }
]
```

| 欄位 | 說明 |
|-----|------|
| `id` | 測試案例唯一識別碼 |
| `messages` | 輸入的對話歷史 |
| `expect.tool` | 預期應該呼叫的工具（null 表示不應呼叫） |
| `expect.arguments` | 預期的參數值 |
| `expect.should_ask_clarification` | 預期應該追問（可選） |

---

### 評估指標

| 指標 | 分母 | 通過條件 |
| --- | ---: | --- |
| 工具呼叫格式合法率 `valid_rate` | 20 | 回覆為單一 JSON 物件，類型為 `tool_call`，工具已定義，參數符合該工具的 JSON Schema。 |
| 工具名稱正確率 `tool_acc` | 20 | 呼叫的工具名稱與預期一致。參數填錯仍可單獨判斷工具選擇。 |
| 工具與參數完全相符率 `args_exact` | 19 | 呼叫格式合法、工具正確，且參數與標註完全相符。 |

另外 9 題需要追問，3 題未標註預期行為。程式列出這 12 題的原始回覆供人工檢視，不計入上述指標。

## 🚀 執行評估

```bash
python -m lab2.eval
```

結果印到終端機，包含未通過案例及待人工檢視的回覆。請確認服務端已載入要評估的模型。若只要測試計分邏輯，可離線執行 `python -m unittest lab2.test_eval -v`。

## 📊 測試案例類型

好的測試集應該涵蓋多種情況：

### 1. 正常呼叫（Happy Path）
```json
{"messages":[{"role":"user","content":"幫我查訂單 A123456789"}],"expect":{"tool":"get_order_status","arguments":{"order_id":"A123456789"}}}
```

### 2. 不需要呼叫工具
```json
{"messages":[{"role":"user","content":"你好，今天天氣如何？"}],"expect":{"tool":null}}
```

### 3. 需要追問
```json
{"messages":[{"role":"user","content":"我要退款"}],"expect":{"should_ask_clarification":true}}
```

---

## ✅ 練習任務

參考 `test_eval.py`，加入工具正確但參數值錯誤、資訊不足卻直接呼叫工具等案例，觀察各項指標及人工檢視清單。

## 🎯 設計要點

### Train/Test 分離

**重要原則**：測試集不能用於訓練！

```
              ┌─────────────────┐
              │   全部資料       │
              └────────┬────────┘
                       │
          ┌────────────┴────────────┐
          │                         │
    ┌─────▼─────┐            ┌─────▼─────┐
    │ 訓練集     │            │ 測試集     │
    │ (Lab3用)  │            │ (Lab2用)  │
    └───────────┘            └───────────┘
```

如果測試集被用於調整模型/prompt，評估結果就會「過擬合」，不能反映真實能力。

### 指標解讀

| 指標低 | 可能原因 |
|-------|---------|
| `valid_rate` 低 | Prompt 不夠明確、模型輸出不穩定 |
| `tool_acc` 低 | 工具 description 不夠清楚 |
| `args_exact` 低 | 參數 description 不夠明確、缺少範例 |

---

## ❓ 常見問題

**Q: 測試案例要多少才夠？**
A: 取決於工具數量和複雜度。建議：
- 每個工具至少 5-10 個正面案例
- 整體至少 30-50 個案例
- 涵蓋各種邊界情況

**Q: 如何處理「追問」的評估？**
A: 檢查標記為 `clarification` 的原始回覆，確認模型是否針對缺少的資訊追問，並避免過早呼叫工具。

---

## ⏭️ 下一步
完成本 Lab 後，前往 **Lab3** 學習如何建立 SFT 訓練資料。
