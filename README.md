# 淡江大學 AI 模型壓縮工具箱（tku_ai_compression_toolbox）

國科會專題研究計畫「基於量化、剪枝與架構搜索之 AI 模型壓縮技術研究」（計畫編號：NSTC 114-2221-E-032-036；執行機構：淡江大學人工智慧學系）工作項目
**Y1Imp／Y2Imp** 之實作成果：將本計畫七篇論文已驗證、真實執行過之核心演算法，整合為
一個可直接 `import` 的 Python 套件，而非分散於七個獨立主題目錄的研究腳本中。

完整研究成果（含每個方法對應的實驗結果、統計檢定與分析）請見本計畫完整成果報告第五章；本文件僅說明工具箱本身的使用方式與範圍。

## 重要原則：忠實移植，而非重新實作

每個子模組都是對應主題**真正執行過、產出論文數字**的程式碼之逐行移植，而非從零重寫。
這點很關鍵：本專案至少四個主題（4、5、6、7）的 `experiments/code/` 目錄中，同時存在
「真正執行過的完整腳本」（如 `full_matrix_v2.py`、`full_run_v3_flops_matched.py`）與
「從未執行過的設計骨架」（如 `unified_sensitivity.py`、`lora_pruning_mask.py`，每個函式
內容皆為 `raise NotImplementedError`）。本工具箱**只**移植前者；每個子模組的檔頭 docstring
皆明確記錄其真正的來源檔案，以及若該主題存在對應骨架檔案，明確排除為何不採用。

## 模組總覽

| # | 模組 | 對應工作項目 | 對應論文 | 目標期刊 | 依賴 |
|---|---|---|---|---|---|
| 1 | `hr_mpq` | Y1S1/Y1S2 | 邊緣裝置硬體可實現之混合精度量化技術 | IEEE TC | 純 Python |
| 2 | `nas_budget_diagnostic` | Y1S3 | 演化式邊緣硬體感知神經架構搜索中訓練雜訊之量化與所需規模校準方法論 | IEEE TEVC | NumPy + SciPy |
| 3 | `energy_estimator` | Y1S4 | 基於有限校準錨點的壓縮技術能耗估計方法論 | IEEE TSUSC | 純 Python |
| 4 | `joint_prune_quant` | Y2S1 | 統一權重敏感度準則之聯合剪枝—量化 LLM 壓縮 | IEEE TNNLS | PyTorch |
| 5 | `federated_adapter_compression` | Y2S2 | Adapter 更新量化 vs. 稀疏化之聯邦 LoRA 通訊壓縮比較 | IEEE IoT-J | NumPy（`dirichlet_label_split`）+ PyTorch（其餘） |
| 6 | `modality_aware_quant` | Y2S3 | MBQ 式模態感知量化之邊緣硬體可實現性驗證 | IEEE TC | 純 Python（`harm`/`search_min_size`）+ PyTorch（其餘） |
| 7 | `single_loop_kd_prune` | Y2S4 | 單迴圈剪枝感知蒸餾與參數高效恢復 | IEEE TAI | 純 Python（`reg_weight_at`）+ PyTorch（其餘） |

模組 1、2、3 完全不需要 `torch`，可在任何 Python 3.10+ 環境（僅需 NumPy／SciPy）下直接
`import` 與執行；模組 4–7 的張量層級函式（如 `wanda_score`、`rank_truncate`、
`MaskedFFN`）需要 `torch`，但**不需要**下載真實 LLM 權重——皆以任意形狀相符的
`torch.nn.Module`（可為極小的合成測試模型）驗證，數秒內即可在 CPU 上完成。

## 安裝

本工具箱採標準 `src/` layout 之 pip 可安裝套件（`pyproject.toml`），提供三種安裝方式：

```bash
cd tku_ai_compression_toolbox

# 基礎安裝（僅主題一、二、三所需之 numpy/scipy；主機任何環境皆可執行，不拉取 torch）
pip install -e .

# 含 torch（可執行主題四至七之張量層級函式）
pip install -e ".[torch]"

# 完整安裝（含 transformers/peft，對齊 model-compression-exp 容器環境）
pip install -e ".[full]"

# 開發／測試安裝（含 pytest）
pip install -e ".[dev]"
```

若主機 Python 環境為 externally-managed（PEP 668，`pip install` 直接報錯），建議先建立
虛擬環境（`python3 -m venv .venv && source .venv/bin/activate`）再安裝，勿使用
`--break-system-packages` 污染系統 Python。`model-compression-exp` 容器內已內建
torch/transformers/peft，安裝時可加 `--no-deps` 避免重複下載。

## 使用範例

```python
import tku_ai_compression_toolbox as act

# 範例：Topic 1 HR-MPQ，於邊緣硬體成本預估下做離散位元寬分配
layer = act.hr_mpq.LayerDescriptor(name="l0", in_features=1024, out_features=1024, num_params=1024*1024)
oracle = act.hr_mpq.CalibratedJetsonSimulator(device="agx_orin")
result = act.hr_mpq.allocate_bits_dp_calibrated(
    [layer], loss_table={"l0": {4: 5.0, 8: 1.0, 16: 0.0}}, oracle=oracle, accuracy_loss_budget=1.5,
)
print(result.bitwidth_per_layer, result.total_latency_ms)
```

`act.TOPICS` 提供七個主題的結構化中繼資料（模組名稱、工作項目、論文標題、目標期刊、
是否需要 torch），可用於程式化列舉或建立客製化 pipeline。

## 測試

測試套件已改用標準 `pytest`（見 `pyproject.toml` 之 `[tool.pytest.ini_options]`）。每個
子模組皆有對應的真實可執行測試（非僅 import 檢查），另有 `tests/test_integration_smoke.py`
驗證多個主題模組可組合使用於同一物件（例如同一個 `torch.nn.Module` 同時套用 Topic 4 之
聯合剪枝—量化與 Topic 7 之反向 KLD 蒸餾）。需要 `torch` 的測試以 `@pytest.mark.torch`
標記，並在模組層級以 `pytest.importorskip("torch")` 保護，因此**同一份測試套件**在主機
（無 torch）與容器（有 torch）皆可直接執行，無需手動分派：

```bash
# 主機（無 torch）：純 Python/NumPy/SciPy 測試通過，torch 測試自動 SKIPPED
pytest -v

# model-compression-exp 容器（有 torch）：全部測試實際執行並通過
docker exec -w /workspace/model-compression/tku_ai_compression_toolbox model-compression-exp \
    python3 -m pytest -v

# 僅執行/排除 torch 測試
pytest -m torch       # 只跑需要 torch 的測試
pytest -m "not torch" # 只跑不需要 torch 的測試
```

截至本文件撰寫時，全部 28 個測試案例（分布於 8 個測試檔案，含 1 個跨主題整合測試）皆已
確認：主機端 pytest 執行 21 通過／5 個體 SKIPPED（因 torch 不可用而優雅跳過，非失敗）／
另 1 個檔案於收集階段整體 SKIPPED；於 `model-compression-exp` 容器
（`nvcr.io/nvidia/pytorch:25.11-py3`）內執行則全數 28 個測試皆 PASSED，詳見本計畫成果報告工具箱測試紀錄。

## 範圍與已知限制（誠信揭露）

- 本工具箱移植的是七篇論文**核心演算法**（產出論文量化結果的部分），不包含各主題完整
  的端到端訓練/評估腳本（如完整資料集下載、多種子重複實驗迴圈、統計檢定彙整）——這些
  仍保留在各主題自己的 `experiments/code/` 目錄中，作為研究過程的權威記錄，工具箱不重複
  維護第二份副本以避免兩處邏輯漂移。
- 邊緣硬體延遲／能耗數字（`hr_mpq`、`energy_estimator`）沿用各主題論文既有之誠實保真度
  標籤（CALIBRATED／ESTIMATED／ASSUMED）；本計畫執行環境未配置實體 Jetson 裝置，這些
  數字絕大多數屬 ESTIMATED／ASSUMED 分級，非真實硬體量測，使用時請勿去除或忽略保真度
  標籤。
- `federated_adapter_compression`、`modality_aware_quant`、`single_loop_kd_prune` 三個
  模組中，需要真實下游任務（VQA、LAMBADA 等）或真實聯邦資料切分的部分，仍需搭配各主題
  自己腳本中的資料載入邏輯——工具箱提供的是可重用的演算法核心，資料管線需視實際應用
  情境另行接上。
