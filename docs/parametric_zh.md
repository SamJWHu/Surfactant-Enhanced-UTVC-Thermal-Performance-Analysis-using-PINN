# UTVC Studio 0.3.0 ｜ 跨設計熱響應研究

這是研究分支上的**離散物理約束降階網路**，版本 utvc-dpinn-0.1。使用 TensorFlow 訓練輸出層，使用 NumPy 或瀏覽器推論。它與 80 W、150 W 的連續座標 PINN 是兩套模型。下方評估均為簡化三維均質板，尚無實板或兩相 CFD 基準。不能依這個結果判定乾涸、晶片接面溫度或配方排名。

## Windows 11 試用

不需要 Python 即可在 Edge 或 Chrome 開啟 [工作台](../wordpress/utvc-studio/assets/studio.html) 的本機檔案。上方 A/B 用有限體積響應與早期 PINN 存檔。下方 C 可以獨立計算中間厚度與冷端熱導。下載 [可安裝的外掛](../wordpress/utvc-studio.zip) 後，依 [WordPress 操作說明](../wordpress/utvc-studio/README_zhTW.md) 在測試站以短代碼 [utvc_studio] 驗收。

若要執行 Python，完整解壓到較短的路徑，例如 C:\UTVC。使用 Python 3.12 x64，在包含 utvc 資料夾的位置開 PowerShell。

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m utvc.parametric predict --h 1.4 --ua 3.30 --cpu 30 --gpu 50 --air 25 --out runs/C
~~~

示例在 60 秒的 CPU 與 GPU 接觸面均溫應約為 57.75、60.99°C。比對 runs/C/prediction.csv 與 examples/parametric/C/prediction.csv。兩個方向的表面熱收支都要讀。三維溫場在 field.npz，陣列 T_C 順序為時間、x、y、z。對流輸入採兩端合計 UA，單位 W/K。

重新訓練會先建立約 82 MB 的數值資料快取。以下用獨立的輸出路徑，不修改附帶的例子。只在相同程式版本、格點和物性下重用快取。如有更動，請用新的 --cache 路徑。新的參數化權重用 --weights 選取，預設仍讀取 examples 下的隨附權重。

~~~powershell
$env:OPENBLAS_NUM_THREADS="1"
$env:OMP_NUM_THREADS="1"
$env:MKL_NUM_THREADS="1"
.\.venv\Scripts\python.exe -m utvc.parametric train --out runs/parametric
.\.venv\Scripts\python.exe -m utvc.interpolation_check --out runs/parametric
.\.venv\Scripts\python.exe -m utvc.parametric predict --weights runs/parametric/weights.npz --h 1.4 --ua 3.30 --out runs/newC
.\.venv\Scripts\python.exe -m utvc.parametric_benchmark --weights runs/parametric/weights.npz --out runs/benchmark
.\.venv\Scripts\python.exe -m utvc.parametric_web runs/moments.json --weights runs/parametric/weights.npz
~~~

訓練與評估的完整數字在 [report.json](../examples/parametric/report.json)、[holdout.csv](../examples/parametric/holdout.csv)、[cubic.json](../examples/parametric/cubic.json)、[refinement.csv](../examples/parametric/refinement.csv) 及 [timings.json](../examples/parametric/timings.json)。匯出 moments.json 只供重新建置時使用，不會直接改寫已安裝網站。用 [打包指令](../wordpress/README.md) 更新瀏覽器投影與內容安全政策雜湊。

## 物理與數值方法

- 64 × 24 mm，CPU 20 × 10 mm、GPU 10 × 10 mm。填充率 0.50，純水示範值。kxy=3000、kz=80 W/(m·K)，體積熱容量隨厚度變動。兩側 h=UA/(2WH)，y 面絕熱，裸露 z 面 h=10 W/(m²·K)，兩個底面足跡給定功率除以接觸面積。初溫為進氣溫度。
- 32 × 16 × 5 有限體積（FV），後向 Euler，Δt=0.25 s。每種設計求兩個 1 W 階躍響應，關閉的另一個熱源保持接觸區。將兩顆晶片的溫升分別乘上功率再相加，進氣溫度平移。只對線性定物性、均勻初溫、相同熱源分布及規定時刻有效。
- [設計表](../examples/parametric/designs.csv) 將 H 和 UA 整組切分。60 組 6 × 10 規則格訓練，40 組 Latin hypercube 分成 20 組調參和 20 組留出測試。每組取 30+50、35+115、20+90、25+40 W。80 案留出只對應 20 個獨立幾何與冷端設計，四個功率組合從兩個基底線性生成，並非 80 個實驗。另測 100 案直接逐案求解。
- 只由訓練組對雙熱源整段響應做 POD（奇異值分解取 14 個基底）。輸出為 1、5、10、30、60 秒各自與前一時間步成對的三維場。輸入為正規化 H、UA、倒數、常數及 27 個固定的隨機 tanh 特徵。隱藏層固定，僅訓練輸出投影矩陣。沒有訓練跨任意時間、熱源位置或材料的能力。
- 線性求解目標由訓練投影係數的平方誤差，以及 96 個額外參數點上每一網格與全域的熱收支組成。局部殘差 r = ρc V (Tⁿ−Tⁿ⁻¹)/Δt + ΣQ_out − Q_source。通量使用面熱導和半格厚度熱阻，能量項以 1 W 為基準。每個時刻取 Σr² + (Σr)²，求平均後乘物理權重。只在五個時間步對上施加離散殘差，未逐步約束中間所有時刻。資料項及有限體積解皆來自同一模型。
- TensorFlow float64 解含微小正則項的正規方程。權重候選 0.01、0.1、1.0，依調參組壁溫 P95 選 1.0，0 作消融。獨立的後續三次樣條檢查未用來重新選權重。瀏覽器以相同權重和溫場基底的線性投影計算壁溫及熱流，完整空間場保留在 Python。
- 額定範圍 H=1.2–2.0 mm、UA=2.592–4.320 W/K、CPU=15–35 W、GPU=30–115 W、進氣 20–35°C。超界、缺值、無窮大不提供結果。幾何和材料以外的廣泛推廣能力未驗證。

## 研究結果與失效風險

每案先求兩晶片 × 五時刻的最大面均溫絕對誤差，再對留出 80 案取百分位。局部不平衡取各網格殘差絕對值總和除以輸入功率。全域指定邊界收支用熱輸入、對流與蓄熱。另以六個面的前三個網格中心對壁面梯度做二階單側差分後加總。它有離散誤差，不能和原 PINN 的自動微分混作同一度量。

|方法|壁溫 P95 (K)|最差壁溫 (K)|最差局部殘差 L1 / 輸入 (%)|
|---|---:|---:|---:|
|雙線性插值|0.088011|0.118310|0.949924|
|三次樣條插值|0.001287|0.002252|0.024554|
|同結構，僅資料訓練|0.000517|0.000706|0.005609|
|物理約束網路|0.000430|0.000622|0.038424|

新網路在壁溫指標表現最佳，但局部收支落後於僅資料與三次樣條。最差指定邊界全域偏差 0.002843%，單側梯度 0.118175%，參考 FV 的單側梯度偏差也達 0.117977%。四組另以 64 × 32 × 10、0.125 s 計算，最大網路與細網格壁溫差升至 0.43856 K。表格的微小數字只代表同網格重建。下一輪優先改善離散誤差、局部熱量及標定，而非再追逐同網格小數位數。

100 個新輸入含不同功率和進氣，暖機 10 案後交替測量，關閉結果快取。相同五個三維場及熱收支後處理。Linux CPU 上逐案 FV 共 8.364 秒、模型已載入的推論共 0.190 秒，約 44.0 倍。每案 p50／p90 約 72.28／88.25 ms 和 1.23／1.83 ms。此比較含 FV 每案重新建矩陣，不含網路、網頁、寫檔或載入，也未對照重用分解的 FV。完整 100 組數值資料製作 14.90 秒，擬合含匯入 TensorFlow 3.47 秒，不能視為一次查詢的收益。未使用 Fluent 或 Flotherm 授權作對照。

建議下一輪保留以不同板件、不同裝夾獨立量測的水基準。先量左右冷端 UA、功率、外壁測點及不確定度，確認模型能正確排序，再轉入配方差異、動態接觸角、毛細回流與乾涸門檻的研究。實驗前不得由這些數值推導任何添加劑優勢。
