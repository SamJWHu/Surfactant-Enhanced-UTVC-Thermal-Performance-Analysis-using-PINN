# UTVC Studio 0.3.0

[外掛安裝與回復](utvc-studio/README_zhTW.md) · [模型研究與重現](../docs/parametric_zh.md)

安裝 utvc-studio.zip，測試頁使用 `[utvc_studio]`。只裝此外掛即可使用 A/B 及獨立研究案 C。所有靜態權重投影與試算內容可由訪客下載，請勿加入私有客戶資料。

本版用 WordPress 7.2 Playground、PHP 8.2 及 8.4 執行本機安裝及啟用。檢查 A/B 四組案例、五個時間點、JSON、CSV、空白／無效範圍、C 即時推論、兩個獨立嵌入、六種視窗寬度、離線單頁 A4 輸出，以及沒有短代碼的頁面不載入本工作台。Windows 及實際主機、快取和 CDN 尚待驗收。

使用已安裝相依套件的 Python 3.12 環境，於專案根目錄執行下列命令，會在 runs 另建外掛，不會部署網站。匯出的權重投影必須與模型結構及固定物性完全相符。變更訓練資料、幾何或物性時應同步更新腳本的熱參數和測試預期值，以及介面內的版本、模型摘要與驗證結果。

~~~powershell
.\.venv\Scripts\python.exe -m utvc.parametric_web runs/moments.json
if ($LASTEXITCODE) { throw "Projection export failed" }
.\.venv\Scripts\python.exe wordpress/package.py --moments runs/moments.json --out runs/utvc-studio.zip
if ($LASTEXITCODE) { throw "Plugin build failed" }
~~~

兩步都會自行建立缺少的父目錄，無需預先建立 runs、執行訓練或回放。先確認匯出成功，再使用同一次的投影。打包器通過 ZIP 內容的 CRC 檢查後才替換輸出。既有目錄可重複使用，錯誤時不要將先前留下的 ZIP 當成新產物。

在相同環境中可單獨執行外掛回歸。測試在獨立暫存目錄涵蓋含空格與中文的巢狀路徑、重建、四個成員、腳本雜湊、替換投影及失敗保護。不同系統的壓縮時間戳與文字換行可能不同。

~~~powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_wordpress.py -v
~~~
