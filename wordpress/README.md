# UTVC Studio 0.3.0

[外掛安裝與回復](utvc-studio/README_zhTW.md) · [模型研究與重現](../docs/parametric_zh.md)

安裝 utvc-studio.zip，測試頁使用 `[utvc_studio]`。只裝此外掛即可使用 A/B 及獨立研究案 C。所有靜態權重投影與試算內容可由訪客下載，請勿加入私有客戶資料。

本版用 WordPress 7.2 Playground、PHP 8.2 及 8.4 執行本機安裝及啟用。檢查 A/B 四組案例、五個時間點、JSON、CSV、空白／無效範圍、C 即時推論、兩個獨立嵌入、六種視窗寬度、離線單頁 A4 輸出，以及沒有短代碼的頁面不載入本工作台。Windows 及實際主機、快取和 CDN 尚待驗收。

於專案根目錄使用下列命令，會在 runs 另建外掛，不會部署網站。匯出的權重投影必須與模型結構及固定物性完全相符。變更訓練資料、幾何或物性時應同步更新腳本的熱參數和測試預期值，以及介面內的版本、模型摘要與驗證結果。

~~~powershell
.\.venv\Scripts\python.exe -m utvc.parametric_web runs/moments.json
.\.venv\Scripts\python.exe wordpress/package.py --moments runs/moments.json --out runs/utvc-studio.zip
~~~
