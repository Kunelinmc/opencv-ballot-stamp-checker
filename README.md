# 選票圈選與印章位置辨識

這個 Windows 桌面原型用 OpenCV 在彩色影像中找出印跡。選票模式會比對台灣公職單選票的圈選章圖樣，標示候選人欄位、疑似私章及需要複核的印跡。一般表單模式可檢查紅色章印是否超出指定矩形。

## 在本機執行

本機測試環境為 Windows、Python 3.12、OpenCV 4.9.0、NumPy 1.26.0 及 Pillow 10.0.1。視窗使用 Python 的 Tkinter，姓名私章範例使用 Windows 微軟正黑體。

在專案根目錄執行下列 PowerShell 指令。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe ballot_window.py
```

一般表單模式的入口是 `stamp_checker.py`。若已把相依套件安裝在 Windows Python Launcher 預設的 Python 3，也可以直接雙擊 `選票圈選辨識.cmd` 或 `開始檢查.cmd`。

## 判讀選票

1. 從「測試情境」切換單印、複選、跨欄、反印、空白或私章等範例。
2. 按「開啟影像」載入自己的票樣，核對自動偵測的欄位邊界。可拖曳補畫候選人的完整欄位。
3. 按「填名單」依欄位順序輸入號次或姓名，然後按「確認欄位並判讀」。
4. 點「逐枚章型比對」清單可定位個別印跡。若要排除原有印刷圖樣，可用「比對空白票樣」載入同版、同尺寸且已對齊的空白影像。

「官方圈選章圖樣相符」只描述影像外觀。實體工具來源與正式票效仍須由選務人員核實。規則依據可參閱[中選會認定圖例](https://info.cec.gov.tw/vote2026/static/file/fb2c5ff658f6446b84b6b9479dd69da3.pdf)及[《公職人員選舉罷免法》第 64 條](https://law.moj.gov.tw/LawClass/LawSingle.aspx?flno=64&pcode=D0020010)。

## 修改與測試

選票印跡偵測、章型比對與票別判讀集中在 `ballot.py`。選票操作介面與模擬情境在 `ballot_window.py`，一般表單檢查與共用影像操作在 `stamp_checker.py`。

```powershell
.\.venv\Scripts\python.exe -m unittest discover -v
```
