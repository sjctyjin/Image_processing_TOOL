# 診斷版使用方式（2026.09.09-diagnostics.1）

請執行 diagnostic_release 內的 image_processing_review_ui.exe。
視窗標題會顯示「診斷版」與版本號，避免誤開舊 EXE。
原有工作區格式相容，不需重新標註。

## 取得日誌
工具列「開啟日誌」可直接開啟資料夾：
%LOCALAPPDATA%\CR20ImageReview\logs
一般是 C:\Users\你的帳號\AppData\Local\CR20ImageReview\logs。
若該位置無寫入權限，改存 %TEMP%\CR20ImageReview\logs。

每次啟動產生一組檔案：
- review_日期_時間_PID.log：操作、檔案路徑、圖片尺寸、BEGIN / END、elapsed_ms 和錯誤。
- review_日期_時間_PID_stacks.log：介面心跳停頓時的執行緒堆疊。

若再卡住，等約 10–15 秒讓堆疊寫入；即使必須用工作管理員結束程式，log 仍留在磁碟。
請提供同次啟動的上述兩個檔案，以及當時進行的操作。
不需要等程式成功恢復才能取得 log；可從檔案總管直接進入該目錄。

## 讀法
- BEGIN 與 END 使用同一個 op 編號配對，elapsed_ms 是該階段耗時。
- UI_STALL：主 UI 心跳超過約 5 秒未更新。不是直接判定死鎖，需配合堆疊。
- 約 10 秒未更新時，另有原生逾時計時器輸出堆疊，避免僅靠 UI 自己寫 log。
- UI_RECOVERED：主 UI 已恢復心跳。
- dialog.*：正在開啟或等待選檔對話框；等待人員選擇不一定是程式故障。
- preview.apply_processing / image.read：處理影像或讀圖。
- snapshot.hash / image.encode_write / json.atomic_write：快照雜湊、PNG 編碼與寫入、JSON 保存。
- preview.resize / preview.photo_encode / preview.canvas_draw：縮放、Tk 預覽編碼和畫面繪製。
- ui.refresh_list、LIST_REFRESH：清單狀態更新。

日誌不記錄圖片像素，但會含來源檔名和本機路徑。
主日誌輪替上限為每份 5 MB、3 份備份；啟動時保留最近約 80 個日誌檔案。

## 同時修正
原版每次工作區 / 標註儲存都刪除並重建全部清單；新版只更新變動列的顏色，不重建清單。
同一列的選取事件不再重載图片；已處理像素快取供縮放使用。
已標註列改以綠色顯示，右側標註分頁仍顯示框數。
以上不是宣稱所有無回應都已排除；大圖處理、磁碟寫入等仍可由 log 追查。
