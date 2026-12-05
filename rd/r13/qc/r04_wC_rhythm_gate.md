# Rhythm gate v3 — cut-free segment correlation

- root `r14\windows\wC`；fps 24；切點偵測＝ffmpeg scene score 逐幀，門檻 0.25（局部極大、±2 幀內取最大、相鄰 6 幀內合併）；敏感度門檻 0.20/0.25/0.30 見 JSON（灰階直方圖偵測器對此紅暗素材失效：最大值僅 0.34 < 0.45 門檻）
- 只保留 ≥15 幀（0.62s）的子段；段內能量先去線性趨勢再算 Pearson；跨窗 r 以「子段長度加權」平均
- 切點響應：切點前後各 6 幀的能量差（兩條包絡都先整窗 z-score）

| 窗 | cuts | 子段數 | 最長子段 | 全窗 r gen/clip | cut-free r gen/clip | cut-free r gen/guide | cut-free r guide/clip | cut-free 不去趨勢 gen/clip | null z (gen/clip) | 比值 | 絕對 r | 角能量 r gen/clip | 切點響應 r | 切點同號比例 | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| w501 | 1 | 2 | 97f (4.04s) | 0.2023 | **0.0545** | **0.2852** | 0.255 | 0.0245 | 0.06 (null 0.0435±0.192) | 0.214 | FAIL | None | None | 1.0 | FAIL |

批次：PASS 0 / FAIL 1 / INCONCLUSIVE 0

## 判讀規則

- **R1** cut-free `gen→clip` ÷ cut-free `guide→clip` ≥ 0.8：渲染端沒有把拿到的節奏衰減掉
- **R2** cut-free `gen↔guide` ≥ 0.5：渲染端確實跟住它的條件
- 輔助：cut-free `gen→clip` ≥ 0.5（絕對值；上游 guide↔clip 若低於此數，這個數不可達）
- 切點響應 r：每個切點前後 6 幀的能量跳變，gen 與 clip 的跳變是否同向、幅度是否接近；r 高＝渲染也跟著原片在切點處換力道，sign_match 高＝至少方向一致

### w501 子段明細

| frames | t (s) | n | r gen/clip | r gen/guide |
|---|---|---|---|---|
| 0–26 | 0.0–1.125 | 27 | 0.4719 | 0.5807 |
| 27–123 | 1.125–5.167 | 97 | -0.0617 | 0.203 |
