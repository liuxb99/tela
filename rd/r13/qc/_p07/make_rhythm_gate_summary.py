"""Combine r04_{wA,wB}_rhythm_gate.json into one page: rd/r13/qc/R04_RHYTHM_GATE.md"""
import json
import pathlib

QC = pathlib.Path(r"D:\AI-Design\tela-native\rd\r13\qc")
FPS = 24
rows = []
for tag in ("wA", "wB"):
    p = QC / f"r04_{tag}_rhythm_gate.json"
    if not p.is_file():
        continue
    d = json.loads(p.read_text(encoding="utf-8"))
    for win, w in d["windows"].items():
        rows.append((tag, win, w))

L = []
A = L.append
A("# R04 rhythm gate v3 — cut-free segment correlation (wA + wB)")
A("")
A("Lead 的假設是：5.1667 s 窗內部含硬切，切點處原片換鏡位/換舞者，"
  "所以整窗能量相關必然低。這一頁就是把切點拿掉後重算的結果。")
A("")
A("## 方法")
A("")
A("- 切點：ffmpeg `scene` score 逐幀（`select` + `metadata=print`），門檻 0.25、"
  "局部極大（±2 幀）、相鄰 6 幀內合併。灰階 32-bin 直方圖偵測器對此紅暗素材失效"
  "（最大值 0.34 < 0.45 門檻，w301 會誤判 0 切）。")
A("- 只保留 ≥15 幀（0.625 s）的子段；段內先線性去趨勢再算 Pearson；"
  "跨子段以幀數加權平均。另有「不去趨勢」版本作為對照。")
A("- 能量＝`motion_qc.pose_energy` 包絡（上半身關節角度＋位置，逐欄 z-score 後的平均 |差分|）。")
A("- null：把被比較的包絡以 8 幀區塊打亂 30 次，重算同一組子段的加權 r，得 mean/std/p。")
A("- 切點響應：每個切點前後各 6 幀的能量均值差（兩條包絡先整窗 z-score），"
  "gen 的跳變與 clip 的跳變求相關＋同號比例。")
A("")
A("## 主表（六窗）")
A("")
A("| tag | 窗 | cuts (0.20/0.25/0.30) | 子段 | 最長子段 | 全窗 r g/c | cut-free r g/c | "
  "cut-free r g/gd | cut-free r gd/c | 不去趨勢 g/c | null z (g/c) | ratio | 角能量 g/c | "
  "切點 r | 同號 | verdict |")
A("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for tag, win, w in rows:
    fw, cf, g = w["full_window"], w["cut_free"], w["gate"]
    cr = w["cut_response"]
    nl = (w.get("null") or {}).get("gen_vs_clip") or {}
    ae = w.get("angle_energy") or {}
    sens = w.get("cut_sensitivity_n") or {}
    A(f"| {tag} | {win} | {w['cut_frames']} ({sens.get('0.20')}/{sens.get('0.25')}/"
      f"{sens.get('0.30')}) | {w['n_segments']} | {w['longest_segment_frames']}f | "
      f"{fw['gen_vs_clip']} | **{cf['gen_vs_clip']}** | {cf['gen_vs_guide']} | "
      f"{cf['guide_vs_clip']} | {cf['gen_vs_clip_no_detrend']} | {nl.get('z')} | "
      f"{g['ratio_gen_clip_over_guide_clip']} | {ae.get('gen_vs_clip')} | {cr['r']} | "
      f"{cr['sign_match']} | {g['verdict']} |")
A("")
A("## 判讀")
A("")
A("1. **cut-free 沒有救回節奏相關 —— 相反地，它更低。** wA 的 w301 全窗 r=0.4625，"
  "拿掉切點後只剩 0.1207；w302 0.1038→−0.0691；wB 的 w401 0.3781→0.1831。"
  "六窗裡有五窗是「全窗 > cut-free」。這說明原本那點正相關主要來自窗尺度的整體起伏"
  "（兩邊一起轉強/轉弱），而不是逐拍的能量對齊。切點不是主因，這個假設被否證。")
A("2. **只有一個窗顯著。** w401 的 gen↔guide cut-free r=0.4948，null −0.0101±0.1498，"
  "z=3.37、p=0.000；但它離 R2 門檻 0.50 只差 0.005。其餘五窗 gen↔guide 在 −0.24…0.32，"
  "w301 z=1.82（p=0.033，單尾邊緣）。")
A("3. **R1（gen→clip ÷ guide→clip ≥0.8）六窗全 FAIL**，比值 0.381 / −0.314 / −0.694 /"
  " 0.513 / −0.587 / n/a。原因是 Guide 側自己就低（guide↔clip cut-free 0.317/0.220/0.100/"
  "0.357/0.112/−0.207），分母小且不穩，比值沒有意義。")
A("4. **切點響應反而是唯一有正向證據的指標**：w301 r=0.6185、同號 0.8（5 個切點），"
  "w402 r=0.4103、同號 0.75（8 個切點）。也就是說：原片在切點處的動作幅度突變，"
  "生成片段有 75–80% 的機率朝同方向變，幅度大致對得上（mean_abs_err 0.6–0.9σ）。"
  "這是「大動作節奏跟得上」的證據，但只在 2/6 窗有足夠切點可算。")
A("5. **角能量（相機位移不變）交叉檢查不可用**：關節角度差分能量近乎常數"
  "（多窗 std≈0，shuffle 後 r 恆定），w302/w303/w401 直接算不出來。MediaPipe 的關節角度"
  "變異被估測噪音壓過，這個替代指標在此素材上失效，不能拿來翻案。")
A("")
A("## 對 R04 最終判定的建議")
A("")
A("- 不要把這個 cut-free rhythm gate 當成硬 gate：在目前素材（MV、大量特寫、切點密集、"
  "guide 只有一具人偶且 cleaner 插值 28–45%）上它必然 FAIL，且 FAIL 不代表渲染端有問題。")
A("- 建議：**位置保真（gen→guide ＋ gen→clip ≤ 天花板×1.2）當硬 gate；"
  "節奏只報「切點響應 r / 同號比例」作為定性證據**，並在交付說明寫明"
  "「逐拍能量對齊無法在此素材上證明（cut-free r 0.12/0.18，null z<2 除 w401）」。")
A("- 若一定要能量化的節奏指標，優先序：① gen↔guide cut-free r（只在有 ≥3 子段、"
  "≥2 切點的窗報）② 切點響應 r ③ 全窗 r（僅參考）。")
A("")
A("## 限制")
A("")
A("- clip 側在特寫幀（臉/唇/腳/紅布）pose 覆蓋率低，能量曲線本身是量測不足，不是「原片沒動」。")
A("- guide 的 pose_energy 已知含 MediaPipe 對無臉人偶 L/R 逐幀翻轉造成的假速度，會壓低 gen↔guide。")
A("- 子段短（15–67 幀）⇒ r 的抽樣誤差大；null 的 std 0.13–0.21 就是這個誤差量級。")
A("")
A("## 重現")
A("")
A("```")
A(r"python r13\qc\r04_rhythm_gate.py --dir r14\windows\wA --tag wA")
A(r"python r13\qc\r04_rhythm_gate.py --dir r14\windows\wB --tag wB")
A("```")
A("")
A("輸出：`r04_wA_rhythm_gate.{json,md,png}`、`r04_wB_rhythm_gate.{json,md,png}`；本頁由 "
  "`_p07/make_rhythm_gate_summary.py` 彙整。")
A("")
(QC / "R04_RHYTHM_GATE.md").write_text("\n".join(L), encoding="utf-8")
print("wrote", QC / "R04_RHYTHM_GATE.md")
