# Qwen-Image ANE

在 Apple Neural Engine 上直接執行 [Qwen-Image-2.1-Turbo](https://huggingface.co/unsloth/Qwen-Image-2.1-Turbo-GGUF)（unsloth Q4_K_M GGUF）文字生成圖片：Qwen3-VL-8B text encoder、7B DiT（8 steps）、VAE decoder 全部跑在 ANE 上，不用 GPU、不用 CoreML。
做法沿用 [komorebi-ios](https://github.com/AyaSakura-comp/komorebi-ios) 的 Gemma 直接 ANE 引擎，源自 [maderix/ANE](https://github.com/maderix/ANE)：用私有 `AppleNeuralEngine.framework` 在記憶體中編譯 MIL，再以 IOSurface 執行。

> 使用私有 API，不能上 App Store；僅供個人裝置使用。

## Prompt 擴寫（Gemma 4 E2B，ANE）
短 prompt 先交給 Gemma 4 E2B（引擎取自 komorebi-ios，同樣直接跑在 ANE 上），依 Qwen-Image 官方的 prompt 改寫指令（`prompt_utils.py` 的 polish_prompt，加上二次元角色描寫規則）補齊人物、服裝、表情、場景、光線與構圖，再交給生圖模型。iPhone 上擴寫約 6 秒；第一次要在手機上編譯約 100 秒，之後 2 秒載入。App 裡可開關，CLI 用 `qimg --enhance`。例如「兔娘在海邊」不擴寫時會畫成一隻動物，擴寫後才是二次元兔耳少女。

## 結構

| 路徑 | 內容 |
|---|---|
| `Sources/ANERuntime` | `ane_rt.m`：編譯、載入、執行 MIL 程式；依 layout 配置 IOSurface；共用 surface pool；依 hash 載入已編譯程式。`qa_bridge`：給 Python ctypes 用的 C API |
| `Sources/QwenImageCore` | Swift 引擎：Qwen2 BPE tokenizer、Q4_K embedding、text encoder、DiT（block streaming + prefetch）、tiled VAE、Prepare（預編譯） |
| `Sources/qimg` | macOS CLI |
| `App/` | iOS app（SwiftUI，XcodeGen：`project.yml`） |
| `Tools/qimg` | Python：GGUF fp32 參考實作 `ref.py`、轉換器 `convert_{te,dit,vae}.py`、GPTQ-LUT 量化、ANE pipeline `run_ane.py` |
| `testdata/` | 測試 prompt（1080p 3:2 兔娘）與結果預覽 |

### ANE 程式切法
- **Text encoder**：每層一個程式，處理 256 token。固定的 system prompt（14 token）的 K/V 由 Mac 以 fp32 預先算好，直接寫進程式當常數。token 0 的 attention-sink 啟動值高達 13,000，所以這部分不在 ANE 上算。
- **DiT**：每個 block 一個程式，含兩個 procedure：`p0_qkv` 與 `p1_post`（out-proj + SwiGLU），以 128-token chunk 處理。attention 是另外的無權重程式，所有 block 共用；圖片部分依實際長度（text + image）在執行時編譯（約 0.2 s）。text prefix 只算一次，它的 K/V 每個 step 重複使用。
- **VAE**：每個 up-block 一個程式，以 512 px tile 解碼；1080p 為 12 個 tile，邊界做線性羽化融合。
- **權重**：LUT palette（`constexpr_lut_to_dense`，每 8 行一個調色盤）。LUT8 品質接近原始權重；手機版用 GPTQ-LUT4（依校準資料做誤差補償）。

## 數據（M4 Mac mini 16 GB，4-bit 手機包，兔娘 prompt，seed 42）

| 720p (1088×720) | 每步 | 全程 |
|---|---|---|
| stable-diffusion.cpp，Metal GPU（同一份 Q4_K_M GGUF） | 26 s | 263 s |
| ANE，最初版本 | 9.3 s | 90 s |
| ANE，最佳化後（純 ANE） | 5.3 s | 51 s |
| ANE + GPU attention（預設） | 3.6 s | 39 s |

**iPhone 14 Pro Max（A16），720p，app 串流模式：** 純 ANE 每步 8.3–11.6 s，全程 87 s；ANE + GPU（`--gpu`，冷機開始）每步 6.0–10.1 s，全程 73 s。熱機後 GPU 版降到每步 12–14 s（全程 115 s），所以 app 預設純 ANE。1080p（1632×1088）純 ANE：全程 363 s（每步 35–47 s，開始時已偏熱）。和 M4 的圖 PSNR 41.8 dB。

1080p（1632×1088）：純 ANE 22 s/step，ANE + GPU 18.3 s/step（受記憶體頻寬限制）。

### 10 個瓶頸實驗（`Tools/bench/`，各分支 `exp/*`）
| 方向 | 結果 |
|---|---|
| 128 token 的 procedure 內拆成 2×64 | p1_post 1.9×、p0_qkv 1.6×，輸出完全相同（編譯器對 128 列的排程很差）✔ |
| qkv 合併成一個 linear、RMSNorm 改 rsqrt | qkv −45%，post 拆成 wg/wu 比合併快 ✔ |
| attention 自己展開 softmax，512 列 query、key 分 2 塊 | 95 → 64 ms/block ✔ |
| attention 改在 GPU（MPSGraph SDPA，IOSurface 零複製）與 ANE 重疊 | 再快約 32% ✔ |
| request 重用、非同步送出 | 每次 eval 省 0.2 ms ✔（併入 GPU 版） |
| 多執行緒同時送出 | 不同程式可重疊約 7% |
| K 預先轉置 | attention −12%（被展開版取代） |
| attention 併入 post | −12%，但每個 block 多 100 MB scratch ✘ |
| 權重格式（LUT2/4/6/8、int8、fp16） | 4-bit 在 64 列時已接近運算上限；不受頻寬限制 |
| channel-first + conv 1×1 | 無額外好處 ✘ |

## 重要發現
1. **每個程式的 scratch 由其中最大的 procedure 決定**，而且第一次執行就 wire 住。原本 32 個 block 各帶一個 512² procedure，共 8.6 GB；改成 128-token chunk 加共用 attention 後，每個 block 約 13 MB。
2. **編譯快取在 aned 的 Data Vault 裡，而且是 purgeable**：磁碟吃緊時會被清掉，另有 not-recently-used GC。`ane_rt` 原本會在 close 時刪掉 tmp 目錄，現已改掉。
3. **已編譯的程式可以只靠 hash 載入**：快取 key 是 `SHA256(MIL)_SHA256(weights)`；用 128-byte 假權重加上真的 hash 建 descriptor，就能載入並執行，輸出完全相同。所以 Prepare 後可刪掉手機上的權重檔。
4. **無法在 Mac 上替 iPhone 預編譯**：`ANECCompile` 可以在 Mac 上產出 h15（A16）的 `.hwx`，但 kernel 會拒絕外部編譯的程式（`ANE_ProgramCreate` 回傳 `0xe00002bd`），連 Mac 自己的 h16g 也一樣。量產機只接受系統編譯服務產生的程式，所以手機上必須編譯一次（Prepare）。
5. 輸入、輸出 surface 依名稱字母序排列；函式（procedure）也一樣。rows 至少 64 bytes 對齊。
6. 載入、卸載快取程式沒有 119 次的限制；在背景執行緒載入時，評估速度不受影響（可以做 prefetch streaming）。

7. **編譯後的程式會存兩份**：app tmp 裡的 `data`，以及 aned 自己的快取。tmp 那份是多餘的，載入後即刪除（佔用空間 2× → 1×）。aned 的快取在 app 容器之外，**移除 app 不會刪掉**，要用 `--purge`（`_ANEInMemoryModel purgeCompiledModel`，依 hash）。

## 使用

```bash
# Mac：轉換（需 models/ 內的 GGUF）
python Tools/qimg/convert_te.py --bits 8 && python Tools/qimg/convert_dit.py --bits 8 && python Tools/qimg/convert_vae.py
python Tools/qimg/export_device.py && swift build -c release && .build/release/qimg --models models/ane --hashes
.build/release/qimg --models models/ane --resident "prompt"        # 1632x1088，輸出 PNG（另存 1620x1080）

# iPhone：模型直接包進 app（7.2 GB），安裝後在手機上預編譯一次
Tools/make_app_bundle.sh models/ane_phone --with-weights
xcodegen generate && bash ~/.claude/skills/ios-app-dev/scripts/auto-install.sh . --scheme QwenImageANE
xcrun devicectl device process launch --device <udid> dev.ayasakura.qwenimage -- --prepare --exit-after
# 或：不含權重的小 app + 分批推送（推完編譯完即刪，手機只留 1× 空間）
Tools/make_app_bundle.sh && Tools/push_models.sh models/ane_phone
```

App 的流程：**Prepare**（一次性，在背景執行）→ **Generate**（之後只載入、不編譯）。生成時可切到其他 app，它會以 iOS 的 continued-processing 背景任務繼續跑。
