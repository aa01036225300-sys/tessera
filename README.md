# NeuroCraft — Rust Voxel Engine ("Minecraft Without Limits") + Custom Python Neural Core

Чистая (clean-room) реализация архитектуры в духе Minecraft **с нуля на Rust + `wgpu`**, избавленная от исторических ограничений Java-движка, со встроенным **нейросетевым ядром на Python** и собственным лаунчером.

## Чем архитектура отличается от ванильного Minecraft

| Подсистема | Ванильный Minecraft (Java) | NeuroCraft (Rust + Python AI) |
|---|---|---|
| Координаты мира | Упакованный `BlockPos` (`±30M` X/Z, `-64..320` по Y), `f32` джиттер | Полные 64-битные `i64` и `f64` по **X, Y, Z** — бесконечная высота и глубина |
| Чанки | Вертикальные столбы `16×384×16` | **3D кубические чанки `32×32×32`** (`1:1` совместимы с 3D-тензорами нейросети) |
| Хранение блоков | `PalettedContainer` | `PalettedVolume`: `0 байт` для однородных чанков, `2/4/8-bit` упаковка в `u64`, прямой экспорт в `32³` тензор |
| Реестр блоков и графика | Заморожен на старте, плоский атлас текстур, старый OpenGL | **Горячая регистрация PBR-материалов во время игры** (`albedo`, `roughness`, `metallic`, `emissive`), Cook-Torrance WGSL шейдер на `wgpu` (Vulkan/DX12/Metal) |
| Мешинг | Отдельный квад на каждую видимую грань блока | **6-сторонний Greedy Mesher + Per-Vertex Ambient Occlusion** (сжатие полигонов на 80–95%) |
| Тики и физика | 20 TPS + Swept AABB | 20 TPS `TickLoop` с интерполяцией `partial_tick`, Swept AABB + auto-step + динамические сущности (транспорт, NPC) |
| Связь с ИИ | Нет нативной поддержки | Асинхронный TCP-протокол `neurocraft_protocol` (`RLE 32³`, телеметрия действий игрока -> живые патчи мира) |

## Структура монорепозитория

- `crates/protocol` — бинарно-фреймированный протокол (`4-byte BE length + JSON`) и RLE-кодек кубических чанков `32×32×32`.
- `crates/engine_core` — ядро мира: `coords`, `block` (динамический PBR-реестр), `palette` (`PalettedVolume`), `chunk`, `world` (включая 3D DDA-рейкаст), `physics` (Swept AABB), `mesher` (Greedy Mesher + AO), `tick` (20 TPS), `ai_bridge`.
- `crates/engine` — рендерер с нуля на `wgpu` + `winit`, шейдер `shader.wgsl` (атмосферное небо, GGX PBR, неоновое свечение, туман, ACES tonemapping) и игровой клиент `neurocraft-engine`.
- `crates/launcher` — лаунчер `neurocraft-launcher`: принимает промпт мира, поднимает `ai_core/server.py`, генерирует `worlds/<name>/manifest.json` и запускает движок.
- `ai_core/` — нейросетевое ядро на Python:
  - `models/voxel_vqvae3d.py` — собственные **3D Voxel VQ-VAE** (`32³ -> 8³ -> 32³`) и **PromptConditionedChunkPrior** на PyTorch.
  - `models/world_director.py` — собственный причинный трансформер **WorldDirectorTransformer** (`RMSNorm` + `RoPE` + `CausalSelfAttention` + `SwiGLU`) для реакции мира на действия игрока.
  - `world_synth.py` — семантический компилятор промптов, реактивная симуляция трафика/событий и синтетический генератор датасета (учитель для холодного старта обучения).
  - `train.py` — скрипт обучения собственных весов моделей (`checkpoints/*.pt`).
  - `server.py` — многопоточный TCP-сервер реального времени.

## Быстрый старт

### 1. Запуск через лаунчер с промптом мира
```bash
cargo run -p neurocraft_launcher -- \
  --world vice_city \
  --prompt "ГТА 6: неоновый город у океана на закате, трасса со спорткарами, пляж с пальмами и небоскрёбами"
```

Управление в окне движка:
- `WASD` — движение, `Ctrl` — ускорение
- `Space` / `Left Shift` — прыжок или взлёт/снижение
- `F` — переключение режима полёта и ходьбы с гравитацией
- `ЛКМ` / `ПКМ` — сломать / поставить блок (события сразу уходят в Python ИИ-Режиссёр!)
- `1..9` — выбор PBR-материала (мокрый асфальт, бетон, стекло небоскрёба, неон, хром и т.д.)
- `Esc` — освободить курсор / выход

### 2. Обучение собственных нейросетей (PyTorch)
```bash
pip install torch
python3 ai_core/train.py --steps 500 --batch-size 8 --device cuda
```
