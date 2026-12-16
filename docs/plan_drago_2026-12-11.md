# Plan: synthSEL v2 en Drago (CSIC)

Fecha: 11/12/2026. Objetivo: reentrenar el modelo de difusión para que **rellene lesiones** al
nivel de LIT/MSRepaint sin perder la síntesis, usando Drago (H200) y más datos.

Las fases 1–3 se pueden hacer **después del M3 (15/12)**. Hasta el 15/12, Drago no se toca: todo el
esfuerzo va al M3 y a los trabajos a 1 mm en CESGA.

---

## 0. Decisiones previas (bloquean la fase 2)

| # | Decisión | Por defecto propuesto | Quién |
|---|---|---|---|
| D1 | ¿Se pueden guardar los datos de ImaginEM (pacientes) en Drago? | **No subir nada hasta tener el sí por escrito** | Tutor / responsable de los datos |
| D2 | Datos sanos para entrenar el relleno | LEMON **sin** los 15 sujetos de test del relleno (quedan 71). Alternativa si LEMON se queda solo para test: IXI u OASIS-3 | Tú |
| D3 | Resolución | 1 mm (la del rerun actual y la que pide el tutor) | Ya decidido |
| D4 | ¿Modelo de referencia (baseline)? | El modelo a 1 mm de CESGA (`synthsel_runs_1mm/inpaint3d/step_120000.pt`), sin reentrenarlo | Tú |

---

## 1. Drago: lo que hay (comprobado el 11/12)

| | Valor |
|---|---|
| Acceso | `ssh mgarreta@drago.csic.es`, cuenta SLURM `iiia`, fairshare 1,0 |
| Disco | `/lustre/home/iiia/mgarreta` (cuota 500 GB, 19 GB usados). La carpeta `/lustre/scratch-global/mgarreta` existe pero es de root y **no se puede escribir**: datos y checkpoints van en `~/data` |
| Internet en login | Sí (PyPI accesible); `uv` ya instalado en `~/.local/bin`; Python del sistema 3.6 (usar el de `uv`) |
| GPU `gpu` | 7 nodos × 8 H200 (96 CPU, 2 TB RAM) + 2 nodos × 4 A100 (56 CPU, 512 GB). Máximo 7 días por trabajo, 2 nodos por trabajo |
| GPU `interactive` | 1 nodo × 2 L40 (48 GB, 96 CPU), libre ahora mismo |
| Cola | El planificador estimaba inicio el **28/12** (H200) o el **30/12** (A100) para 1 GPU |
| CESGA → Drago | **No hay conexión directa** (verificación de host fallida): copiar pasando por el Mac, o añadir la clave del host de Drago en FT3 |

Consecuencia: depurar en las L40 y **encolar en H200 cuanto antes**, porque la espera es de unas 2 semanas.

---

## 2. Montar el entorno (½ día)

1. Código: `rsync -rc scripts src slurm configs tests pyproject.toml uv.lock` desde el Mac a
   `~/synthSEL` (igual que en CESGA: el árbol de trabajo no está todo commiteado, así que no vale
   `git pull`).
2. `slurm/env_drago.sh`, copia de `env.sh` con:
   `LUSTRE=/lustre/scratch-global/mgarreta`, `module load CUDA/12.2.0`, y el `require_gpu` actual.
3. `uv sync --extra dl` en el nodo de login y `uv run pytest -q` (los mismos tests que `00_setup.sh`).
4. Cabeceras SLURM nuevas (crear `slurm/drago/`, sin tocar las de CESGA):
   - H200: `-p gpu --gres=gpu:h200:N -c 12*N --mem=200G*N -t 3-00:00:00` (12 CPU por GPU = 96/8).
   - L40: `-p interactive --gres=gpu:l40:1 -c 16 --mem=64G -t 08:00:00`.
5. Prueba de humo en L40: 500 pasos del modelo actual → GPU, velocidad (s/paso) y memoria a batch 2/4.

## 3. Datos (después de D1)

| Dato | Origen | Tamaño | Uso |
|---|---|---|---|
| `imaginem_cache_1mm` | CESGA `$LUSTRE` | 11 GB | Entrenar / validar / test |
| `mslesseg_cache` (93 train, 22 test) | CESGA `$LUSTRE` | 4,8 GB | Entrenar (público, CC BY) |
| `openms_cross_cache` | CESGA `$LUSTRE` | 0,8 GB | Test del inpainting (público) |
| LEMON de entrenamiento | Mac `data/raw/lemon` + HD-BET | ~3 GB | Tejido sano para el relleno (D2). **Solo FLAIR** (no hay T1 en la malla del FLAIR): entra en modo solo-FLAIR (`present`). Hay HD-BET para 53 de 86 sujetos: 38 sin contar los 15 de test |
| Casos de relleno BrainWeb (`data/interim/filling/brainweb`) | Mac | 0,2 GB | Evaluación (público) |
| Casos de relleno LEMON (`data/interim/filling/lemon`) | Mac | 1,7 GB | Evaluación. **Llevan máscaras de lesión de ImaginEM**: cuentan como dato de pacientes (D1) |
| BrainWeb sin ruido | generar con `prepare_filling_sets.py` | pequeño | Evaluación (aislar el efecto del ruido) |

Copia: `slurm/drago/sync_data.sh` (CESGA → Mac → Drago en streaming, compara el número de
ficheros; lo derivado de pacientes solo se copia con `PATIENT_DATA_OK=1`).
MSSEG-2 e ISBI **no se suben**: son solo test, y la licencia de ISBI limita su uso.

---

## 4. Cambios de código (hechos el 11/12, con tests: `tests/test_training_v2.py`)

Cada cambio va detrás de una opción en el config, para que el modelo actual se pueda reproducir.

| # | Cambio | Ficheros | Prueba |
|---|---|---|---|
| C1 | **Promediar N muestras** en el relleno (`--samples N`); guardar la muestra 0 y la media | `scripts/evaluation/evaluate_filling.py` | Con N=1 da lo mismo que ahora |
| C2 | **Nuevo tipo de parche `transplant`**: máscara de lesión real de otro sujeto colocada en tejido sin lesión, con L vacía, y la imagen original como referencia. Formas tomadas de un banco de máscaras (ImaginEM train + MSLesSeg + Open MS), con preferencia por la sustancia blanca periventricular y profunda | `src/synthsel/diffusion/patches.py`, `configs/` | Test: R no toca lesiones reales; L = 0; distribución de volúmenes y distancia a ventrículos parecida a la del test |
| C3 | **Mezcla de datasets** con probabilidad por fuente (`data.source_p`; fuente = prefijo del nombre, y todo lo que no es MSL/OMSX/ISBI/LEMON es ImaginEM, cuyos prefijos son los centros FIS/MSVIS/TTO) y sujetos sanos (solo parches `healthy` / `transplant`; contrastes que faltan fuera de la entrada y de la pérdida) | `patches.py`, `ddpm.py`, `scripts/training/train_inpainting.py`, `scripts/data/prepare_scans.py` (`lemon --split train --exclude`) | Proporciones por fuente; LEMON nunca pide T1 |
| C4 | **Min-SNR-γ** (γ=5) como peso de la pérdida (`model.loss_weight: minsnr`) | `src/synthsel/diffusion/ddpm.py` (`loss`) | Con la opción apagada, la pérdida es idéntica |
| C5 | **DDP** con `torchrun` (sampler por rango, EMA y checkpoints solo en rango 0, `last.pt` compatible con la reanudación actual) | `scripts/training/train_inpainting.py` | 1 GPU = resultado actual; 2 GPU en L40 sin errores |
| C6 | `configs/inpaint3d_v2.yaml`: `kind_p` = lesion 0.35 / rim 0.25 / healthy 0.15 / transplant 0.25; batch por GPU según la prueba de humo | `configs/` | — |

C1 es útil **ya** para el M3 en CESGA, con el modelo actual: hacerlo primero.

---

## 5. Experimentos en Drago (ablación de un cambio cada vez)

Todos a 1 mm, con la misma semilla y el mismo número de **muestras vistas** (no de pasos), para que
la comparación sea justa.

| Run | Qué cambia respecto al anterior | Datos | Para responder |
|---|---|---|---|
| B | — (modelo a 1 mm de CESGA) | ImaginEM | Referencia |
| R1 | Receta: batch efectivo 32, Min-SNR, más muestras vistas | ImaginEM | ¿El modelo estaba poco entrenado? |
| R2 | R1 + parches `transplant` | ImaginEM | ¿Entrenar la tarea de relleno real ayuda? |
| R3 | R2 + MSLesSeg + Open MS + sanos | Todos | ¿Más datos ayudan, sobre todo fuera de ImaginEM? |

Presupuesto: medir s/paso en la prueba de humo y fijar las muestras vistas para que cada run quepa
en **≤ 3 días con 4 H200** (más corto = entra antes en la cola). R1–R3 se encolan juntos; si la cola
solo deja uno, lanzar **R3** primero (es el candidato final) y R1/R2 después.

Lanzamiento (ejemplo):
```bash
sbatch slurm/drago/train_v2.sbatch     # CONFIG=configs/inpaint3d_v2.yaml RUN=R3 NGPU=4
```

## 6. Evaluación

Con cada checkpoint (B, R1, R2, R3), en este orden:

1. **Relleno**: `evaluate_filling.py --methods synthsel synthsel_t1 --samples 1 8` sobre BrainWeb
   (con y sin ruido), ImaginEM (30 pares de test) y LEMON (15). Los baselines (FSL, NiftySeg, LIT)
   **no se repiten**: se reutilizan los de CESGA.
2. **Precisión del inpainting** (`evaluate_inpainting.py`) en ImaginEM, MSLesSeg y Open MS: para
   comprobar que la síntesis no empeora.
3. Si R3 gana: **segmentación transversal** (`16_crosssec_train`) con lesiones de R3, en CESGA o
   en Drago.

Recoger: `rsync` de `results_drago/` al Mac → `make_tables.py --only filling inpainting` →
`plot_filling.py`.

Criterio de éxito: nRMSE en BrainWeb γ=1,0 sin ruido por debajo de NiftySeg (0,051 en MSRepaint) y,
con la media de 8 muestras, cerca de LIT (0,035); en ImaginEM, por debajo del "floor" entre sesiones
(0,073); sin empeorar más de un 5 % el inpainting de lesiones.

---

## 7. Calendario

| Fechas | Tarea |
|---|---|
| 11–15/12 | M3. Solo **C1** en CESGA (promediar muestras) y BrainWeb sin ruido. Drago no se toca |
| 15/12 | Pedir D1 al tutor |
| 16–17/12 | Fase 2 (entorno) y prueba de humo en L40 |
| 16–19/12 | C2–C6 con tests; DDP probado en 2 L40 |
| 19/12 | Copia de datos (si D1 = sí) y **encolar R1–R3** en H200 |
| ~28/12–05/01 | Entrenamientos (estimación de la cola; vacaciones de Navidad: puede cambiar) |
| 1.ª semana de enero | Evaluación, tablas, figuras |

## 8. Riesgos

| Riesgo | Qué hacer |
|---|---|
| D1 = no (no se pueden subir datos de pacientes a Drago) | Entrenar R1–R3 en CESGA (A100, 1 GPU, más lento) y usar Drago solo con datos públicos (MSLesSeg, Open MS, LEMON) |
| Cola H200 más larga de lo previsto | A100 de Drago o CESGA; reducir a R3 solamente |
| DDP con errores | Fallback: 1 H200 con batch 8 (141 GB lo permiten) sin DDP |
| `transplant` crea parches poco realistas (lesión sobre ventrículo o fuera de la sustancia blanca) | Restringir la posición a la sustancia blanca con FAST/SynthSeg; revisar 50 parches a ojo antes de entrenar |
| Copia en dos saltos lenta o incompleta | `rsync --checksum` y comparar recuentos de ficheros |
