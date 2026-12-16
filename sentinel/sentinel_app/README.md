# SENTINEL | Centro de análisis de reportes (MVP)

Prototipo académico de apoyo al análisis multimodal de reportes de inundaciones en Junín, Perú (**Python + FastAPI + Gradio + Supabase**).

> **Aviso:** Prototipo académico. No sustituye a las autoridades ni emite alertas oficiales. Toda salida de IA requiere verificación humana.

---

## 1. Alcance y módulos integrados

SENTINEL ejecuta cuatro análisis independientes bajo demanda (*lazy loading* en CPU, sin cargar los modelos al arrancar el servidor) y presenta sus resultados juntos en una ficha trazable con fusión tardía explicable:

| Modalidad | Modelo y artefacto | Qué entrega | Límites y licencia |
| :--- | :--- | :--- | :--- |
| **Visión** | EfficientNet-B0 fine-tuned (`flood_detector/sentinel_vision_flood_best.pt`) | Etiqueta binaria `normal` / `flooded` y probabilidades calibradas ($T = 0.9927$) | Entrenado en **Flood10K** (`test` held-out: acc=0.9704, F1_macro=0.9704, ECE=0.0243). No clasifica categorías de daño ni garantiza desempeño en Junín. |
| **Texto** | XLM-RoBERTa (`disaster_ai_models/text_hf/`) + reglas léxicas ES auxiliares | Categoría humanitaria HumAID (10 clases de `config.json`), confianza y Top-3 | Entrenado en **QCRI/HumAID** en inglés (`test` F1_macro=0.7040). Entrada en español **sin validación territorial ni lingüística**. Licencia **no comercial (CC BY-NC-SA 4.0)**. |
| **Sonido ambiental** | AST (`disaster_ai_models/audio_ambient/`) | Clases acústicas (`fuego`, `lluvia`, `otro`, `tormenta`, `viento`) y probabilidades | Evaluado en **ESC-50** (test fold 5 pequeño, F1_macro=0.9000, clips de 5 s). **NO transcribe voz ni llamadas**. Licencia **no comercial (CC BY-NC)**. |
| **Meteorología** | LSTM `RNNReg` (`disaster_ai_models/timeseries/model.pt`) + NASA POWER | Lluvia acumulada 3d/7d, nivel vs climatología y estimación 3d (umbral ref. 8.87 mm) | Entrenado con **NASA POWER** en `(-12.0651, -75.2049)` (Huancayo). Rejilla ~0.5°×0.625° (~50 km, no es estación), latencia de días, requiere internet. **Contexto aparte, nunca prueba del reporte**. |

**Nota sobre Whisper:** `disaster_ai_models/config.json` declara `whisper: "small"` con `whisper_validado_con_wer: false` y sin pesos en el ZIP; por ello no se incluye ni descarga automáticamente.

---

## 2. Instalación

Desde la carpeta `sentinel_app/`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

En Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 3. Preparación reproducible de artefactos

Los pesos pesados **no** deben subirse a Git ni extraerse en cada arranque. Si ya tienes `disaster_ai_models.zip` y `flood_detector/sentinel_vision_flood_best.pt` en la raíz del repositorio:

1. Para extraer **únicamente** `text_hf/`, `audio_ambient/`, `timeseries/`, `manifest.json` y `config.json` sin sobrescribir archivos existentes, y validar SHA-256:

```powershell
python scripts/prepare_artifacts.py
```

2. Si los archivos ya están extraídos y solo quieres verificar sus hashes SHA-256:

```powershell
python scripts/prepare_artifacts.py --verify-only
```

3. Para autorizar explícitamente la sobrescritura de archivos existentes:

```powershell
python scripts/prepare_artifacts.py --force
```

### Configuración de rutas por variables de entorno

Copia `.env.example` como referencia (no modifiques ni subas el `.env` real de la raíz). Variables principales:

- `SENTINEL_MODELS_DIR`: ruta a la carpeta con `text_hf/`, `audio_ambient/`, `timeseries/` y `manifest.json` (por defecto `../disaster_ai_models`).
- `SENTINEL_VISION_MODEL`: ruta a `sentinel_vision_flood_best.pt` (por defecto `../flood_detector/sentinel_vision_flood_best.pt`).
- `SENTINEL_VISION_CARD`: ruta a `model_card_vision.json` (por defecto `../flood_detector/model_card_vision.json`).
- `SENTINEL_VERIFY_MANIFEST`: `1` (por defecto) valida SHA-256 contra `manifest.json`.
- `SENTINEL_DEVICE`: `cpu` por defecto (funciona sin GPU).

Si falta un artefacto o una dependencia, `/health`, `/api/v1/models` y la UI reportan qué modelo no está disponible y cómo configurarlo, sin descargar pesos automáticamente.

---

## 4. Configuración segura de Supabase, esquema RLS y operador

La aplicación lee las variables públicas ya configuradas en `.env`:

- `NEXT_PUBLIC_SUPABASE_URL`
- `NEXT_PUBLIC_SUPABASE_PUBLISHABLE_KEY`

**Seguridad:**
- La *publishable key* se trata como clave pública del proyecto, **nunca** como prueba de privilegios de operador.
- **No** se requiere `service_role key` para la operación normal y **nunca** se desactiva Row Level Security (RLS).
- Cada consulta de lectura, registro o verificación de reportes en Supabase se ejecuta con el **JWT de Supabase Auth** del operador autenticado (`Authorization: Bearer <access_token>`), validado por políticas RLS en PostgreSQL.
- Los archivos de imagen y audio se procesan en temporales limitados y se eliminan al terminar la inferencia (incluso ante errores); no se guardan archivos originales por defecto.

### 4.1 Aplicar el esquema SQL y RLS

1. Abre tu proyecto en el panel de **Supabase -> SQL Editor**.
2. Copia y ejecuta íntegramente el contenido de [`sql/001_sentinel_schema.sql`](sql/001_sentinel_schema.sql).
3. Verifica en **Database -> Tables** que `sentinel_operators`, `sentinel_reports` y `sentinel_report_audits` tengan **RLS habilitado**.

### 4.2 Dar de alta un usuario operador

1. En **Supabase -> Authentication -> Users**, haz clic en **Add user -> Create new user** (ingresa correo y contraseña del operador) y copia su `User UID`.
2. En **SQL Editor**, registra ese UID en `public.sentinel_operators`:

```sql
insert into public.sentinel_operators (user_id, display_name, email)
values ('REEMPLAZAR-CON-USER-UID', 'Operador Junín', 'operador@ejemplo.edu.pe')
on conflict (user_id) do update
set is_active = true, display_name = excluded.display_name;
```

*(Opcionalmente, también puedes asignar `{"role": "operator"}` en `raw_app_meta_data` desde el backend administrativo de Supabase; `public.is_sentinel_operator()` acepta ambos mecanismos.)*

---

## 5. Ejecución local

Desde `sentinel_app/` con el entorno virtual activo:

```powershell
python app.py
```

O con `uvicorn` directamente:

```powershell
uvicorn app:app --host 127.0.0.1 --port 7860
```

- **Interfaz web (Gradio):** `http://127.0.0.1:7860/`
- **Documentación interactiva API (Swagger):** `http://127.0.0.1:7860/docs`
- **Esquema OpenAPI:** `http://127.0.0.1:7860/openapi.json`

### Endpoints principales

- `GET /health` — Estado del servicio y disponibilidad de los 4 modelos (sin cargar pesos).
- `GET /api/v1/models` — Detalles de manifiesto, rutas, datasets y licencias.
- `POST /api/v1/analyze/image` — Clasificación binaria `normal`/`flooded`.
- `POST /api/v1/analyze/text` — Clasificación HumAID + pistas léxicas en español.
- `POST /api/v1/analyze/audio` — Clasificación de sonido ambiental (AST).
- `GET /api/v1/weather` — Contexto meteorológico NASA POWER + LSTM.
- `POST /api/v1/auth/login` y `GET /api/v1/auth/me` — Sesión de operador vía Supabase Auth.
- `POST /api/v1/reports`, `GET /api/v1/reports`, `GET /api/v1/reports/{id}` — Registro y consulta (requiere operador autenticado).
- `PATCH /api/v1/reports/{id}/verification` y `GET /api/v1/reports/{id}/audit` — Verificación humana y bitácora.
- `GET /api/v1/map/reports` — Solo reportes con coordenadas válidas.
- `GET /api/v1/demo/synthetic` — Escenarios sintéticos claramente marcados para demostración.

---

## 6. Pruebas automatizadas

Las pruebas principales usan dobles simulados y corren **sin** pesos grandes, **sin** GPU, **sin** conexión a NASA POWER o Supabase real y **sin** ejecutar notebooks:

```powershell
python -m pytest
```

Para ejecutar opcionalmente la prueba contra Supabase real (solo si configuraste esquema y operador):

```powershell
$env:SENTINEL_RUN_SUPABASE_TESTS="1"
$env:SENTINEL_TEST_OPERATOR_EMAIL="operador@ejemplo.edu.pe"
$env:SENTINEL_TEST_OPERATOR_PASSWORD="tu-password"
python -m pytest tests/test_supabase_integration.py
```

---

## 7. Despliegue en Render

Render es la opción recomendada para esta versión porque ejecuta FastAPI y Gradio como un proceso Python continuo. **Vercel no es recomendable para este monolito**: está pensado principalmente para funciones serverless, mientras que SENTINEL necesita mantener una app Gradio y cargar modelos de ML pesados. Si quieres usar Vercel, conviene separar y rediseñar un frontend liviano y alojar esta API en otro servicio.

### 7.1 Crear el servicio

1. Sube el código a GitHub, pero **no** subas `.env`, `disaster_ai_models.zip` ni los checkpoints. Los modelos están excluidos por `.gitignore`; el directorio local `disaster_ai_models/` ocupa alrededor de 1.5 GB.
2. En Render, crea un **New > Web Service** y conecta el repositorio.
3. Configura:
   - **Root Directory:** `sentinel_app` (relativo a la raíz del nuevo repositorio `sentinel`).
   - **Runtime:** Python 3.11.
   - **Build Command:**

     ```bash
     pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2.0" "torchvision>=0.17.0" && pip install -r requirements.txt
     ```

     Esto instala las ruedas CPU de PyTorch antes que el resto de dependencias.
   - **Start Command:**

     ```bash
     uvicorn app:app --host 0.0.0.0 --port $PORT
     ```

4. En **Environment**, configura:
   - `SUPABASE_URL` = URL del proyecto Supabase.
   - `SUPABASE_PUBLISHABLE_KEY` = publishable key de Supabase (no uses `service_role`).
   - `SENTINEL_DEVICE` = `cpu`.
   - `SENTINEL_MODELS_DIR` = `/var/data/disaster_ai_models`.
   - `SENTINEL_MODELS_ZIP` = `/var/data/disaster_ai_models.zip`.
   - `SENTINEL_VISION_MODEL` = `/var/data/sentinel_vision_flood_best.pt`.
   - `SENTINEL_VERIFY_MANIFEST` = `1`.
5. Añade un **Persistent Disk** montado en `/var/data`. Reserva al menos **4 GB** para conservar el ZIP durante la extracción y los archivos descomprimidos. Usa una instancia con al menos **4 GB de RAM** como punto de partida; la carga/inferencia de modelos puede requerir más memoria. Los discos persistentes y recursos adecuados pueden requerir un plan de pago.

### 7.2 Copiar los modelos al disco persistente

Los pesos no están en Git y la app no los descarga automáticamente. Aloja `disaster_ai_models.zip` y `flood_detector/sentinel_vision_flood_best.pt` en almacenamiento de objetos privado (por ejemplo, S3/R2) y obtén URLs de descarga temporales. No publiques los pesos en un bucket público: algunos modelos/datasets tienen licencia no comercial. La ficha liviana `flood_detector/model_card_vision.json` sí se incluye en el repositorio.

Una vez creado el servicio, abre su **Shell** en Render y ejecuta estos comandos Linux, reemplazando las URLs por las tuyas:

```bash
curl -fL "URL_TEMPORAL_DEL_ZIP" -o /var/data/disaster_ai_models.zip
curl -fL "URL_TEMPORAL_DEL_CHECKPOINT" -o /var/data/sentinel_vision_flood_best.pt
python scripts/prepare_artifacts.py \
  --zip /var/data/disaster_ai_models.zip \
  --dest /var/data/disaster_ai_models
```

El script verifica los hashes del manifiesto y termina con error si algún artefacto no coincide. Conserva el disco persistente al reiniciar o volver a desplegar el servicio.

Tras la extracción, abre `https://TU-SERVICIO.onrender.com/` para la interfaz o `/docs` para la API. Comprueba `/health` y `/api/v1/models`: cada modelo que vayas a usar debe mostrar `available: true`. Si el despliegue ocurre antes de copiar los pesos, sus endpoints de inferencia responderán `503 MODEL_UNAVAILABLE` hasta que estén presentes.

Por último, aplica el esquema de Supabase descrito en la sección 4 y crea el usuario operador. No agregues contraseñas ni claves administrativas al repositorio. Antes de compartir el enlace, recuerda que el prototipo no es un sistema de alertas oficial y que las licencias indicadas arriba restringen el uso comercial.

## 8. Limitaciones conocidas y solución de problemas

- **No validación territorial en Junín:** Los modelos fueron entrenados con datasets públicos externos (Flood10K, HumAID inglés, ESC-50, NASA POWER ~50 km). Sus métricas no garantizan desempeño operativo en Junín.
- **Idioma del modelo de texto:** XLM-RoBERTa fue entrenado con tweets en inglés (HumAID); las reglas léxicas en español son heurísticas transparentes sin evaluación cuantitativa en reportes ciudadanos reales.
- **Restricciones de uso no comercial:** HumAID y ESC-50 tienen licencias no comerciales (`CC BY-NC`). No publicar ni usar comercialmente sin revisar licencias.
- **NASA POWER requiere internet:** Si no hay conexión o faltan días recientes para la ventana de 14 días, el servicio devuelve estado `unavailable` y no inventa predicciones.
- **Error `MODEL_UNAVAILABLE` (HTTP 503):** Ejecuta `python scripts/prepare_artifacts.py --verify-only` y confirma `SENTINEL_MODELS_DIR` y `SENTINEL_VISION_MODEL`.
- **Error `401`/`403` en reportes:** Verifica que el usuario exista en `Authentication -> Users` y tenga fila activa en `public.sentinel_operators`, y que ejecutaste `sql/001_sentinel_schema.sql`.
