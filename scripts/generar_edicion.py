import datetime
import json
import os
import re
import sys
import time
from pathlib import Path

import feedparser
import requests
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

RAIZ = Path(__file__).resolve().parent.parent
DATA_DIR = RAIZ / "data"
ARCHIVO_DIR = DATA_DIR / "archivo"

FEEDS_RSS = [
    ("MIT Tech Review", "https://www.technologyreview.com/feed/"),
    ("Ars Technica", "https://feeds.arstechnica.com/arstechnica/technology-lab"),
    ("The Verge", "https://www.theverge.com/rss/ai-artificial-intelligence/index.xml"),
    ("Hugging Face Blog", "https://huggingface.co/blog/feed.xml"),
]

PALABRAS_CLAVE_IA = [
    "ai", "artificial intelligence", "llm", "model", "agent", "reasoning",
    "gpu", "chip", "inference", "open source", "open-weight", "alignment",
    "multimodal", "robotics", "benchmark", "token", "ia", "inteligencia artificial"
]

MODELOS_TOKENS = {
    "eeuu_1": ("OpenAI", "openai/gpt-4o"),
    "eeuu_2": ("Anthropic", "anthropic/claude-3.7-sonnet"),
    "china_1": ("DeepSeek", "deepseek/deepseek-chat"),
    "china_2": ("Qwen", "qwen/qwen-2.5-72b-instruct"),
}


# Esquema estricto para forzar JSON válido desde la API
class NoticiaItem(BaseModel):
    rango: int = Field(description="Entero del 1 al 5")
    titulo: str
    fuente: str
    url: str
    confiabilidad: str
    impacto: str
    claseImpacto: str = Field(description="'good' o 'warn'")
    resumen: str
    resumenTecnico: str
    corto: str
    largo: str
    historia: str


class SeccionVideo(BaseModel):
    minuto: str
    narracion: str
    sugerencia_visual: str


class GuionVideo(BaseModel):
    duracion_estimada: str
    gancho: str
    secciones: list[SeccionVideo]
    cierre: str


class EdicionSemanalSchema(BaseModel):
    titulo: str
    noticias: list[NoticiaItem]
    secundarias: list[str]
    guion_video: GuionVideo


def obtener_noticias_rss(max_items: int = 25) -> list[dict]:
    corte = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(days=7)
    headers = {"User-Agent": "PulsoIASemanalBot/1.0 (+https://github.com)"}
    recolectadas = []
    urls_vistas = set()

    for fuente, url in FEEDS_RSS:
        try:
            resp = requests.get(url, headers=headers, timeout=15)
            resp.raise_for_status()
            feed = feedparser.parse(resp.text)
        except Exception as exc:
            print(f"[AVISO] No se pudo leer RSS de {fuente}: {exc}", file=sys.stderr)
            continue

        for entry in feed.entries:
            link = (entry.get("link") or "").strip()
            titulo = re.sub(r"\s+", " ", (entry.get("title") or "").strip())
            resumen_raw = re.sub(r"<[^>]+>", " ", entry.get("summary") or "")
            resumen = re.sub(r"\s+", " ", resumen_raw).strip()[:280]

            if not titulo or not link or link in urls_vistas:
                continue

            publicado = entry.get("published_parsed") or entry.get("updated_parsed")
            if publicado:
                dt_pub = datetime.datetime(*publicado[:6], tzinfo=datetime.timezone.utc)
                if dt_pub < corte:
                    continue

            texto_buscar = f"{titulo} {resumen}".lower()
            if not any(kw in texto_buscar for kw in PALABRAS_CLAVE_IA):
                continue

            urls_vistas.add(link)
            recolectadas.append({
                "fuente": fuente,
                "titulo": titulo,
                "resumen": resumen,
                "url": link,
            })
            if len(recolectadas) >= max_items:
                break

    return recolectadas


def obtener_precios_tokens() -> dict:
    try:
        resp = requests.get("https://openrouter.ai/api/v1/models", timeout=15)
        resp.raise_for_status()
        catalogo = {m.get("id"): m.get("pricing", {}) for m in resp.json().get("data", [])}
    except Exception as exc:
        print(f"[AVISO] Error consultando OpenRouter: {exc}", file=sys.stderr)
        return {}

    precios = {}
    for clave, (etiqueta, model_id) in MODELOS_TOKENS.items():
        p = catalogo.get(model_id)
        if not p:
            continue
        try:
            in_1m = float(p.get("prompt", 0)) * 1_000_000
            out_1m = float(p.get("completion", 0)) * 1_000_000
            precios[clave] = {
                "proveedor": etiqueta,
                "modelo": model_id,
                "usd_1m_promedio": round((in_1m + out_1m) / 2, 3),
            }
        except (TypeError, ValueError):
            continue
    return precios


def analizar_con_gemini(noticias: list[dict], precios_tokens: dict, semana_id: str, etiqueta_fecha: str) -> dict:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Falta la variable de entorno GEMINI_API_KEY.")

    client = genai.Client(api_key=api_key)

    prompt = f"""
Actúa como un analista experto y crítico en Inteligencia Artificial, historia tecnológica y economía del cómputo.
Analiza las noticias recolectadas esta semana ({etiqueta_fecha}) y genera la edición semanal estructurada.

Reglas de contenido:
1. "titulo": titular general breve que resuma el tema central de la semana.
2. "noticias": selecciona exactamente las 5 noticias más relevantes y confiables, ordenadas de mayor a menor importancia (rango 1 a 5).
   - "confiabilidad": ej. 'CONFIABILIDAD ALTA · BENCHMARK' o 'CONFIABILIDAD MEDIA'
   - "impacto": 'BENEFICIO NETO', 'CONTROL / RIESGO', 'BENEFICIO OPERATIVO', 'TRANSPARENCIA' o 'INCLUSION'
   - "claseImpacto": 'good' si el balance es favorable/constructivo, o 'warn' si implica riesgo/control/tensión
   - "resumen": síntesis clara para público general (2 oraciones concisas)
   - "resumenTecnico": síntesis con enfoque técnico/implementación (1-2 oraciones concisas)
   - "corto": implicaciones a corto plazo (3-6 meses)
   - "largo": implicaciones a largo plazo (3-5+ años)
   - "historia": paralelismo con disrupciones pasadas (tecnología, industria, estándares)
3. "secundarias": 2 a 3 notas breves o rumores ('run-run') señalando su nivel de incertidumbre.
4. "guion_video": guion corto (~75 segundos) con gancho inicial, 4 bloques con minuto/narración/sugerencia_visual y cierre.

Datos de referencia de tokens (USD por 1M promedio):
{json.dumps(precios_tokens, ensure_ascii=False)}

Noticias recolectadas:
{json.dumps(noticias[:20], ensure_ascii=False)}
"""

modelo_principal = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
    modelos_candidatos = [
        modelo_principal,
        os.environ.get("GEMINI_MODEL_FALLBACK", "gemini-3-flash-preview"),
    ]
    # Quitar duplicados manteniendo orden
    modelos_candidatos = list(dict.fromkeys([m.strip() for m in modelos_candidatos if m and m.strip()]))

    ultimo_error = None
    esperas = [5, 12, 25, 40]

    for modelo in modelos_candidatos:
        for intento, espera in enumerate(esperas, start=1):
            try:
                response = client.models.generate_content(
                    model=modelo,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.25,
                        response_mime_type="application/json",
                        response_schema=EdicionSemanalSchema,
                    ),
                )
                data = json.loads(response.text)
                validar_estructura(data)
                data["id"] = semana_id
                data["fecha"] = etiqueta_fecha
                if not data.get("titulo"):
                    data["titulo"] = data["noticias"][0]["titulo"]
                return data
            except Exception as exc:
                ultimo_error = exc
                print(
                    f"[AVISO] Modelo '{modelo}' intento {intento}/{len(esperas)} falló: {exc}",
                    file=sys.stderr,
                )
                time.sleep(espera)

    raise RuntimeError(f"Falló el análisis con Gemini tras reintentos: {ultimo_error}")


def validar_estructura(data: dict) -> None:
    if not isinstance(data, dict):
        raise ValueError("La salida de la IA no es un objeto JSON.")
    noticias = data.get("noticias")
    if not isinstance(noticias, list) or len(noticias) < 5:
        raise ValueError("Se requieren al menos 5 noticias analizadas.")
    for idx, n in enumerate(noticias[:5], start=1):
        for campo in ["titulo", "fuente", "resumen", "corto", "largo", "historia"]:
            if not n.get(campo):
                raise ValueError(f"Falta el campo '{campo}' en la noticia {idx}.")
    if not isinstance(data.get("guion_video"), dict):
        raise ValueError("Falta el bloque 'guion_video'.")


def guardar_ediciones(edicion: dict, precios_tokens: dict) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ARCHIVO_DIR.mkdir(parents=True, exist_ok=True)

    semana_id = edicion["id"]
    etiqueta_fecha = edicion["fecha"]
    guion = edicion.pop("guion_video", {})
    edicion["precios_tokens_ref"] = precios_tokens

    ruta_semana = ARCHIVO_DIR / f"{semana_id}.json"
    ruta_actual = DATA_DIR / "edicion_actual.json"
    ruta_guion = DATA_DIR / "guion_video_actual.json"

    for destino, payload in [(ruta_semana, edicion), (ruta_actual, edicion), (ruta_guion, guion)]:
        tmp = destino.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(destino)

    ruta_indice = DATA_DIR / "indice_semanas.json"
    indice = []
    if ruta_indice.exists():
        try:
            indice = json.loads(ruta_indice.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            indice = []

    entrada_nueva = {
        "id": semana_id,
        "etiqueta": f"{etiqueta_fecha} [ACTUAL]",
        "fecha": etiqueta_fecha,
    }
    indice = [item for item in indice if item.get("id") != semana_id]
    for item in indice:
        item["etiqueta"] = item.get("etiqueta", "").replace(" [ACTUAL]", "")
    indice.insert(0, entrada_nueva)

    tmp_idx = ruta_indice.with_suffix(".tmp")
    tmp_idx.write_text(json.dumps(indice, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_idx.replace(ruta_indice)


def main() -> int:
    hoy = datetime.datetime.now(datetime.timezone.utc)
    anio, num_semana, _ = hoy.isocalendar()
    semana_id = f"{anio}-S{num_semana:02d}"
    etiqueta_fecha = f"SEM-{num_semana:02d} · {hoy.strftime('%b %Y').upper()}"

    noticias = obtener_noticias_rss()
    if len(noticias) < 5:
        print(f"[ERROR] Solo se recolectaron {len(noticias)} noticias en los últimos 7 días.", file=sys.stderr)
        return 1

    precios_tokens = obtener_precios_tokens()
    edicion = analizar_con_gemini(noticias, precios_tokens, semana_id, etiqueta_fecha)
    guardar_ediciones(edicion, precios_tokens)
    print(f"[OK] Edición {semana_id} generada y guardada correctamente.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

if __name__ == "__main__":
    raise SystemExit(main())
