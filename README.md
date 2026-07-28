

https://github.com/user-attachments/assets/8fc4412f-77f4-4570-9adc-cbd90eb2cc2f

import azure.functions as func
import logging
import json
import re
import unicodedata
from collections import Counter, defaultdict
import os
import time
import statistics
from dataclasses import dataclass
from typing import List, Dict, Any, Optional

from datetime import datetime
import random
from openai import OpenAI


import math
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

# Para Weibull MLE y pruebas de bondad de ajuste
from scipy.stats import weibull_min, norm, kstest, lognorm, gamma

app = func.FunctionApp(http_auth_level=func.AuthLevel.FUNCTION)



# ---------------------------------------------------------------------
# RELIABILITY PARAMETERS (nuevo endpoint)
# ---------------------------------------------------------------------

def parse_dt(s: str):
    """
    Acepta 'YYYY-MM-DD' o 'YYYY-MM-DDTHH:MM:SS' (con o sin 'Z').
    """
    if not s:
        return None
    s = str(s).strip().replace("Z", "")

    fmts = [
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%dT%H:%M",
        "%Y-%m-%d",
    ]
    for f in fmts:
        try:
            return datetime.strptime(s, f)
        except ValueError:
            pass

    try:
        return datetime.fromisoformat(s)
    except Exception:
        return None

def days_between(d2: datetime, d1: datetime) -> float:
    return (d2 - d1).total_seconds() / 86400.0

def weibull_rr_like(days: np.ndarray):
    """
    Ajuste Weibull 2P aproximado (tipo probability plot / rank regression):
    y = ln(-ln(1-F)) vs x = ln(t).
    Retorna: shape(beta), scale(eta), r2
    """
    x = np.array(days, dtype=float)
    x = x[np.isfinite(x) & (x > 0)]
    if x.size < 2:
        return None, None, None

    x_sorted = np.sort(x)
    n = x_sorted.size

    i = np.arange(1, n + 1)
    F = (i - 0.3) / (n + 0.4)  # Benard

    X = np.log(x_sorted)
    Y = np.log(-np.log(1 - F))

    b = np.cov(X, Y, bias=True)[0, 1] / np.var(X)
    a = Y.mean() - b * X.mean()

    beta = float(b)
    if beta <= 0:
        return None, None, None

    eta = float(np.exp(-a / beta))

    Y_hat = a + b * X
    # En EAM se reporta la correlación (corr) del probability plot, no R².
    corr = float(np.corrcoef(X, Y)[0, 1]) if n >= 2 else None
    return beta, eta, corr

def laplace_u(interarrival_days: np.ndarray):
    """
    Laplace trend test (interarrival -> tiempos acumulados).
    Retorna U (float) o None.
    """
    d = np.array(interarrival_days, dtype=float)
    d = d[np.isfinite(d) & (d > 0)]
    if d.size < 2:
        return None

    X = np.cumsum(d)
    n = X.size
    T = float(X[-1])

    num = (X[:-1].mean() - (T / 2.0))
    den = T * np.sqrt(1.0 / (12.0 * (n - 1)))
    if den == 0:
        return None
    return float(num / den)


def crow_amsaa_iec_beta_lambda(interarrival_days: np.ndarray):
    """
    Crow-AMSAA IEC (según el comportamiento observado en EAM):
    - Se usan los tiempos acumulados t_i = cumsum(interarrival_days)
    - Para n>=3: beta_iec = (n-2) / sum( ln(T / t_i) ), donde T = t_n y t_n se incluye (ln(1)=0)
    - lambda_iec = n / T^beta_iec
    Retorna: beta_iec, lambda_iec
    """
    d = np.array(interarrival_days, dtype=float)
    d = d[np.isfinite(d) & (d > 0)]
    if d.size < 3:
        return None, None

    t = np.cumsum(d)
    n = t.size
    T = float(t[-1])
    if not np.isfinite(T) or T <= 0:
        return None, None

    # incluir t_n => ln(T/T)=0 no afecta la suma, pero mantiene consistencia con EAM
    S = float(np.sum(np.log(T / t)))

    # Si S ~ 0 (típico con fallas casi simultáneas), beta explota -> evitamos
    if (not np.isfinite(S)) or abs(S) < 1e-12:
        return None, None

    beta = float((n - 2) / S)
    if (not np.isfinite(beta)) or beta <= 0:
        return None, None

    # Evitar overflow: lam = n / (T**beta)  -> usar log-lambda
    log_lam = math.log(float(n)) - beta * math.log(T)

    # límites típicos double: exp(709) ~ max, exp(-745) ~ 0
    if log_lam > 709:
        # lambda sería infinito -> mejor "no reportar"
        return beta, None
    if log_lam < -745:
        # underflow controlado
        return beta, 0.0

    lam = float(math.exp(log_lam))
    return beta, lam

@app.route(route="reliability_parameters")
def reliability_parameters(req: func.HttpRequest) -> func.HttpResponse:
    """
    reliability_parameters por ACT-ORG (FINPARADA).

    Cambio solicitado:
    - Se elimina "SUMMARY".
    - Los cálculos de Weibull / Crow-AMSAA / Laplace se devuelven a nivel de EVENT,
      tanto "overall" (con toda la historia del ACT-ORG) como "cumulative" (hasta ese evento).
    """
    logging.info("Iniciando reliability_parameters por ACT-ORG (FINPARADA).")

    try:
        mode = req.params.get('mode')
        
        try:
            req_body = req.get_json()
        except ValueError:
            return func.HttpResponse("Error: El cuerpo no es un JSON válido.", status_code=400)

        if not req_body or not isinstance(req_body, list):
            return func.HttpResponse("Error: Se espera una lista de objetos JSON.", status_code=400)

        # 1) Agrupar por ACT-ORG, guardando (fecha, OT opcional)
        events_by_actorg = defaultdict(list)
        for row in req_body:
            actorg = row.get("[ACT-ORG]")
            finparada = row.get("[FINPARADA]")
            ot = row.get("[OT]")  # opcional

            if not actorg or not finparada:
                continue

            dt = parse_dt(finparada)
            if dt is None:
                continue

            events_by_actorg[str(actorg)].append((dt, str(ot) if ot is not None else None))

        EVENTS = []

        for actorg, evts in events_by_actorg.items():
            evts = sorted(evts, key=lambda x: x[0])
            dts = [e[0] for e in evts]

            if mode != 'summary':
                # Siempre devolvemos al menos el "evento 0" (sin interarribo),
                # para parecerse a la tabla por evento de EAM.
                EVENTS.append({
                    "ACT_ORG": actorg,
                    "REL_SEQNO": 0,
                    "REL_DATE": dts[0].strftime("%Y-%m-%d") if dts else None,
                    "REL_N_FAILURES": len(dts) if len(dts) > 0 else 0,
                    "REL_DAYS": None,
                    "REL_DAYS_CUM": None,
                    "REL_MIN": None,
                    "REL_MAX": None,
                    "REL_MTBF": None,
                    "REL_STDDEV": None,
                    "REL_LAPLACE_U": None,
                    "REL_LAPLACE_P_VALUE": None,
                    "REL_IS_TREND": None,
                    "REL_LAPLACE_U_CUMUL": None,
                    "REL_LAPLACE_P_VALUE_CUMUL": None,
                    "REL_IS_TREND_CUMUL": None,
                    "REL_CA_SLOPE_IEC": None,
                    "REL_CA_INTERCEPT_IEC": None,
                    "REL_WEIBULL_SHAPE": None,
                    "REL_WEIBULL_SCALE": None,
                    "REL_WEIBULL_CORR": None,
                    "REL_WEIBULL_SHAPE_MLE": None,
                    "REL_WEIBULL_SCALE_MLE": None,
                    "REL_WEIBULL_GOF_P_VALUE": None,
                    "REL_WEIBULL_GOF_P_VALUE_CUMUL": None,
                    "OT": evts[0][1] if evts else None,
                    "NOTE": "Insuficiente data (<2 eventos) para interarribos y métricas." if len(dts) < 2 else None
                })
            else:
                if len(dts) < 2:
                    EVENTS.append({
                        "ACT_ORG": actorg,
                        "REL_SEQNO": 0,
                        "REL_N_FAILURES": len(dts),
                        "NOTE": "Insuficiente data (<2 eventos) para interarribos y métricas."
                    })

            if len(dts) < 2:
                continue

            # 2) Interarribos (REL_DAYS) por evento k>=1
            rel_days = []
            rel_ot = []
            for k in range(1, len(evts)):
                rel_days.append(days_between(evts[k][0], evts[k - 1][0]))
                rel_ot.append(evts[k][1])  # OT del evento “actual” (si vino)

            rel_days = np.array(rel_days, dtype=float)
            rel_days = rel_days[np.isfinite(rel_days) & (rel_days >= 0)]

            if rel_days.size == 0:
                # sin interarribos válidos
                continue

            rel_days_cum = np.cumsum(rel_days)

            # 3) Métricas "overall" (toda la historia del ACT-ORG)
            w_shape, w_scale, w_corr = weibull_rr_like(rel_days)

            w_shape_mle, w_scale_mle = (None, None)
            w_gof_p_value = None
            try:
                c, loc, scale = weibull_min.fit(rel_days, floc=0)
                w_shape_mle, w_scale_mle = float(c), float(scale)
                
                # Kolmogorov-Smirnov test para Weibull
                d_stat, p_val = kstest(rel_days, 'weibull_min', args=(c, 0, scale))
                w_gof_p_value = float(p_val)
            except Exception:
                pass

            u_overall = laplace_u(rel_days)  # referencia (no EAM)
            u_p_value = None
            is_trend = None
            if u_overall is not None:
                u_p_value = float(2 * norm.sf(abs(u_overall)))
                is_trend = bool(u_p_value < 0.05)

            if mode == 'summary':
                ca_beta_iec, ca_lambda_iec = crow_amsaa_iec_beta_lambda(rel_days)
                EVENTS.append({
                    "ACT_ORG": actorg,
                    "REL_SEQNO": len(dts) - 1,
                    "REL_DATE": dts[-1].strftime("%Y-%m-%d"),
                    "REL_N_FAILURES": len(dts),
                    "REL_DAYS": float(rel_days[-1]),
                    "REL_DAYS_CUM": float(rel_days_cum[-1]),
                    "REL_MIN": float(np.min(rel_days)),
                    "REL_MAX": float(np.max(rel_days)),
                    "REL_MTBF": float(np.mean(rel_days)),
                    "REL_STDDEV": float(np.std(rel_days, ddof=1)) if rel_days.size > 1 else 0.0,
                    "REL_LAPLACE_U": u_overall,
                    "REL_LAPLACE_P_VALUE": u_p_value,
                    "REL_IS_TREND": is_trend,
                    "REL_LAPLACE_U_CUMUL": u_overall,
                    "REL_LAPLACE_P_VALUE_CUMUL": u_p_value,
                    "REL_IS_TREND_CUMUL": is_trend,
                    "REL_CA_SLOPE_IEC": ca_beta_iec,
                    "REL_CA_INTERCEPT_IEC": ca_lambda_iec,
                    "REL_WEIBULL_SHAPE": w_shape,
                    "REL_WEIBULL_SCALE": w_scale,
                    "REL_WEIBULL_CORR": w_corr,
                    "REL_WEIBULL_SHAPE_MLE": w_shape_mle,
                    "REL_WEIBULL_SCALE_MLE": w_scale_mle,
                    "REL_WEIBULL_GOF_P_VALUE": w_gof_p_value,
                    "REL_WEIBULL_GOF_P_VALUE_CUMUL": w_gof_p_value,
                    "OT": evts[-1][1],
                    "NOTE": "Summary mode"
                })
                continue

            # 4) Eventos detallados + métricas "cumulative" hasta el evento
            for idx in range(1, len(dts)):
                # idx = 1..n-1  (n eventos, n-1 intervalos)
                rd = float(rel_days[idx - 1])
                rdc = float(rel_days_cum[idx - 1])
                dt_fail = dts[idx]

                # slice hasta el evento idx (incluye idx intervalos)
                d_slice = rel_days[:idx]

                rel_min = float(np.min(d_slice)) if d_slice.size else None
                rel_max = float(np.max(d_slice)) if d_slice.size else None
                rel_mtbf = float(np.mean(d_slice)) if d_slice.size else None
                rel_std = float(np.std(d_slice, ddof=1)) if d_slice.size > 1 else 0.0

                # Weibull (TBF)
                w_shape_tbf, w_scale_tbf, w_corr_tbf = weibull_rr_like(d_slice)

                w_shape_mle_c, w_scale_mle_c = (None, None)
                w_gof_p_value_c = None
                try:
                    if d_slice.size >= 3:
                        c2, loc2, scale2 = weibull_min.fit(d_slice, floc=0)
                        w_shape_mle_c, w_scale_mle_c = float(c2), float(scale2)
                        
                        d_stat_c, p_val_c = kstest(d_slice, 'weibull_min', args=(c2, 0, scale2))
                        w_gof_p_value_c = float(p_val_c)
                except Exception:
                    pass

                # Laplace cumulative
                u_c = laplace_u(d_slice)
                u_p_value_c = None
                is_trend_c = None
                if u_c is not None:
                    u_p_value_c = float(2 * norm.sf(abs(u_c)))
                    is_trend_c = bool(u_p_value_c < 0.05)

                ca_beta_iec, ca_lambda_iec = crow_amsaa_iec_beta_lambda(d_slice)

                EVENTS.append({
                    "ACT_ORG": actorg,
                    "REL_SEQNO": int(idx),
                    "REL_DATE": dt_fail.strftime("%Y-%m-%d"),
                    "REL_N_FAILURES": int(d_slice.size + 1), # total history size till here
                    "REL_DAYS": rd,
                    "REL_DAYS_CUM": rdc,
                    "REL_MIN": rel_min,
                    "REL_MAX": rel_max,
                    "REL_MTBF": rel_mtbf,
                    "REL_STDDEV": rel_std,

                    # Laplace
                    "REL_LAPLACE_U": u_overall,
                    "REL_LAPLACE_P_VALUE": u_p_value,
                    "REL_IS_TREND": is_trend,
                    "REL_LAPLACE_U_CUMUL": u_c,
                    "REL_LAPLACE_P_VALUE_CUMUL": u_p_value_c,
                    "REL_IS_TREND_CUMUL": is_trend_c,

                    # Crow-AMSAA (Power Law NHPP - Estándar IEC 61164)
                    "REL_CA_SLOPE_IEC": ca_beta_iec,
                    "REL_CA_INTERCEPT_IEC": ca_lambda_iec,

                    # Weibull RR-like (TBF - Histórico CUMUL)
                    "REL_WEIBULL_SHAPE": w_shape_tbf,
                    "REL_WEIBULL_SCALE": w_scale_tbf,
                    "REL_WEIBULL_CORR": w_corr_tbf,

                    # Weibull MLE (SciPy - Histórico CUMUL)
                    "REL_WEIBULL_SHAPE_MLE": w_shape_mle_c,
                    "REL_WEIBULL_SCALE_MLE": w_scale_mle_c,
                    "REL_WEIBULL_GOF_P_VALUE": w_gof_p_value, # overall gof
                    "REL_WEIBULL_GOF_P_VALUE_CUMUL": w_gof_p_value_c, # cumul gof

                    "OT": rel_ot[idx - 1]  # opcional
                })

        return func.HttpResponse(
            json.dumps({"EVENTS": EVENTS}, ensure_ascii=False),
            mimetype="application/json",
            status_code=200
        )

    except Exception as e:
        logging.exception("Error no controlado en reliability_parameters")
        return func.HttpResponse(
            json.dumps({"error": str(e)}, ensure_ascii=False),
            mimetype="application/json",
            status_code=500
        )
    
# ---------------------------------------------------------------------
# MONTECARLO SIMULATION (nuevo endpoint)
# ---------------------------------------------------------------------

@app.route(route="simulate_montecarlo", methods=["POST"])
def simulate_montecarlo(req: func.HttpRequest) -> func.HttpResponse:
    """
    Endpoint que recibe el JSON con 'EVENTS' y 'COST_MODELS' y proyecta 
    la frecuencia de fallas y los costos financieros.
    """
    logging.info("Iniciando simulate_montecarlo bivariado.")

    try:
        try:
            req_body = req.get_json()
        except ValueError:
            return func.HttpResponse("Error: El cuerpo no es un JSON válido.", status_code=400)

        # Determinar si el input tiene la estructura bivariada
        events_data = []
        cost_models_data = []
        
        # Desempaquetar si viene envuelto en {"inputs": {...}} (Típico de Power Automate)
        if isinstance(req_body, dict) and "inputs" in req_body:
            req_body = req_body["inputs"]

        if isinstance(req_body, dict):
            events_data = req_body.get("EVENTS", [req_body])
            cost_models_data = req_body.get("COST_MODELS", [])
        elif isinstance(req_body, list):
            events_data = req_body

        # Capa de seguridad por si Power Automate lo anida: {"EVENTS": [{"EVENTS": [...]}]} o ["@body..."]
        if isinstance(events_data, list) and len(events_data) == 1 and isinstance(events_data[0], dict) and "EVENTS" in events_data[0]:
            events_data = events_data[0]["EVENTS"]
        if isinstance(events_data, dict) and "EVENTS" in events_data:
            events_data = events_data["EVENTS"]

        if isinstance(cost_models_data, list) and len(cost_models_data) == 1 and isinstance(cost_models_data[0], dict) and "COST_MODELS" in cost_models_data[0]:
            cost_models_data = cost_models_data[0]["COST_MODELS"]
        elif isinstance(cost_models_data, dict) and "COST_MODELS" in cost_models_data:
            cost_models_data = cost_models_data["COST_MODELS"]
        elif isinstance(cost_models_data, list) and len(cost_models_data) == 1 and isinstance(cost_models_data[0], dict) and "COST_MODELS" in cost_models_data[0].get("COST_MODELS", []):
             # Extrema anidación
             pass 

        if not events_data or not isinstance(events_data, list):
            return func.HttpResponse("Error: No se encontraron datos de eventos válidos.", status_code=400)

        iterations = int(req.params.get('iterations', 10000))
        horizon_days = float(req.params.get('horizon_days', 365.0))
        strategy = req.params.get('strategy', '').upper()

        # Indexar modelos de costo por activo
        costs_dict = {}
        for cm in cost_models_data:
            act_org = cm.get("ACT_ORG")
            if act_org:
                costs_dict[act_org] = cm

        results = []
        import calendar
        
        start_date_param = req.params.get('start_date')
        if not start_date_param and isinstance(req_body, dict):
            start_date_param = req_body.get('start_date')

        if start_date_param:
            try:
                start_date = datetime.strptime(start_date_param, "%Y-%m-%d").replace(hour=0, minute=0, second=0, microsecond=0)
            except ValueError:
                start_date = datetime.today().replace(hour=0, minute=0, second=0, microsecond=0)
        else:
            start_date = datetime.today().replace(hour=0, minute=0, second=0, microsecond=0)

        horizons = []
        current_year = start_date.year
        current_month = start_date.month
        
        for _ in range(12):
            _, last_day = calendar.monthrange(current_year, current_month)
            end_date = datetime(current_year, current_month, last_day)
            delta_days = max(0.0, float((end_date - start_date).days))
            horizons.append({
                "YEAR_MONTH": f"{current_year}-{current_month:02d}",
                "DELTA_DAYS": delta_days
            })
            current_month += 1
            if current_month > 12:
                current_month = 1
                current_year += 1

        for asset in events_data:
            act_org = asset.get("ACT_ORG")
            if not act_org:
                continue

            is_trend = asset.get("REL_IS_TREND", False)
            t_c_start = float(asset.get("REL_DAYS_CUM") or 0.0)

            w_shape_raw = float(asset.get("REL_WEIBULL_SHAPE_MLE") or asset.get("REL_WEIBULL_SHAPE") or 1.0)
            # NUEVO: Clamping de seguridad para Weibull Beta (Shape) para evitar OverflowError en math.gamma
            # El usuario confirmó que los datos actuales van de 0.24 a 3.3. Clamp en [0.2, 10.0] es 100% seguro.
            w_shape = max(0.2, min(w_shape_raw, 10.0))
            
            w_scale = float(asset.get("REL_WEIBULL_SCALE_MLE") or asset.get("REL_WEIBULL_SCALE") or 1.0)
            
            ca_slope = float(asset.get("REL_CA_SLOPE_IEC") or 1.0)
            ca_lam = float(asset.get("REL_CA_INTERCEPT_IEC") or 0.0)

            # Extraer P-Valores de Bondad de Ajuste para incluirlos en el reporte
            laplace_p = asset.get("REL_LAPLACE_P_VALUE")
            laplace_u = asset.get("REL_LAPLACE_U")
            weibull_gof = asset.get("REL_WEIBULL_GOF_P_VALUE")

            # Obtener modelo de costos si existe
            cost_info = costs_dict.get(act_org, {})
            c_mu = cost_info.get("COST_LOGNORM_MU")
            c_sigma = cost_info.get("COST_LOGNORM_SIGMA")
            c_mean = cost_info.get("COST_EMPIRICAL_MEAN", 0.0)
            c_gof = cost_info.get("COST_LOGNORM_GOF_P_VALUE", 0.0)
            
            use_lognorm = (c_mu is not None and c_sigma is not None and c_gof > 0.05)

            asset_result = {
                "ACT_ORG": act_org,
                "SIM_ITERATIONS": iterations,
                "SIM_COST_MODEL": "Lognormal Stochastic" if use_lognorm else ("Empirical Mean" if c_mean > 0 else "None"),
                "GOF_LAPLACE_U": round(laplace_u, 4) if laplace_u is not None else None,
                "GOF_LAPLACE_P_VALUE": round(laplace_p, 4) if laplace_p is not None else None,
                "GOF_WEIBULL_P_VALUE": round(weibull_gof, 4) if weibull_gof is not None else None,
                "GOF_LOGNORM_P_VALUE": round(c_gof, 4) if c_gof > 0.0 else None
            }

            # NUEVO: Filtro de Plausibilidad Física (Anti Death-Spiral)
            is_anomaly = False
            warning_msg = None

            if is_trend and ca_lam > 0 and ca_slope > 0:
                if ca_slope > 3.0:
                    is_anomaly = True
                    warning_msg = "Anomalía: CA_SLOPE extremo (>3.0). Posible truncamiento ."
                elif laplace_u is not None and laplace_u > 3.0:
                    is_anomaly = True
                    warning_msg = "Anomalía: Tendencia Laplace extrema (>3.0). Posible truncamiento ."
            
            if w_shape_raw < 0.2:
                warning_msg = f"Anomalía: Weibull Beta extremo ({w_shape_raw:.4f}). Forzado a 0.2 para evitar colapso."
            elif w_shape_raw > 10.0:
                warning_msg = f"Anomalía: Weibull Beta extremo ({w_shape_raw:.4f}). Forzado a 10.0."

            # Lógica de Selección de Modelo (Bifurcación operativa AGAN/ABAO)
            force_agan = (strategy == 'FALLA')
            force_abao = (strategy == 'REACTIVO')

            valid_nhpp_params = (ca_lam > 0 and ca_slope > 0)
            use_nhpp = False

            if force_agan:
                use_nhpp = False  # AGAN -> Weibull
            elif force_abao:
                use_nhpp = valid_nhpp_params  # ABAO -> Crow AMSAA (si los parámetros existen)
            else:
                use_nhpp = (is_trend and valid_nhpp_params) # Comportamiento estadístico legacy

            if is_anomaly:
                use_nhpp = False  # Anti Death-Spiral: Forzar Weibull si hay ruido extremo

            # Pre-calcular T_cum para HPP (Weibull) una sola vez para el horizonte total (ej. 365 días)
            total_horizon = sum(h["DELTA_DAYS"] for h in horizons) if horizons else 365.0
            T_cum = None
            
            if not use_nhpp:
                mean_tbf = w_scale * math.gamma(1 + 1/w_shape)
                
                # NUEVO: Límite físico. Ningún equipo pesado falla en promedio más de 1 vez cada 3 días
                # durante un año completo (sería chatarra). Esto mitiga MTBFs de < 1 día por datos ruidosos.
                if 0 < mean_tbf < 3.0:
                    mean_tbf = 3.0
                    w_scale = mean_tbf / math.gamma(1 + 1/w_shape) # Re-escalar Weibull a este límite
                    
                if mean_tbf >= 3.0:
                    # Limitamos el buffer a 1000 fallas por iteración para evitar colapsar la memoria RAM
                    # (Si mean_tbf es muy cercano a 0, el buffer_size explotaba a millones)
                    buffer_size = min(1000, max(10, int((total_horizon / mean_tbf) * 3)))
                else:
                    buffer_size = 50
                U = np.random.rand(iterations, buffer_size)
                TBF = w_scale * np.power(-np.log(1 - U), 1.0 / w_shape)
                T_cum = np.cumsum(TBF, axis=1)
                
                if force_agan:
                    asset_result["SIM_MODEL"] = "HPP (Weibull AGAN Operativo)"
                elif is_anomaly:
                    asset_result["SIM_MODEL"] = "HPP (Fallback Anomalía)"
                else:
                    asset_result["SIM_MODEL"] = "HPP (Weibull)"
            else:
                if force_abao:
                    asset_result["SIM_MODEL"] = "NHPP (Crow-AMSAA ABAO Operativo)"
                else:
                    asset_result["SIM_MODEL"] = "NHPP (Crow-AMSAA)"

            
            if warning_msg:
                asset_result["DATA_QUALITY_WARNING"] = warning_msg

            asset_result["PROJECTIONS"] = []
            prev_delta_days = 0.0
            prev_failures = np.zeros(iterations, dtype=int)

            for h in horizons:
                h_days = h["DELTA_DAYS"]
                q_name = h["YEAR_MONTH"]
                
                failures_per_iter = np.zeros(iterations, dtype=int)
                
                if asset_result["SIM_MODEL"].startswith("NHPP"):
                    t_end = t_c_start + h_days
                    t_start_w = t_c_start + prev_delta_days
                    try:
                        lambda_end = ca_lam * math.pow(t_end, ca_slope)
                        lambda_start_w = ca_lam * math.pow(t_start_w, ca_slope)
                        mu = min(float(lambda_end - lambda_start_w), 1000.0) # CAP de seguridad
                        if mu > 0:
                            failures_per_iter = np.random.poisson(mu, size=iterations)
                    except OverflowError:
                        asset_result["SIM_MODEL"] = "NHPP (Math Error)"
                else:
                    # HPP (Weibull) - Fallas en esta ventana de tiempo
                    cum_end = np.sum(T_cum <= h_days, axis=1)
                    failures_per_iter = cum_end - prev_failures
                    prev_failures = cum_end

                # Simulación Bivariada de Costos VECTORIZADA
                total_failures = np.sum(failures_per_iter)
                total_cost_per_iter = np.zeros(iterations, dtype=float)
                
                if total_failures > 0:
                    if use_lognorm:
                        all_costs = np.random.lognormal(mean=c_mu, sigma=c_sigma, size=total_failures)
                        iter_indices = np.repeat(np.arange(iterations), failures_per_iter)
                        total_cost_per_iter = np.bincount(iter_indices, weights=all_costs, minlength=iterations)
                    else:
                        total_cost_per_iter = failures_per_iter * c_mean

                asset_result["PROJECTIONS"].append({
                    "YEAR_MONTH": q_name,
                    "FAILURES": round(float(np.mean(failures_per_iter)), 4),
                    "COST_P10": round(float(np.percentile(total_cost_per_iter, 10)), 2),
                    "COST_EXPECTED": round(float(np.mean(total_cost_per_iter)), 2),
                    "COST_MEDIAN": round(float(np.median(total_cost_per_iter)), 2),
                    "COST_P75": round(float(np.percentile(total_cost_per_iter, 75)), 2),
                    "COST_P90": round(float(np.percentile(total_cost_per_iter, 90)), 2),
                    "COST_P95": round(float(np.percentile(total_cost_per_iter, 95)), 2)
                })
                
                prev_delta_days = h_days

            results.append(asset_result)

        return func.HttpResponse(
            json.dumps({"SIMULATIONS": results}, ensure_ascii=False),
            mimetype="application/json",
            status_code=200
        )

    except Exception as e:
        logging.exception("Error en simulate_montecarlo")
        return func.HttpResponse(
            json.dumps({"error": str(e)}, ensure_ascii=False),
            mimetype="application/json",
            status_code=500
        )

# ---------------------------------------------------------------------
# COST DISTRIBUTION FIT (nuevo endpoint)
# ---------------------------------------------------------------------

@app.route(route="fit_costs_distribution", methods=["POST"])
def fit_costs_distribution(req: func.HttpRequest) -> func.HttpResponse:
    """
    Endpoint que recibe una lista plana de OTs con sus costos reactivos,
    los agrupa por activo (ACT_ORG) y ajusta una distribución Lognormal.
    """
    logging.info("Iniciando fit_costs_distribution.")

    try:
        try:
            req_body = req.get_json()
        except ValueError:
            return func.HttpResponse("Error: El cuerpo no es un JSON válido.", status_code=400)

        # Si el input vino envuelto, lo extraemos
        if isinstance(req_body, dict) and "EVENTS" in req_body:
            req_body = req_body["EVENTS"]

        if not req_body or not isinstance(req_body, list):
            return func.HttpResponse("Error: Se espera una lista de objetos JSON.", status_code=400)

        # Agrupar costos por ACT_ORG tolerando brackets (ej. "[ACT_ORG]")
        costs_by_asset = defaultdict(list)
        for item in req_body:
            act_org = None
            cost = None
            for k, v in item.items():
                k_clean = k.replace('[', '').replace(']', '').strip()
                if k_clean == 'ACT_ORG':
                    act_org = v
                elif k_clean == 'COST' or k_clean == 'COSTO_TOTAL_OT':
                    try:
                        cost = float(v)
                    except (ValueError, TypeError):
                        cost = 0.0

            if act_org and cost and cost > 0:
                costs_by_asset[act_org].append(cost)

        results = []
        for act_org, costs in costs_by_asset.items():
            n = len(costs)
            if n < 2:
                # No hay suficientes datos para ajustar una distribución estadística de 2 parámetros
                continue
            
            # Ajuste de distribución Lognormal (fijando loc=0, porque los costos empiezan en $0)
            shape, loc, scale = lognorm.fit(costs, floc=0)
            
            # Kolmogorov-Smirnov test para bondad de ajuste
            d_stat, p_val = kstest(costs, 'lognorm', args=(shape, 0, scale))
            gof_p_value = float(p_val)
            
            # Parametrización típica de Lognormal: mu (logaritmo de la escala) y sigma (shape)
            mu_log = float(np.log(scale))
            sigma_log = float(shape)
            mean_empirical = float(np.mean(costs))
            
            results.append({
                "ACT_ORG": act_org,
                "COST_SAMPLES": n,
                "COST_EMPIRICAL_MEAN": round(mean_empirical, 2),
                "COST_LOGNORM_MU": round(mu_log, 4),
                "COST_LOGNORM_SIGMA": round(sigma_log, 4),
                "COST_LOGNORM_GOF_P_VALUE": round(gof_p_value, 4)
            })

        return func.HttpResponse(
            json.dumps({"COST_MODELS": results}, ensure_ascii=False),
            mimetype="application/json",
            status_code=200
        )

    except Exception as e:
        logging.exception("Error en fit_costs_distribution")
        return func.HttpResponse(
            json.dumps({"error": str(e)}, ensure_ascii=False),
            mimetype="application/json",
            status_code=500
        )

# SIMULATE TRADITIONAL METHOD (Endpoint determinístico para comparar)
# ---------------------------------------------------------------------

@app.route(route="simulate_traditional_method", methods=["POST"])
def simulate_traditional_method(req: func.HttpRequest) -> func.HttpResponse:
    """
    Endpoint que recibe el JSON con 'EVENTS' y 'COST_MODELS' y proyecta 
    la frecuencia de fallas y costos usando el método tradicional de medias aritméticas.
    (El método que el paper busca refutar).
    """
    logging.info("Iniciando simulate_traditional_method.")

    try:
        try:
            req_body = req.get_json()
        except ValueError:
            return func.HttpResponse("Error: El cuerpo no es un JSON válido.", status_code=400)

        events_data = []
        cost_models_data = []
        
        if isinstance(req_body, dict) and "inputs" in req_body:
            req_body = req_body["inputs"]

        if isinstance(req_body, dict):
            events_data = req_body.get("EVENTS", [req_body])
            cost_models_data = req_body.get("COST_MODELS", [])
        elif isinstance(req_body, list):
            events_data = req_body

        if isinstance(events_data, list) and len(events_data) == 1 and isinstance(events_data[0], dict) and "EVENTS" in events_data[0]:
            events_data = events_data[0]["EVENTS"]
        if isinstance(events_data, dict) and "EVENTS" in events_data:
            events_data = events_data["EVENTS"]

        if isinstance(cost_models_data, list) and len(cost_models_data) == 1 and isinstance(cost_models_data[0], dict) and "COST_MODELS" in cost_models_data[0]:
            cost_models_data = cost_models_data[0]["COST_MODELS"]
        elif isinstance(cost_models_data, dict) and "COST_MODELS" in cost_models_data:
            cost_models_data = cost_models_data["COST_MODELS"]

        if not events_data or not isinstance(events_data, list):
            return func.HttpResponse("Error: No se encontraron datos de eventos válidos.", status_code=400)

        costs_dict = {}
        for cm in cost_models_data:
            act_org = cm.get("ACT_ORG")
            if act_org:
                costs_dict[act_org] = cm

        results = []
        import calendar
        
        start_date_param = req.params.get('start_date')
        if not start_date_param and isinstance(req_body, dict):
            start_date_param = req_body.get('start_date')
            
        if start_date_param:
            try:
                start_date = datetime.strptime(start_date_param, "%Y-%m-%d").replace(hour=0, minute=0, second=0, microsecond=0)
            except ValueError:
                start_date = datetime.today().replace(hour=0, minute=0, second=0, microsecond=0)
        else:
            start_date = datetime.today().replace(hour=0, minute=0, second=0, microsecond=0)

        horizons = []
        current_year = start_date.year
        current_month = start_date.month
        
        for _ in range(12):
            _, last_day = calendar.monthrange(current_year, current_month)
            end_date = datetime(current_year, current_month, last_day)
            delta_days = max(0.0, float((end_date - start_date).days))
            horizons.append({
                "YEAR_MONTH": f"{current_year}-{current_month:02d}",
                "DELTA_DAYS": delta_days
            })
            current_month += 1
            if current_month > 12:
                current_month = 1
                current_year += 1

        for asset in events_data:
            act_org = asset.get("ACT_ORG")
            if not act_org:
                continue

            # Para el método tradicional usamos puramente la media aritmética histórica
            mtbf = asset.get("REL_MTBF")
            
            # Si no se calculó MTBF empírico, no podemos proyectar de forma tradicional
            if mtbf is None or mtbf <= 0:
                mtbf = 999999.0
            elif mtbf < 3.0:
                mtbf = 3.0 # Igualamos el límite físico para ser justos en la comparativa

            cost_info = costs_dict.get(act_org, {})
            c_mean = cost_info.get("COST_EMPIRICAL_MEAN", 0.0)

            asset_result = {
                "ACT_ORG": act_org,
                "SIM_MODEL": "Traditional (Arithmetic Means)",
                "SIM_COST_MODEL": "Empirical Mean",
                "PROJECTIONS": []
            }

            prev_delta_days = 0.0

            for h in horizons:
                h_days = h["DELTA_DAYS"]
                q_name = h["YEAR_MONTH"]
                
                # Proyección determinística
                days_in_month = h_days - prev_delta_days
                failures = days_in_month / mtbf if mtbf > 0 else 0
                cost = failures * c_mean
                
                asset_result["PROJECTIONS"].append({
                    "YEAR_MONTH": q_name,
                    "FAILURES": round(failures, 4),
                    "COST_P10": round(cost, 2),
                    "COST_EXPECTED": round(cost, 2),
                    "COST_MEDIAN": round(cost, 2), # En un modelo determinístico todo es igual
                    "COST_P75": round(cost, 2),
                    "COST_P90": round(cost, 2),
                    "COST_P95": round(cost, 2) 
                })
                
                prev_delta_days = h_days

            results.append(asset_result)

        return func.HttpResponse(
            json.dumps({"SIMULATIONS": results}, ensure_ascii=False),
            mimetype="application/json",
            status_code=200
        )

    except Exception as e:
        logging.exception("Error en simulate_traditional_method")
        return func.HttpResponse(
            json.dumps({"error": str(e)}, ensure_ascii=False),
            mimetype="application/json",
            status_code=500
        )
